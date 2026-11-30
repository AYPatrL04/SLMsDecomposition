"""Direct answers from a frozen model (no adapter): the baseline the translation pipeline must beat.

Two prompt modes per task:
- direct: answer at once (short cap);
- cot: reason step by step, then a final line "Answer: ..." (cap 1,024 tokens).

Tasks and inputs: CLUTRR (data/clutrr/{dev,test}.inputs.json.gz), MedCalc-Bench Verified
(data/medcalc/{dev,test}.inputs.json.gz) and ProofWriter NatLang (data/proofwriter; one item per question, the
model reading the whole crowd-written theory; plan Section 22). --shard i/n runs every n-th item from the i-th.

    python -m slm_decomposition.direct run --task clutrr --model 4b --mode cot \
        --inputs data/clutrr/dev.inputs.json.gz --output OUT
    python -m slm_decomposition.direct score --run OUT --references data/clutrr/dev.references.json.gz
"""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import re

from filelock import FileLock

from .common import load_config, read_json, select_model, sha256, write_json
from .ladder import Ledger, ModelRunner, request, request_key

MODULES = ("common", "direct", "ladder", "model", "lora")
CAPS = {"direct": {"clutrr": 12, "medcalc": 32, "proofwriter": 8}, "cot": {"clutrr": 1024, "medcalc": 1024, "proofwriter": 1024}}
TRUTH = re.compile(r"\b(true|false|unknown)\b", re.IGNORECASE)
RELATIONS = ["son", "daughter", "father", "mother", "husband", "wife", "brother", "sister", "grandson",
             "granddaughter", "grandfather", "grandmother", "son-in-law", "daughter-in-law", "father-in-law",
             "mother-in-law", "nephew", "niece", "uncle", "aunt"]
RELATION = re.compile(r"\b(" + "|".join(sorted(RELATIONS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
COT = "Think step by step, then write the final line as 'Answer: <{}>'."


def items(task, rows):
    """ProofWriter: one item per question (id 'theory/question'); other tasks: the rows themselves."""
    if task != "proofwriter":
        return rows
    return [{"id": f"{r['id']}/{q['id']}", "theory": " ".join(r["sentences"]), "question": q["question"]}
            for r in rows for q in r["questions"]]


def prompt(task, row, mode):
    if task == "proofwriter":
        head = (f"Text: {row['theory']}\n\nStatement: {row['question']}\nBased only on the text, is the statement "
                "True, False, or Unknown (the text does not settle it)?\n")
        tail = "Reply with True, False or Unknown only." if mode == "direct" else COT.format("True, False or Unknown")
        return head + tail
    if task == "clutrr":
        head = (f"Story: {row['document']}\n\nQuestion: {row['question']}\n"
                f"The answer is one of: {', '.join(RELATIONS)}.\n")
        tail = "Reply with the relation word only." if mode == "direct" else COT.format("relation word")
    else:
        head = f"Patient note:\n{row['note']}\n\nTask: {row['question']}\n"
        form = ("Give a date as MM/DD/YYYY." if "Date" in row["calculator"] else
                "Give the gestational age as (weeks, days)." if "Gestational Age" in row["calculator"] else
                "Give a number.")
        tail = f"{form} Reply with the final value only." if mode == "direct" else f"{form} " + COT.format("value")
    return head + tail


def run(config_path, model, task, mode, inputs, directory, limit=None, runner=None, log=print, batch_size=16, shard=None):
    config = select_model(load_config(config_path), model)
    rows = items(task, read_json(inputs))[:limit]
    if shard:
        rows = rows[shard[0] - 1::shard[1]]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".writer.lock"), timeout=0):
        code = {name: sha256(Path(__file__).with_name(name + ".py")) for name in MODULES}
        receipt = {"mode": f"direct-{mode}", "task": task, "model": {k: config["model"][k] for k in ("checkpoint", "revision")},
                   "inputs_sha256": sha256(inputs), "adapter": "none", "code": code, "ids": [r["id"] for r in rows]}
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != receipt:
            raise ValueError(f"Incompatible run in {directory}. Choose a fresh output directory.")
        write_json(path, receipt)
        if runner is None:
            runner = ModelRunner(config, {}, batch_size)
        ledger = Ledger(directory / "generations.jsonl")
        for row in rows:
            row["request"] = request(mode, prompt(task, row, mode), CAPS[mode][task])
            row["request"]["key"] = request_key(runner.adapter_id(mode), row["request"])
        missing = list({r["request"]["key"]: r["request"] for r in rows if r["request"]["key"] not in ledger.records}.values())
        log(f"{len(rows)} items, {len(missing)} to generate")
        chunk = 512
        for start in range(0, len(missing), chunk):
            ledger.add(runner.generate(missing[start:start + chunk]))
            log(f"generated {min(start + chunk, len(missing))}/{len(missing)}")
        outputs = [{"id": r["id"], "text": ledger.records[r["request"]["key"]]["text"], "key": r["request"]["key"]} for r in rows]
        write_json(directory / "outputs.json", outputs)
        write_json(directory / "completed.json", {"manifest_sha256": sha256(path), "n": len(outputs),
                                                  "outputs_sha256": sha256(directory / "outputs.json")})
        log(f"Complete: {directory / 'outputs.json'}")


# ---------------------------------------------------------------- scoring

def final_segment(text):
    """Text after the last 'Answer:' if present, else the whole output."""
    found = list(re.finditer(r"answer\s*[:：]", text, re.IGNORECASE))
    return text[found[-1].end():] if found else text


def clutrr_answer(text):
    segment = final_segment(text)
    found = RELATION.findall(segment) or (RELATION.findall(text)[-1:] if "answer" not in text.lower() else [])
    if not found:
        return None
    word = found[0].lower()
    return "neice" if word == "niece" else word


def truth_answer(text):
    found = TRUTH.findall(final_segment(text))
    return found[0].capitalize() if found else None


def number(text):
    found = NUMBER.findall(final_segment(text))
    if not found:
        return None
    try:
        return float(found[0].replace(",", ""))
    except ValueError:
        return None


def medcalc_correct(text, ref):
    segment = final_segment(text)
    kind = ref["output_type"]
    if "weeks" in ref["answer"]:
        want = [int(x) for x in re.findall(r"\d+", ref["answer"])]
        got = [int(x) for x in re.findall(r"\d+", segment)][:2]
        return (got == want) if len(got) == 2 else None
    if kind == "date":
        m = DATE.search(segment)
        if not m:
            return None
        w = DATE.search(ref["answer"])
        return tuple(map(int, m.groups())) == tuple(map(int, w.groups()))
    value = number(text)
    if value is None:
        return None
    return float(ref["lower"]) <= value <= float(ref["upper"])


def wilson(k, n, z=1.959964):
    if n == 0:
        return [math.nan, math.nan]
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate(k, n):
    return {"n": n, "correct": k, "accuracy": k / n if n else math.nan, "wilson95": wilson(k, n)}


def score(directory, references_path):
    directory = Path(directory)
    receipt, outputs, references = read_json(directory / "manifest.json"), read_json(directory / "outputs.json"), read_json(references_path)
    task = receipt["task"]
    ledger = Ledger(directory / "generations.jsonl").records
    groups, items, unparsed = defaultdict(Counter), [], 0
    for row in outputs:
        if task == "proofwriter":
            theory, q = row["id"].split("/")
            ref = references[theory]
            got = truth_answer(row["text"])
            correct, group, parsed = got == ref["answers"][q], f"depth={ref['depth'][q]}", got is not None
            unparsed += not parsed
            groups[group][correct] += 1
            groups["all"][correct] += 1
            items.append({"id": row["id"], "group": group, "correct": correct, "parsed": parsed})
            continue
        ref = references[row["id"]]
        if task == "clutrr":
            got = clutrr_answer(row["text"])
            correct, group = got == ref["answer"], f"k={ref['k']}"
            parsed = got is not None
        else:
            verdict = medcalc_correct(row["text"], ref)
            correct, group, parsed = bool(verdict), ref["category"], verdict is not None
        unparsed += not parsed
        groups[group][correct] += 1
        groups["all"][correct] += 1
        items.append({"id": row["id"], "group": group, "correct": correct, "parsed": parsed})
    keys = sorted(groups, key=lambda g: (g != "all", int(g.split("=")[1]) if "=" in g else 0, g))
    records = [ledger[r["key"]] for r in outputs]
    result = {"task": task, "mode": receipt["mode"], "model": receipt["model"],
              "accuracy": {g: rate(groups[g][True], groups[g][True] + groups[g][False]) for g in keys},
              "unparsed": unparsed, "cap_hits": sum(r["stop"] == "cap" for r in records),
              "output_tokens": sum(r["output_tokens"] for r in records),
              "gpu_seconds": sum(r["amortized_seconds"] for r in records), "items": items,
              "references_sha256": sha256(references_path)}
    write_json(directory / "scores.json", result)
    overall = result["accuracy"]["all"]
    print(f"{directory}: {overall['correct']}/{overall['n']} ({overall['accuracy'] * 100:.1f}%); "
          f"unparsed {unparsed}; cap hits {result['cap_hits']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", type=Path, default=Path("configs/translate.yaml"))
    p.add_argument("--model", required=True)
    p.add_argument("--task", choices=("clutrr", "medcalc", "proofwriter"), required=True)
    p.add_argument("--mode", choices=("direct", "cot"), required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--shard", help="i/n: every n-th item from the i-th (1-based)")
    p = sub.add_parser("score")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.config, args.model, args.task, args.mode, args.inputs, args.output, args.limit, batch_size=args.batch_size,
            shard=tuple(int(x) for x in args.shard.split("/")) if args.shard else None)
    else:
        score(args.run, args.references)


if __name__ == "__main__":
    main()
