"""Phase 2 translation runner (T1a): translate public inputs one sentence at a time, then solve by code.

Two kinds of input (data/phase2):
- the sentence-level test (``sentences.inputs.json.gz``): one request per item, a sentence with its
  earlier sentences, or a question;
- passages (``{D8,D16,D32}-{F0,F1,F2}-dev.inputs.json.gz``): code splits the document into
  sentences, translates each with the previous ``context`` sentences, translates the question, and
  solves the canonical statements with the symbolic solver. This is condition T0 (plan, Section
  13.7): no checks and no repair.

    python -m slm_decomposition.translate run --config configs/translate.yaml --model 0.8b \
        --adapter A3/adapter.pt --inputs data/phase2/D16-F2-dev.inputs.json.gz --output OUT
    python -m slm_decomposition.translate score --run OUT \
        --references data/phase2/D16-F2-dev.references.json.gz

``run`` reads only public inputs. Generations are cached in generations.jsonl, so an interrupted run
resumes. ``score`` opens the references and writes scores.json.
"""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from filelock import FileLock

from . import fuzzy
from .common import load_config, read_json, select_model, sha256, write_json
from .ladder import Ledger, ModelRunner, request, request_key
from .source_check import query

MODULES = ("common", "fuzzy", "translate", "ladder", "model", "lora", "panels", "source_check")
SENTENCE_KEYS = {"id", "kind", "tier", "context", "sentence"}
PASSAGE_KEYS = {"id", "document", "question"}


def kind_of(rows):
    keys = {frozenset(row) for row in rows}
    if keys == {frozenset(SENTENCE_KEYS)}:
        return "sentences"
    if keys == {frozenset(PASSAGE_KEYS)}:
        return "passages"
    raise ValueError("Inputs must be all sentence-test items or all public {id, document, question} passages")


def requests_for(row, kind, settings):
    """[(role, prompt, cap)] for one input row; passages give one per sentence, then the question."""
    caps, shots = settings["caps"], settings.get("shots", 0)
    if kind == "sentences":
        if row["kind"] == "question":
            return [request("question", fuzzy.question_prompt(row["sentence"]), caps["question"])]
        return [request("sentence", fuzzy.translation_prompt(row["context"], row["sentence"], shots), caps["sentence"])]
    sentences, k = fuzzy.segment(row["document"]), settings["context"]
    out = [request("sentence", fuzzy.translation_prompt(sentences[max(0, i - k):i], s, shots), caps["sentence"])
           for i, s in enumerate(sentences)]
    return out + [request("question", fuzzy.question_prompt(row["question"]), caps["question"])]


def solve(sentence_texts, question_text):
    """Condition T0: parse every translation and the question, then solve. Returns (answer, status)."""
    statements = []
    for text in sentence_texts:
        facts = fuzzy.read_translation(text)
        if facts is None:
            return None, "malformed_statement"
        statements += [line.strip() for line in text.strip().splitlines() if facts and line.strip()]
    lines = [line.strip() for line in question_text.strip().splitlines() if line.strip()]
    if len(lines) != 1 or query({"question": lines[0]}) is None:
        return None, "malformed_question"
    answer = fuzzy.solve_translation(statements, lines[0])
    return answer, "solved" if answer is not None else "unsolved"


def manifest(config_path, config, inputs_path, adapter, ids):
    code = {name: sha256(Path(__file__).with_name(name + ".py")) for name in MODULES}
    receipt = {"mode": "translate", "config_sha256": sha256(config_path),
               "model": {k: config["model"][k] for k in ("checkpoint", "revision")},
               "inputs_sha256": sha256(inputs_path), "adapter": sha256(adapter) if adapter else "none",
               "code": code, "ids": ids}
    shots = config["translation"].get("shots", 0)
    return dict(receipt, shots=shots) if shots else receipt


def run(config_path, model, adapter, inputs, directory, limit=None, runner=None, log=print, shots=0):
    """`adapter` None runs the base model alone; `shots` puts that many worked examples in each sentence prompt."""
    config = select_model(load_config(config_path), model)
    settings = config["translation"]
    if shots:
        settings["shots"] = shots
    if settings["context"] != fuzzy.CONTEXT:
        raise ValueError("translation.context must equal fuzzy.CONTEXT, the context of the sentence test")
    rows = read_json(inputs)[:limit]
    kind = kind_of(rows)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Input IDs must be unique")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".writer.lock"), timeout=0):
        receipt = manifest(config_path, config, inputs, adapter, [row["id"] for row in rows])
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != receipt:
            raise ValueError(f"Incompatible run in {directory}. Choose a fresh output directory.")
        write_json(path, receipt)
        if runner is None:
            runner = ModelRunner(config, {"default": adapter} if adapter else {}, settings["batch_size"])
        ledger = Ledger(directory / "generations.jsonl")
        wanted = {}
        for row in rows:
            row["requests"] = requests_for(row, kind, settings)
            for req in row["requests"]:
                req["key"] = request_key(runner.adapter_id(req["role"]), req)
                wanted.setdefault(req["key"], req)
        missing = [req for key, req in wanted.items() if key not in ledger.records]
        log(f"{len(rows)} {kind}, {len(wanted)} requests, {len(missing)} to generate")
        for start in range(0, len(missing), settings["chunk"]):
            ledger.add(runner.generate(missing[start:start + settings["chunk"]]))
            log(f"generated {min(start + settings['chunk'], len(missing))}/{len(missing)}")
        outputs = []
        for row in rows:
            texts = [ledger.records[req["key"]]["text"] for req in row["requests"]]
            keys = [req["key"] for req in row["requests"]]
            if kind == "sentences":
                outputs.append({"id": row["id"], "text": texts[0], "key": keys[0]})
            else:
                answer, status = solve(texts[:-1], texts[-1])
                outputs.append({"id": row["id"], "T0": {"sentences": texts[:-1], "question": texts[-1],
                                                        "answer": answer, "status": status, "calls": keys}})
        write_json(directory / "outputs.json", outputs)
        write_json(directory / "completed.json", {
            "manifest_sha256": sha256(path), "kind": kind, "n": len(outputs),
            "outputs_sha256": sha256(directory / "outputs.json"), "generations": len(ledger.records)})
        log(f"Complete: {directory / 'outputs.json'}")


# ---------------------------------------------------------------- scoring

def wilson(k, n, z=1.959964):
    if n == 0:
        return [math.nan, math.nan]
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate(k, n):
    return {"n": n, "correct": k, "accuracy": k / n if n else math.nan, "wilson95": wilson(k, n)}


def cost(directory, keys):
    ledger = Ledger(Path(directory) / "generations.jsonl").records
    rows = [ledger[key] for key in set(keys)]
    return {"calls": len(rows), "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "gpu_seconds": sum(r["amortized_seconds"] for r in rows),
            "cap_hits": sum(r["stop"] == "cap" for r in rows)}


def score_sentences(outputs, references):
    items, strata, errors = [], defaultdict(Counter), defaultdict(Counter)
    for row in outputs:
        gold = references[row["id"]]
        if gold["construction"] in fuzzy.QUESTIONS:
            correct = fuzzy.question_correct(row["text"], gold["gold"][0])
            error = "correct" if correct else "question"
        else:
            correct = fuzzy.sentence_correct(row["text"], gold["gold"])
            error = fuzzy.error_type(row["text"], gold["gold"])
        items.append({"id": row["id"], "stratum": gold["stratum"], "correct": correct, "error": error})
        strata[gold["stratum"]][correct] += 1
        errors[gold["stratum"]][error] += 1
    by_stratum = {s: dict(rate(c[True], c[True] + c[False]), errors=dict(errors[s])) for s, c in sorted(strata.items())}
    tiers = defaultdict(Counter)
    for item in items:
        tiers[item["stratum"].split("/")[0]][item["correct"]] += 1
    return {"kind": "sentences", "overall": rate(sum(i["correct"] for i in items), len(items)),
            "tiers": {t: rate(c[True], c[True] + c[False]) for t, c in sorted(tiers.items())},
            "strata": by_stratum, "items": items}


def score_passages(outputs, references):
    passages, sentence_errors = [], Counter()
    strata = defaultdict(Counter)
    for row in outputs:
        ref, result = references[row["id"]], row["T0"]
        gold = ref["sentences"]
        if len(result["sentences"]) != len(gold):
            raise ValueError(f"{row['id']}: {len(result['sentences'])} translated sentences, {len(gold)} in the reference")
        correct = [fuzzy.sentence_correct(text, s["gold"]) for text, s in zip(result["sentences"], gold)]
        kinds = [fuzzy.error_type(text, s["gold"]) for text, s in zip(result["sentences"], gold)]
        for s, ok, kind in zip(gold, correct, kinds):
            strata[f"{ref['tier']}/{s['stratum']}"][ok] += 1
            sentence_errors[kind] += 1
        question = fuzzy.question_correct(result["question"], ref["question_gold"]["gold"])
        passages.append({
            "id": row["id"], "sign": ref["sign"], "depths": ref["depths"], "sentences": len(gold),
            "strata": [f"{ref['tier']}/{s['stratum']}" for s in gold], "sentence_correct": correct,
            "question_stratum": ref["question_gold"]["stratum"], "question_correct": question,
            "translation_correct": all(correct) and question, "status": result["status"],
            "answer": result["answer"], "correct": result["answer"] == ref["answer"]})
    n = len(passages)
    signs = defaultdict(Counter)
    for p in passages:
        signs[p["sign"]][p["correct"]] += 1
    calls = [key for row in outputs for key in row["T0"]["calls"]]
    return {
        "kind": "passages", "tier": references[outputs[0]["id"]]["tier"],
        "answers": rate(sum(p["correct"] for p in passages), n),
        "translation_correct": rate(sum(p["translation_correct"] for p in passages), n),
        "sentences": rate(sum(sum(p["sentence_correct"]) for p in passages), sum(p["sentences"] for p in passages)),
        "questions": rate(sum(p["question_correct"] for p in passages), n),
        "by_sign": {s: rate(c[True], c[True] + c[False]) for s, c in sorted(signs.items())},
        "status": dict(Counter(p["status"] for p in passages)),
        "sentence_errors": dict(sentence_errors),
        "sentence_strata": {s: rate(c[True], c[True] + c[False]) for s, c in sorted(strata.items())},
        "calls": calls, "passages": passages}


def score(directory, references_path):
    directory = Path(directory)
    completed = read_json(directory / "completed.json")
    if completed["manifest_sha256"] != sha256(directory / "manifest.json") or \
            completed["outputs_sha256"] != sha256(directory / "outputs.json"):
        raise ValueError("The run's receipt does not match its outputs")
    outputs, references = read_json(directory / "outputs.json"), read_json(references_path)
    if [row["id"] for row in outputs] != read_json(directory / "manifest.json")["ids"] or \
            any(row["id"] not in references for row in outputs):
        raise ValueError("Outputs and references cover different IDs")
    if completed["kind"] == "sentences":
        result = score_sentences(outputs, references)
        keys = [row["key"] for row in outputs]
    else:
        result = score_passages(outputs, references)
        keys = result.pop("calls")
    result["cost"] = cost(directory, keys)
    result["references_sha256"] = sha256(references_path)
    write_json(directory / "scores.json", result)
    headline = result["overall"] if result["kind"] == "sentences" else result["answers"]
    print(f"{directory}: {headline['correct']}/{headline['n']} ({headline['accuracy']:.1%})")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="Translate public inputs and solve passages (T0)")
    p.add_argument("--config", type=Path, default=Path("configs/translate.yaml"))
    p.add_argument("--model", help="An entry of the config's `models`")
    p.add_argument("--adapter", required=True, help="Adapter checkpoint, or 'none' for the base model alone")
    p.add_argument("--shots", type=int, default=0, help="Worked examples (fuzzy.SHOTS) before each sentence prompt")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("score", help="Score a finished run against its references")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        adapter = None if args.adapter == "none" else Path(args.adapter)
        run(args.config, args.model, adapter, args.inputs, args.output, args.limit, shots=args.shots)
    else:
        score(args.run, args.references)


if __name__ == "__main__":
    main()
