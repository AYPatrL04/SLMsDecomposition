# E8 overlay (December 8): experiments/10-unified/analysis/e4_whole_sft.py with --model gemma1b allowed; nothing else
# changed. E8 runs stage it over the original, so E10's hashed copy stays unchanged.
"""Build and evaluate E4 B3 whole-question controls on the U1 source parents.

`build --targets direct` writes B3's direct-answer data ("Answer: X"). `build --targets cot` writes B3-CoT: the same
source parents and update budget, with gold step-by-step reasoning before the answer, rendered from gold data only
(MathGAP holder chains, CLUTRR composition along the gold path, ProofWriter minimal derivations, MedCalc-Bench's
gold explanations). The build refuses to write a task whose rendered answers do not all equal the gold answers.
`eval --arm cot --shard K --shards N` scores every N-th case from K; `merge` joins the shards in panel order.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import re
import time

import torch
import yaml

import e4_frozen_dev as frozen
from make_u1 import ROOT, h
from slm_decomposition import clutrr, proofwriter, stepsolve, unified_eval as infer, unified_metrics as metrics
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger
from slm_decomposition.panels import write_gz


SOURCES = {
    "quantity": ("phase2/train", "train"),
    "kinship": ("clutrr/train",),
    "rules": ("proofwriter/train",),
    "calculator": ("medcalc/train",),
}
CAPS = {"quantity": 2048, "rules": 2048, "kinship": 512, "calculator": 512, "hops": 512}


def example(task, row, question, answer, suffix="", reasoning=None):
    body = row.get("document", "\n".join(row.get("sentences", [])))
    case = {"id": f"{task}/{row['id']}", "task": task, "question": question,
            "units": [{"kind": "line", "source": body}]}
    arm = "direct" if reasoning is None else "cot"
    target = f"Answer: {answer}" if reasoning is None else f"{reasoning}\nAnswer: {answer}"
    return {"id": row["id"] + suffix, "task": task,
            "prompt": frozen.prompt(case, {row["id"]: row}, arm), "target": target}


# ---------------------------------------------------------------- B3-CoT: gold reasoning rendered as text

def signed(previous, value):
    return f"{previous} + {value - previous}" if value >= previous else f"{previous} - {previous - value}"


def mathgap_cot(row):
    """Each questioned person's chain from its root holder, one normalized statement per step, then the comparison."""
    ref = row.get("reference", row)
    if "canonical" in ref:
        lines, chains = ref["canonical"]["document"].split("\n"), [stepsolve.chain_from_reference(c) for c in ref["children"]]
    else:
        lines, chains = row["document"].split("\n"), [stepsolve.chain_from_steps(c) for c in ref["children"]]
    out, finals = [], []
    for child, chain in zip(ref["children"], chains, strict=True):
        unit = child["unit"]
        out.append(f"Find {child['name']}'s {unit}.")
        for j, (sid, holder, value) in enumerate(zip(chain["path"], chain["holders"], chain["values"], strict=True)):
            statement = lines[sid - 1].strip()
            if j == 0:
                out.append(statement)
            else:
                out.append(f"{statement} So {holder} has {signed(chain['values'][j - 1], value)} = {value} {unit}.")
        if chain["holders"][-1] != child["name"] or chain["values"][-1] != child["value"]:
            raise ValueError(f"{row['id']}: chain does not end at {child['name']}")
        finals.append((child["name"], child["value"], unit))
    (a, va, unit), (b, vb, _) = finals
    direction = ref.get("direction") or row.get("direction")
    first, second = ((a, va), (b, vb)) if direction == "first_minus_second" else ((b, vb), (a, va))
    answer = first[1] - second[1]
    out.append(f"{a} has {va} {unit} and {b} has {vb} {unit}, so the answer is {first[0]} - {second[0]} = "
               f"{first[1]} - {second[1]} = {answer}.")
    return "\n".join(out), answer


def clutrr_cot(row, rules):
    """The gold path from the query's first person, composing the relation after each edge with the code's table."""
    ref = row["reference"]
    edges = [e for chunk in ref["chunks"] for e in chunk["edges"]]
    people, gender = ref["people"], dict(zip(ref["people"], ref["genders"], strict=True))
    if people[0] != ref["query"][0] or people[-1] != ref["query"][1]:
        raise ValueError(f"{row['id']}: the gold path does not run from the query's first to second person")
    out, relation = [], None
    for i in range(1, len(people)):
        a, b = people[i - 1], people[i]
        (w,) = [w for x, w, y in edges if (x, y) == (a, b)]
        relation = clutrr.compose(edges, (people[0], b), rules)
        named = clutrr.word(relation, gender[b])
        out.append(f"{b} is {a}'s {w}." if i == 1 else f"{b} is {a}'s {w}, so {b} is {people[0]}'s {named}.")
    answer = clutrr.word(relation, gender[people[-1]])
    out.append(f"So {people[-1]} is {people[0]}'s {answer}.")
    return "\n".join(out), answer


def derivations(facts, rules):
    """Forward chaining that records, for every derived fact, the rule that first derived it."""
    known = {f: None for f in sorted(facts)}
    names = sorted({n for n, _ in facts})
    ordered = sorted(rules, key=lambda r: (sorted(r[0]), r[1]))
    changed = True
    while changed:
        changed = False
        for conds, head in ordered:
            for n in names:
                if (n, head) not in known and all((n, c) in known for c in conds):
                    known[(n, head)] = (conds, head)
                    changed = True
    if set(known) != proofwriter.closure(facts, rules):
        raise AssertionError("derivation closure differs from the solver's closure")
    return known


def proof(fact, known, done, out):
    if fact in done:
        return
    done.add(fact)
    rule = known[fact]
    name = fact[0]
    if rule is None:
        out.append(f"{name} is {fact[1]}.")
        return
    conds, head = rule
    for c in sorted(conds):
        proof((name, c), known, done, out)
    out.append(f"{name} is {' and '.join(sorted(conds))}, and if someone is {' and '.join(sorted(conds))} then they "
               f"are {head}, so {name} is {head}.")


def proofwriter_cot(row, known, item):
    name, negated, attribute = proofwriter.QUESTION.fullmatch(item["question"]).groups()
    statement = item["question"]
    if (name, attribute) in known:
        out = []
        proof((name, attribute), known, set(), out)
        answer = "False" if negated else "True"
        out.append(f"So {name} is {attribute}, and the statement \"{statement}\" is {answer}.")
    else:
        answer = "Unknown"
        out = [f"No fact or rule gives that {name} is {attribute}, so the statement \"{statement}\" is Unknown."]
    return "\n".join(out), answer


def medcalc_cot(row):
    return row["reference"]["explanation"].strip(), row["reference"]["answer"]


def examples(task, rows, targets="direct", rules=None):
    cot = targets == "cot"
    for row in rows:
        ref = row.get("reference", row)
        if task == "rules":
            if cot:
                facts, laws = set(), set()
                for lines in ref["gold"]:
                    read = proofwriter.read_lines("\n".join(lines) or "None")
                    facts |= read[0]
                    laws |= read[1]
                known = derivations(facts, laws)
            for item in row["questions"]:
                name, negated, attribute = proofwriter.QUESTION.fullmatch(item["question"]).groups()
                reasoning, answer = proofwriter_cot(row, known, item) if cot else (None, ref["answers"][item["id"]])
                if answer != ref["answers"][item["id"]]:
                    raise ValueError(f"{row['id']}/{item['id']}: rendered answer {answer} != gold {ref['answers'][item['id']]}")
                yield example(task, row, f"Is {name} {negated or ''}{attribute}?", answer, "/" + item["id"], reasoning)
        else:
            question = row["question"]
            if task == "kinship":
                question = re.match(r"^(How is .+? related to .+?\?)", question)[1]
            reasoning, answer = None, ref["answer"]
            if cot:
                reasoning, answer = {"quantity": mathgap_cot, "calculator": medcalc_cot}[task](row) if task != "kinship" \
                    else clutrr_cot(row, rules)
                if str(answer) != str(ref["answer"]):
                    raise ValueError(f"{row['id']}: rendered answer {answer} != gold {ref['answer']}")
            yield example(task, row, question, ref["answer"], reasoning=reasoning)


def build(args):
    args.output.mkdir(parents=True, exist_ok=True)
    phase = [args.mixture / f"{role}.json.gz" for role in ("translator", "solver")]
    u1 = [read_json(path) for path in phase]
    base = load_config(ROOT / "configs/unified-translator.yaml")
    solver_config = load_config(ROOT / "configs/unified-solver.yaml")
    base.pop("_path", None)
    manifest = {"mixture_sha256": {path.name: sha256(path) for path in phase}, "targets": args.targets, "tasks": {}}
    rules = clutrr.load_rules() if args.targets == "cot" else None
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        from slm_decomposition.model import encode_chat
        model = select_model(base, "0.8b")["model"]
        tokenizer = AutoTokenizer.from_pretrained(model["checkpoint"], revision=model["revision"], local_files_only=True)
    for task, sources in SOURCES.items():
        if args.tasks and task not in args.tasks:
            continue
        train = [e for role in u1 for e in role if e["task"] == task]
        parents = {row["id"].split("/", 1)[0] for row in train}
        paths = [ROOT / "data" / f"{name}.json.gz" for name in sources]
        rows = [row for path in paths for row in read_json(path) if row["id"] in parents]
        missing = parents - {r["id"] for r in rows}
        if missing:
            raise ValueError(f"{task}: {len(missing)} U1 source parents not found, e.g. {min(missing)}")
        material = sorted(examples(task, rows, args.targets, rules), key=lambda row: h("e4-b3|" + row["id"]))
        if len(material) != len({r["id"] for r in material}):
            raise ValueError(f"{task}: duplicate whole-question training IDs")
        settings = base["training"]
        accum = settings["accumulation"]
        per_pass = math.ceil(len(material) / accum)
        role_counts = [Counter(e["task"] for e in role)[task] for role in u1]
        role_accum = [accum, solver_config["training"]["accumulation"]]
        updates = sum(math.ceil(n / a) for n, a in zip(role_counts, role_accum, strict=True))
        settings = dict(settings, parents=len(material), epochs=math.ceil(updates / per_pass), planned_updates=updates)
        if task == "calculator":
            settings["max_sequence_tokens"] = 8192
        lengths = None
        if tokenizer is not None:
            target_tokens = [len(tokenizer.encode(r["target"], add_special_tokens=False)) + 1 for r in material]
            total = [len(encode_chat(tokenizer, r["prompt"])) + t for r, t in zip(material, target_tokens)]
            if max(total) > settings["max_sequence_tokens"]:
                raise ValueError(f"{task}: longest example {max(total)} tokens > {settings['max_sequence_tokens']}")
            lengths = {"target_max": max(target_tokens), "target_mean": sum(target_tokens) / len(target_tokens),
                       "example_max": max(total), "example_mean": sum(total) / len(total),
                       "eval_cap": max(2048, math.ceil(1.5 * max(target_tokens)))}
        data, cfg = args.output / f"{task}.json.gz", args.output / f"{task}.yaml"
        write_gz(data, material)
        cfg.write_text(yaml.safe_dump(dict(base, training=settings, data={"train": data.name}), sort_keys=False))
        manifest["tasks"][task] = {
            "source_parents": len(rows), "training_questions": len(material), "updates": updates,
            "translator_examples": role_counts[0], "solver_examples": role_counts[1], "token_lengths": lengths,
            "data_sha256": sha256(data), "config_sha256": sha256(cfg),
            "source_sha256": {name: sha256(path) for name, path in zip(sources, paths, strict=True)},
        }
    write_json(args.output / "manifest.json", manifest)
    print(manifest["tasks"], flush=True)


def save_baseline(args, cases, receipt, factory, program, methods, score=True):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists() and read_json(manifest) != receipt:
        raise ValueError("Existing output belongs to a different baseline protocol")
    write_json(manifest, receipt)
    start = time.perf_counter()
    runner = factory()
    ledger = Ledger(args.output / "generations.jsonl")
    rows = []
    for i in range(0, len(cases), frozen.CHUNK):
        chunk = cases[i:i + frozen.CHUNK]
        result = stepsolve.drive({case["id"]: program(case) for case in chunk}, runner, ledger)
        rows.extend(result[case["id"]] for case in chunk)
        print(f"{len(rows)}/{len(cases)}", flush=True)
    write_json(args.output / "outputs.json", rows)
    write_json(args.output / "runtime.json", {"wall_seconds_this_invocation": time.perf_counter() - start,
                                             "cuda_peak_bytes": torch.cuda.max_memory_allocated()})
    if not score or not (args.panels / "references.json.gz").exists():  # a shard, or a blind (held-out) panel
        return
    _, items = metrics.load_run(args.output, args.panels / "inputs.json.gz", args.panels / "references.json.gz")
    write_json(args.output / "summary.json", metrics.study(items, methods, calibrate=True))


# MedCalc notes for whole-question prompts: development rows, and the official test rows for E10 (December 7).
MEDCALC_SOURCES = ("data/medcalc/dev.inputs.json.gz", "data/medcalc/test.inputs.json.gz")


def medcalc_sha256():
    return {path: sha256(ROOT / path) for path in MEDCALC_SOURCES}


def references_sha256(panels):
    """None for a blind panel: E10's held-out references stay off the GPU servers (E10 freeze receipt)."""
    path = panels / "references.json.gz"
    return sha256(path) if path.exists() else None


def read_cases(args):
    cases = [r for r in read_json(args.panels / "inputs.json.gz") if r["task"] == args.task]
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No matching cases")
    medcalc = {r["id"]: r for path in MEDCALC_SOURCES for r in read_json(ROOT / path)} if args.task == "calculator" else {}
    return cases, medcalc


def protocol(args, cases, cfg, config, arm, options):
    return {"arm": arm, "model": args.model, "task": args.task, "ids": [c["id"] for c in cases],
            "inputs": sha256(args.panels / "inputs.json.gz"), "references": references_sha256(args.panels),
            "medcalc_source": medcalc_sha256() if args.task == "calculator" else None,
            "config": sha256(cfg), "model_revision": config["model"]["revision"], "options": options,
            "batch_size": 4, "accelerator": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "code": {**infer.code_hashes(), "e4_frozen": sha256(Path(frozen.__file__)), "e4_sft": sha256(Path(__file__))}}


def evaluate(args):
    cases, medcalc = read_cases(args)
    cases = cases[args.shard::args.shards]
    config = select_model(load_config(args.config), args.model)
    cap = args.max_tokens or CAPS[args.task]
    arm = "e4-b3-whole-sft" if args.arm == "direct" else "e4-b3-cot-sft"
    receipt = protocol(args, cases, args.config, config, arm, [])
    receipt.update(adapter_sha256=sha256(args.adapter), max_new_tokens=cap, shard=[args.shard, args.shards])
    save_baseline(args, cases, receipt, lambda: infer.AdapterRunner(config, {"whole": args.adapter}, 4),
                  lambda c: frozen.run_case(c, medcalc, args.arm, cap), ("final",), score=args.shards == 1)


def merge(args):
    """Join eval shards in panel order; every shard must share one protocol and together cover the task's cases."""
    order = [r["id"] for r in read_json(args.panels / "inputs.json.gz") if r["task"] == args.task]
    parts = [(read_json(p / "manifest.json"), read_json(p / "outputs.json")) for p in args.parts]
    same = lambda m: {k: v for k, v in m.items() if k not in ("ids", "shard")}
    if any(same(m) != same(parts[0][0]) for m, _ in parts):
        raise ValueError("B3 shards were run under different protocols")
    if sorted(m["shard"][0] for m, _ in parts) != list(range(parts[0][0]["shard"][1])):
        raise ValueError("B3 shards are missing or repeated")
    rows = {}
    for m, out in parts:
        if [r["id"] for r in out] != m["ids"]:
            raise ValueError("a B3 shard is incomplete")
        rows.update((r["id"], r) for r in out)
    if sorted(rows) != sorted(order):
        raise ValueError("B3 shards do not cover the task")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "manifest.json", {**same(parts[0][0]), "ids": order,
               "parts": [{"shard": m["shard"], "outputs": sha256(p / "outputs.json")} for (m, _), p in zip(parts, args.parts)]})
    write_json(args.output / "outputs.json", [rows[i] for i in order])
    if not (args.panels / "references.json.gz").exists():  # blind (held-out) panel: scored on the Mac
        return
    _, items = metrics.load_run(args.output, args.panels / "inputs.json.gz", args.panels / "references.json.gz")
    write_json(args.output / "summary.json", metrics.study(items, ("final",), calibrate=True))


def inference_args(parser):
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=(*SOURCES, "hops"))
    parser.add_argument("--model", default="0.8b", choices=("0.8b", "4b", "gemma1b"))
    parser.add_argument("--limit", type=int)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("build")
    prepare.add_argument("--mixture", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--targets", choices=("direct", "cot"), default="direct")
    prepare.add_argument("--tasks", nargs="+", choices=tuple(SOURCES))
    prepare.add_argument("--tokenizer", action="store_true", help="measure token lengths with the 0.8B tokenizer")
    score = commands.add_parser("eval")
    inference_args(score)
    score.add_argument("--adapter", type=Path, required=True)
    score.add_argument("--config", type=Path, required=True)
    score.add_argument("--arm", choices=("direct", "cot"), default="direct")
    score.add_argument("--max-tokens", type=int, help="output limit (default: B3's per-task CAPS)")
    score.add_argument("--shard", type=int, default=0)
    score.add_argument("--shards", type=int, default=1)
    join = commands.add_parser("merge")
    join.add_argument("--panels", type=Path, required=True)
    join.add_argument("--task", required=True, choices=(*SOURCES, "hops"))
    join.add_argument("--parts", type=Path, nargs="+", required=True)
    join.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"build": build, "eval": evaluate, "merge": merge}[args.command](args)
