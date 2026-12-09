"""Run E4 frozen whole-question controls on the same five development panels.

Both arms allow MAX_TOKENS output tokens by default (the first direct run allowed 32, and the frozen 0.8B began
explaining before answering, so 5,462 of 6,912 answers were cut off). `--max-tokens` raises the limit: at 512 the
frozen 0.8B was still reasoning when cut off on 915-943 of 960 MathGAP passages, so the 4B bar runs with 2,048. Generations are saved every CHUNK questions, so a job cut
off at its time limit resumes where it stopped. `--shard K --shards N` runs every N-th case from K; `merge` joins
the shards in panel order and scores them.

    python experiments/10-unified/analysis/e4_frozen_dev.py run --panels P --model 0.8b --arm cot --output O/part-0 --shard 0 --shards 3
    python experiments/10-unified/analysis/e4_frozen_dev.py run --panels P --model 4b --arm cot --max-tokens 2048 --output O/part-0 --shard 0 --shards 6
    python experiments/10-unified/analysis/e4_frozen_dev.py run --panels P --model 0.8b --arm direct --max-tokens 2048 --tasks quantity rules --output O/part-0 --shard 0 --shards 3

`--tasks` keeps only those task families (before sharding); pass the same `--tasks` to `merge`.
    python experiments/10-unified/analysis/e4_frozen_dev.py merge --panels P --parts O/part-0 O/part-1 O/part-2 --output O

`--ids FILE` (a JSON list) keeps only those questions, for rerunning the cut-off answers with a longer limit; pass
the same file to `merge`. Decoding is greedy, so an answer that finished under the shorter limit would come out the
same; `splice` replaces only the base run's cut-off answers with the rerun's and reports, for any finished questions
included as a control, whether the rerun gave the same answer.
    python experiments/10-unified/analysis/e4_frozen_dev.py splice --panels P --base B --rerun R --output O
"""
import argparse
import ast
import json
import math
from pathlib import Path
import re
import time

import torch

from slm_decomposition import musique, stepsolve, unified_eval as inference, unified_metrics as metrics, xtasks
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger

# MedCalc notes for whole-question prompts: development rows, and the official test rows for E10 (December 7).
MEDCALC_SOURCES = ("data/medcalc/dev.inputs.json.gz", "data/medcalc/test.inputs.json.gz")


MAX_TOKENS, CHUNK = 512, 128
ANSWER = re.compile(r"^Answer:\s*(.+)$", re.I | re.M)


def prompt(case, medcalc, arm):
    task = case["task"]
    if task == "hops":
        return musique.prompt(case, case["units"][0]["source"], arm)
    if task == "calculator":
        row = medcalc[case["id"].rsplit("/", 1)[1]]
        evidence, question = row["note"], row["question"]
    else:
        units = case["units"]
        evidence = "\n".join(unit["source"] for unit in units if unit["kind"] != "question")
        question = case.get("question") or units[-1]["source"]
    rule = {"quantity": "Give a signed integer.",
            "kinship": "Give the family relationship in one term.",
            "rules": "Use True, False or Unknown according to the supplied facts and rules.",
            "calculator": "Give only the requested value, date or tuple without a unit label."}[task]
    reasoning = "Think step by step, then end with" if arm == "cot" else "End with"
    return f"{evidence}\n\nQuestion: {question}\n{rule} {reasoning} 'Answer: <answer>'."


def answer(task, record):
    values = ANSWER.findall(record["text"])
    if record["stop"] == "cap" or not values:
        return None
    value = values[-1].strip()
    if task in ("quantity", "calculator"):
        if task == "quantity":
            return int(value.rstrip(".")) if re.fullmatch(r"-?\d+\.?", value) else None
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
        if type(parsed) in (int, float):
            return parsed if math.isfinite(parsed) else None
        return parsed if type(parsed) in (str, tuple, list) else None
    value = value.rstrip(".")
    if task == "kinship":
        return xtasks.unspell(value.casefold())
    if task == "rules":
        return value.capitalize() if value.casefold() in ("true", "false", "unknown") else None
    return value


def run_case(case, medcalc, arm, max_tokens=MAX_TOKENS):
    kind = case["task"]
    (row,) = yield [inference.req("whole", prompt(case, medcalc, arm), max_tokens)]
    value = answer(kind, row)
    return {"id": case["id"], "task": kind, "answer": value,
            "error": "generation_cap" if row["stop"] == "cap" else ("malformed_answer" if value is None else None),
            "events": [{"id": "final", "boundary": "step", "code": None, "signals": {
                # "own": the last line ("Answer: X"); "sequence": the whole output (REPORT 11.37, E10 endpoint 3b).
                "own": inference.probability(row, "line_logprob"),
                "sequence": inference.probability(row, "mean_logprob")
            }}], "cost": inference.resources([row])}


def run(args):
    inputs, refs = args.panels / "inputs.json.gz", args.panels / "references.json.gz"
    keep = set(read_json(args.ids)) if args.ids else None
    cases = [case for case in read_json(inputs) if (not args.tasks or case["task"] in args.tasks)
             and (keep is None or case["id"] in keep)][args.shard::args.shards]
    medcalc = {row["id"]: row for path in MEDCALC_SOURCES for row in read_json(Path(path))}
    cfg = args.config
    config = select_model(load_config(cfg), args.model)
    receipt = {
        "arm": args.arm, "model": args.model, "ids": [case["id"] for case in cases],
        "shard": [args.shard, args.shards], "max_new_tokens": args.max_tokens,
        "inputs": sha256(inputs), "references": sha256(refs) if refs.exists() else None,
        "medcalc_source": {p: sha256(Path(p)) for p in MEDCALC_SOURCES},
        "options": [], "config": sha256(cfg), "model_revision": config["model"]["revision"],
        "batch_size": 4, "accelerator": ("mps" if config["model"]["device"] == "mps" else
                                          torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"),
        "code": {**inference.code_hashes(), "e4_baseline": sha256(Path(__file__))},
    }
    if args.tasks:
        receipt["tasks"] = sorted(args.tasks)
    if args.ids:
        receipt["ids_file"] = sha256(args.ids)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.is_file() and read_json(manifest) != receipt:
        raise ValueError("E4 baseline protocol changed")
    write_json(manifest, receipt)
    start = time.perf_counter()
    runner = inference.AdapterRunner(config, {"whole": None}, batch_size=4)
    ledger = Ledger(args.output / "generations.jsonl")  # appended after every chunk, so a cut-off job resumes
    results = {}
    for i in range(0, len(cases), args.chunk):
        chunk = cases[i:i + args.chunk]
        results.update(stepsolve.drive({case["id"]: run_case(case, medcalc, args.arm, args.max_tokens) for case in chunk},
                                       runner, ledger))
        print(f"{len(results)}/{len(cases)} cases", flush=True)
    write_json(args.output / "outputs.json", [results[id_] for id_ in receipt["ids"]])
    write_json(args.output / "runtime.json", {"wall_seconds": time.perf_counter() - start,
                                             "cuda_peak_bytes": torch.cuda.max_memory_allocated()})
    if args.shards == 1 and refs.exists():  # a blind (held-out) panel is scored on the Mac
        _, items = metrics.load_run(args.output, inputs, refs)
        write_json(args.output / "summary.json", metrics.study(items, ("final",), calibrate=True))


def merge(args):
    inputs, refs = args.panels / "inputs.json.gz", args.panels / "references.json.gz"
    keep = set(read_json(args.ids)) if args.ids else None
    order = [case["id"] for case in read_json(inputs) if (not args.tasks or case["task"] in args.tasks)
             and (keep is None or case["id"] in keep)]
    parts = [(read_json(p / "manifest.json"), read_json(p / "outputs.json"), read_json(p / "runtime.json"))
             for p in args.parts]
    first = parts[0][0]
    same = ("arm", "model", "max_new_tokens", "inputs", "references", "medcalc_source", "config", "model_revision",
            "batch_size", "accelerator", "code", "tasks", "ids_file")
    if any({k: m.get(k) for k in same} != {k: first.get(k) for k in same} for m, _, _ in parts):
        raise ValueError("E4 shards were run under different protocols")
    if sorted(m["shard"][0] for m, _, _ in parts) != list(range(first["shard"][1])):
        raise ValueError("E4 shards are missing or repeated")
    rows = {}
    for m, out, _ in parts:
        if [r["id"] for r in out] != m["ids"]:
            raise ValueError("an E4 shard is incomplete")
        rows.update((r["id"], r) for r in out)
    if sorted(rows) != sorted(order):
        raise ValueError("E4 shards do not cover the panel")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {**{k: v for k, v in first.items() if k != "shard"}, "ids": order,
               "parts": [{"shard": m["shard"], "outputs": sha256(p / "outputs.json")} for (m, _, _), p in zip(parts, args.parts)]}
    write_json(args.output / "manifest.json", receipt)
    write_json(args.output / "outputs.json", [rows[id_] for id_ in order])
    write_json(args.output / "runtime.json", {"wall_seconds": sum(r["wall_seconds"] for _, _, r in parts),
                                             "wall_seconds_longest_shard": max(r["wall_seconds"] for _, _, r in parts),
                                             "cuda_peak_bytes": max(r["cuda_peak_bytes"] for _, _, r in parts)})
    if keep is None:
        _, items = metrics.load_run(args.output, inputs, refs)
        write_json(args.output / "summary.json", metrics.study(items, ("final",), calibrate=True))


def splice(args):
    """The base run with each cut-off answer replaced by the longer-limit rerun's answer to the same question."""
    inputs, refs = args.panels / "inputs.json.gz", args.panels / "references.json.gz"
    base_m, rerun_m = read_json(args.base / "manifest.json"), read_json(args.rerun / "manifest.json")
    same = ("arm", "model", "inputs", "references", "medcalc_source", "config", "model_revision", "batch_size",
            "accelerator", "tasks")
    if {k: base_m.get(k) for k in same} != {k: rerun_m.get(k) for k in same}:
        raise ValueError("the rerun used a different protocol from the base run")
    if rerun_m["max_new_tokens"] <= base_m["max_new_tokens"]:
        raise ValueError("the rerun must allow more output tokens than the base run")
    base = read_json(args.base / "outputs.json")
    rerun = {r["id"]: r for r in read_json(args.rerun / "outputs.json")}
    cut = [r["id"] for r in base if r["error"] == "generation_cap"]
    if missing := [i for i in cut if i not in rerun]:
        raise ValueError(f"{len(missing)} cut-off answers were not rerun")
    controls = [r for r in base if r["error"] != "generation_cap" and r["id"] in rerun]
    rows = [rerun[r["id"]] if r["error"] == "generation_cap" else r for r in base]
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "manifest.json", {
        **{k: v for k, v in base_m.items() if k != "parts"}, "max_new_tokens": rerun_m["max_new_tokens"],
        "spliced": {"base": {"max_new_tokens": base_m["max_new_tokens"], "outputs": sha256(args.base / "outputs.json")},
                    "rerun": {"max_new_tokens": rerun_m["max_new_tokens"], "outputs": sha256(args.rerun / "outputs.json")},
                    "replaced": len(cut),
                    "controls": {"n": len(controls),
                                 "same_answer": sum(json.dumps(r["answer"]) == json.dumps(rerun[r["id"]]["answer"])
                                                    for r in controls),
                                 "same_output_tokens": sum(r["cost"]["output_tokens"] == rerun[r["id"]]["cost"]["output_tokens"]
                                                           for r in controls)}}})
    write_json(args.output / "outputs.json", rows)
    _, items = metrics.load_run(args.output, inputs, refs)
    write_json(args.output / "summary.json", metrics.study(items, ("final",), calibrate=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--panels", type=Path, required=True)
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--arm", choices=("direct", "cot"), required=True)
    one.add_argument("--model", choices=("0.8b", "4b"), required=True)
    one.add_argument("--shard", type=int, default=0)
    one.add_argument("--shards", type=int, default=1)
    one.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    one.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    one.add_argument("--tasks", nargs="+", choices=("quantity", "kinship", "rules", "calculator", "hops"))
    one.add_argument("--ids", type=Path, help="JSON list of question ids to run (default: every question)")
    one.add_argument("--chunk", type=int, default=CHUNK, help="questions per saved chunk; smaller for jobs that can be "
                     "pre-empted (batches form within a chunk, so it changes answers only through batch padding)")
    join = commands.add_parser("merge")
    join.add_argument("--panels", type=Path, required=True)
    join.add_argument("--parts", type=Path, nargs="+", required=True)
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--tasks", nargs="+", choices=("quantity", "kinship", "rules", "calculator", "hops"))
    join.add_argument("--ids", type=Path)
    graft = commands.add_parser("splice")
    graft.add_argument("--panels", type=Path, required=True)
    graft.add_argument("--base", type=Path, required=True, help="merged run with the shorter limit")
    graft.add_argument("--rerun", type=Path, required=True, help="merged rerun of its cut-off answers")
    graft.add_argument("--output", type=Path, required=True)
    parsed = parser.parse_args()
    {"run": run, "merge": merge, "splice": splice}[parsed.command](parsed)
