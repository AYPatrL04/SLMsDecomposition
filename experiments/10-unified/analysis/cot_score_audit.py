"""Audit of the whole-question baselines' answer score (teammate review, December 5, evening).

Whole-question arms (`e4_frozen_dev.run_case`, `e4_whole_sft.py eval`) record one signal, "own" = the mean token
probability of the LAST generated line. For reasoning-first outputs that line is "Answer: X", and B3-CoT's training
target writes X on the line before it, so the scored line mostly copies text the model has just written. This script
rescores the same saved generations with the mean token log-probability of the WHOLE generation ("sequence"), which
`generations.jsonl` already records, and reports both side by side; nothing is regenerated.

Each answered output row is joined to the generation with the same recorded last-line probability (to 12 decimals),
the same input and output token counts and the same parsed answer (`e4_frozen_dev.answer`); every join must be
unique in its whole-sequence score.

  Ranking is read on U2's group-disjoint 60/40 split (assessment half) and on all items: AURC and answer AUROC.
  On E7 it also gives the paired group-bootstrap difference of the pipeline's whole risk-coverage curve against each
  baseline's under either score.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/cot_score_audit.py \
        --output experiments/10-unified/results/cot_score_audit.json
"""
import argparse
from collections import defaultdict
import glob
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e7_b3_readout", HERE / "e7_b3_readout.py")
e7b3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e7b3)
spec = importlib.util.spec_from_file_location("e4_frozen_dev", HERE / "e4_frozen_dev.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
MEDCALC = {row["id"]: row for row in read_json(Path("data/medcalc/dev.inputs.json.gz"))}


def generations(pattern):
    rows = []
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path) as handle:
            rows += [json.loads(line) for line in handle if line.strip()]
    return rows


def rescored(folder, gens_pattern, inputs, refs):
    """Rows of a whole-question run with scores 'last line' (as recorded) and 'sequence' (whole generation)."""
    _, rows = metrics.load_run(folder, inputs, refs)
    raw = {o["id"]: o for o in read_json(folder / "outputs.json")}
    index = defaultdict(list)
    for g in generations(gens_pattern):
        if g.get("line_logprob") is not None:
            index[(round(math.exp(g["line_logprob"]), 12), g["input_tokens"], g["output_tokens"])].append(g)
    for r in rows:
        own = r["events"][-1]["signals"]["own"] if r["events"] else None
        if own is None or not r["answered"]:  # unanswered items rank last under either score; no join needed
            r["scores"] = {"last line": (own, None), "sequence": (None, None)}
            continue
        cost = raw[r["id"]]["cost"]
        match = [g for g in index.get((round(own, 12), cost["input_tokens"], cost["output_tokens"]), [])
                 if frozen.answer(r["task"], g) == raw[r["id"]]["answer"]]
        if len({g["mean_logprob"] for g in match}) != 1:
            raise ValueError(f"{folder}: {r['id']} joins {len(match)} generations")
        r["scores"] = {"last line": (own, None), "sequence": (math.exp(match[0]["mean_logprob"]), None)}
    return rows


def ranking(rows):
    fit, test = metrics.dev_split(rows)
    out = {}
    for name, part in (("assessment", test), ("all", rows)):
        out[name] = {"n": len(part), "accuracy": float(np.mean([r["right"] for r in part]))}
        for m in ("last line", "sequence"):
            scored = [(metrics.score_of(r, m), r["right"]) for r in part
                      if r["answered"] and metrics.score_of(r, m) is not None]
            out[name][m] = {"aurc": metrics.aurc(part, m), "auroc": metrics.auroc(scored),
                            "share_above_0.999": float(np.mean([s > 0.999 for s, _ in scored]))}
    return out, test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"e7_a6000": {}, "e7_v100_frozen": {}, "formal_v100": {}, "e7_cross_arm": {}}

    run, b3 = Path("runs/a6000/e7-a6000-1/out"), Path("runs/a6000/e7-b3-a6000-1/out")
    inputs, refs = run / "panels/inputs.json.gz", run / "panels/references.json.gz"
    arms = {"B3-CoT": (b3 / "cot/eval", str(b3 / "cot/eval/generations.jsonl")),
            "B3": (b3 / "direct/eval", str(b3 / "direct/eval/generations.jsonl")),
            **{f"frozen {a}": (run / "frozen" / a, str(run / "frozen" / a / "generations.jsonl"))
               for a in ("0.8b-direct", "0.8b-cot", "4b-cot")}}
    tests = {}
    for name, (folder, pattern) in arms.items():
        report["e7_a6000"][name], tests[name] = ranking(rescored(folder, pattern, inputs, refs))
    pipe = {n: e7b3.verification.add_scores(metrics.load_run(f, inputs, refs)[1])
            for n, f in (("pipeline", run / "tr"), ("pipeline seed 2", Path("runs/a6000/e7-a6000-seed2-1/out/tr-s2")))}
    for n, rows in pipe.items():
        _, test = metrics.dev_split(rows)
        tests[n] = test
        report["e7_a6000"][n] = {"assessment": {m: {"aurc": metrics.aurc(test, m), "auroc": metrics.auroc(
            [(metrics.score_of(r, m), r["right"]) for r in test if r["answered"] and metrics.score_of(r, m) is not None])}
            for m in ("final", "combined")}}
    for p in ("pipeline", "pipeline seed 2"):
        for base in ("B3-CoT", "frozen 4b-cot"):
            for m in ("last line", "sequence"):
                report["e7_cross_arm"][f"{p} final - {base} {m}"] = e7b3.cross_arm_aurc(tests[p], "final", tests[base], m)

    frozen = Path("runs/local/results-review-20261204/v100/e7-frozen-dev-1/out")
    for a in ("0.8b-cot", "4b-cot"):
        if (frozen / a / "generations.jsonl").exists():
            report["e7_v100_frozen"][a], _ = ranking(rescored(frozen / a, str(frozen / a / "generations.jsonl"), inputs, refs))
        else:
            report["e7_v100_frozen"][a] = "generations not kept"

    u1 = Path("runs/v100/u1-v100-eval-1/out")
    finputs, frefs = u1 / "panels/inputs.json.gz", u1 / "panels/references.json.gz"
    _, u1rows = metrics.load_run(u1 / "hybrid", finputs, frefs)
    four_b = rescored(Path("runs/v100/e4-frozen-4b-cot-merged"), "runs/v100/e4-frozen-4b-cot-3*/out/**/generations.jsonl",
                      finputs, frefs)
    for task in ("quantity", "kinship", "rules", "calculator", "hops"):
        entry = {}
        if task != "hops":
            cot = rescored(Path(f"runs/v100/e4-b3cot-merged/{task}"),
                           f"runs/v100/e4-b3cot-{task}-eval-*/out/**/generations.jsonl", finputs, frefs)
            entry["B3-CoT"], _ = ranking([r for r in cot if r["task"] == task])
        entry["frozen 4B, 2,048 tokens"], _ = ranking([r for r in four_b if r["task"] == task])
        mine = [r for r in u1rows if r["task"] == task]
        _, test = metrics.dev_split(mine)
        entry["U1"] = {part_name: {"accuracy": float(np.mean([r["right"] for r in part])),
                                   **{m: {"aurc": metrics.aurc(part, m), "auroc": metrics.auroc(
                                       [(metrics.score_of(r, m), r["right"]) for r in part
                                        if r["answered"] and metrics.score_of(r, m) is not None])}
                                      for m in ("final", "own") if m in part[0]["scores"]}}
                       for part_name, part in (("assessment", test), ("all", mine))}
        report["formal_v100"][task] = entry
    write_json(args.output, report)

    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    print("== E7 (A6000), assessment half: AURC / AUROC, last line -> sequence")
    for name, e in report["e7_a6000"].items():
        a = e["assessment"]
        if "last line" in a:
            print(f"  {name:20s} acc {100 * a['accuracy']:.1f} | last line {fmt(a['last line']['aurc'])} / "
                  f"{fmt(a['last line']['auroc'])} ({100 * a['last line']['share_above_0.999']:.0f}% > 0.999) | "
                  f"sequence {fmt(a['sequence']['aurc'])} / {fmt(a['sequence']['auroc'])}")
        else:
            print(f"  {name:20s} final {fmt(a['final']['aurc'])} / {fmt(a['final']['auroc'])} | "
                  f"combined {fmt(a['combined']['aurc'])} / {fmt(a['combined']['auroc'])}")
    for k, v in report["e7_cross_arm"].items():
        print(f"  {k:48s} {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print("== E7 V100 frozen, assessment half")
    for name, e in report["e7_v100_frozen"].items():
        if isinstance(e, str):
            print(f"  {name:10s} {e}")
            continue
        a = e["assessment"]
        print(f"  {name:10s} last line {fmt(a['last line']['aurc'])} / {fmt(a['last line']['auroc'])} | "
              f"sequence {fmt(a['sequence']['aurc'])} / {fmt(a['sequence']['auroc'])}")
    print("== formal tasks and MuSiQue (V100): all items, AURC / AUROC")
    for task, entry in report["formal_v100"].items():
        for name, e in entry.items():
            a = e["all"]
            if name == "U1":
                print(f"  {task:10s} {name:24s} acc {100 * a['accuracy']:.1f} | "
                      + " | ".join(f"{m} {fmt(v['aurc'])} / {fmt(v['auroc'])}" for m, v in a.items() if m != "accuracy"))
            else:
                print(f"  {task:10s} {name:24s} acc {100 * a['accuracy']:.1f} | last line {fmt(a['last line']['aurc'])} / "
                      f"{fmt(a['last line']['auroc'])} | sequence {fmt(a['sequence']['aurc'])} / {fmt(a['sequence']['auroc'])}")


if __name__ == "__main__":
    main()
