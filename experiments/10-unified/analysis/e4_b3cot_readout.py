"""E4 B3-CoT read-out: the 0.8B fine-tuned on gold step-by-step reasoning with B3's source parents and update budget,
scored on the V100 development panels (three shards per task, merged with `e4_whole_sft.py merge`), paired with
U1's hybrid run and with B3 (direct answers) on the same panels.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_b3cot_readout.py \
        --cot runs/v100/e4-b3cot-merged --u1 runs/v100/u1-v100-eval-1/out --b3 runs/v100 \
        --output experiments/10-unified/results/e4_b3cot_readout.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json

TASKS = ("quantity", "kinship", "rules", "calculator")


def accuracy(rows):
    return {"n": len(rows), "accuracy": float(np.mean([r["right"] for r in rows])),
            "ci95": metrics.clustered_interval(rows, [float(r["right"]) for r in rows])}


def paired(rows, first, second):
    delta = [int(first[r["id"]]["right"]) - int(second[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("cot", "u1", "b3", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs = args.u1 / "panels" / "inputs.json.gz", args.u1 / "panels" / "references.json.gz"
    _, u1 = metrics.load_run(args.u1 / "hybrid", inputs, refs)
    u1_by = {r["id"]: r for r in u1}
    report = {}
    for task in TASKS:
        _, cot = metrics.load_run(args.cot / task, inputs, refs)
        _, b3 = metrics.load_run(args.b3 / f"e4-b3-{task}-s17-1" / "out" / "eval", inputs, refs)
        cot_by, b3_by = {r["id"]: r for r in cot}, {r["id"]: r for r in b3}
        raw = {r["id"]: r for r in read_json(args.cot / task / "outputs.json")}
        manifest = read_json(args.cot / task / "manifest.json")
        scored = [(metrics.score_of(r, "final"), r["right"]) for r in cot
                  if r["answered"] and metrics.score_of(r, "final") is not None]
        b3_scored = [(metrics.score_of(r, "final"), r["right"]) for r in b3
                     if r["answered"] and metrics.score_of(r, "final") is not None]
        report[task] = {
            "b3_cot": accuracy(cot), "b3": accuracy([b3_by[r["id"]] for r in cot]),
            "u1": accuracy([u1_by[r["id"]] for r in cot]),
            "u1_minus_b3_cot": paired(cot, u1_by, cot_by), "b3_cot_minus_b3": paired(cot, cot_by, b3_by),
            "errors": dict(Counter(raw[i]["error"] for i in raw if raw[i].get("error"))),
            "max_new_tokens": manifest["max_new_tokens"],
            "output_tokens_per_item": float(np.mean([raw[i]["cost"]["output_tokens"] for i in raw])),
            "answer_auroc": {"b3_cot": metrics.auroc(scored), "b3": metrics.auroc(b3_scored)},
        }
    write_json(args.output, report)
    for task, r in report.items():
        f = lambda v: f"{100 * v['difference']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
        print(f"{task}: B3-CoT {100 * r['b3_cot']['accuracy']:.1f}  B3 {100 * r['b3']['accuracy']:.1f}  "
              f"U1 {100 * r['u1']['accuracy']:.1f} | U1-CoT {f(r['u1_minus_b3_cot'])} | CoT-B3 {f(r['b3_cot_minus_b3'])} | "
              f"errors {r['errors']} | tokens {r['output_tokens_per_item']:.0f} | AUROC {json.dumps(r['answer_auroc'], default=lambda x: round(x, 3))}")


if __name__ == "__main__":
    main()
