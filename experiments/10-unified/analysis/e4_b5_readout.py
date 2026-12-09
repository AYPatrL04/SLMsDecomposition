"""E4 B5 read-out: the formal-only pipeline (U1's translator, task solver, one parse retry, no learned fallback)
paired with U1's hybrid run on the same V100 outputs.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_b5_readout.py \
        --u1 runs/v100/u1-v100-eval-1/out \
        --b5 runs/v100/e4-b5-quantity-1/out/eval runs/local/results-review-20261204/v100/e4-b5-kinship-1/out/eval \
             runs/local/results-review-20261204/v100/e4-b5-rules-1/out/eval \
             runs/local/results-review-20261204/v100/e4-b5-calculator-1/out/eval \
        --output experiments/10-unified/results/e4_b5_readout.json

Path-matched B5 on the final version's translator (December 7; A6000, both seeds):

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_b5_readout.py \
        --u1 runs/a6000/e2-polarity-s17-1/out --arm final \
        --b5 runs/a6000/e4-b5-e2d-b3s2-a6000-1/out/b5-s17/{quantity,kinship,rules,calculator} \
        --output experiments/10-unified/results/e4_b5_e2d_s17.json    # and s2 with e2-polarity-s2-1, b5-s2
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json


def cost(rows, key):
    return float(np.mean([r["cost"][key] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--u1", type=Path, required=True, help="U1 V100 evaluation folder (hybrid/ and panels/)")
    parser.add_argument("--b5", type=Path, nargs="+", required=True, help="B5 eval folders, one per task")
    parser.add_argument("--arm", default="hybrid",
                        help="the pipeline's evaluation folder under --u1 (default hybrid; `final` for E2-d's A6000 runs)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs_path = args.u1 / "panels" / "inputs.json.gz", args.u1 / "panels" / "references.json.gz"
    refs = read_json(refs_path)
    _, u1 = metrics.load_run(args.u1 / args.arm, inputs, refs_path)
    u1_by = {r["id"]: r for r in u1}
    u1_raw = {r["id"]: r for r in read_json(args.u1 / args.arm / "outputs.json")}
    report = {}
    for folder in args.b5:
        _, b5 = metrics.load_run(folder, inputs, refs_path)
        raw = {r["id"]: r for r in read_json(folder / "outputs.json")}
        (task,) = {r["task"] for r in b5}
        rows = [r for r in b5]
        ids = [r["id"] for r in rows]
        base = [u1_by[i] for i in ids]
        delta = [int(r["right"]) - int(u1_by[r["id"]]["right"]) for r in rows]
        before = [metrics.correct(task, raw[i]["no_retry_answer"], refs[i]["answer"]) for i in ids]
        after = [r["right"] for r in rows]
        retried = [i for i in ids if raw[i]["retry_units"]]
        lost = [r for r, d in zip(rows, delta) if d == -1]
        report[task] = {
            "source": str(folder), "n": len(rows), "groups": len({r["group"] for r in rows}),
            "b5_accuracy": float(np.mean(after)), "b5_ci95": metrics.clustered_interval(rows, [float(x) for x in after]),
            "u1_accuracy": float(np.mean([r["right"] for r in base])),
            "b5_minus_u1": float(np.mean(delta)), "b5_minus_u1_ci95": metrics.clustered_interval(rows, delta),
            "only_b5_right": delta.count(1), "only_u1_right": delta.count(-1),
            "b5_unanswered": sum(not r["answered"] for r in rows),
            "b5_errors": dict(Counter(raw[i]["error"] for i in ids if raw[i]["error"])),
            "only_u1_right_by_b5_error": dict(Counter(raw[r["id"]]["error"] or "answered wrong" for r in lost)),
            # Did U1's answer path use a step the code could not handle (the learned fallback), or only code?
            "only_u1_right_by_u1_route": dict(Counter(
                "learned step on U1's answer path" if any(not e.get("code") and e.get("on_path")
                                                          for e in u1_raw[r["id"]]["events"])
                else "U1's answer path all code" for r in lost)),
            "retry": {"items_retried": len(retried),
                      "repaired": sum(a and not b for a, b in zip(after, before)),
                      "damaged": sum(b and not a for a, b in zip(after, before)),
                      "accuracy_without_retry": float(np.mean(before))},
            "cost_per_item": {k: {"b5": cost([raw[i] for i in ids], k), "u1": cost([u1_raw[i] for i in ids], k)}
                              for k in ("generation_calls", "input_tokens", "output_tokens", "batch_seconds_share")},
        }
    write_json(args.output, report)
    for task, r in report.items():
        print(task, json.dumps({k: v for k, v in r.items() if k not in ("source", "cost_per_item")}),
              {k: (round(v["b5"], 2), round(v["u1"], 2)) for k, v in r["cost_per_item"].items()})


if __name__ == "__main__":
    main()
