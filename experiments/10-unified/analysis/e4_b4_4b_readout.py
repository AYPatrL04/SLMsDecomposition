"""E4 B4 over B2: the CGRiC-style post-hoc claim gate (claims extracted from the frozen 4B's reasoning at 2,048 output
tokens, scored by the same two 0.8B adapters, weakest claim) against the 4B's own answer probability, on the assessment
half of U2's group-disjoint split, with U2's own and cross scores on the same items for reference.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_b4_4b_readout.py \
        --b4 runs/v100/e4-b4-b2-1/out --u1 runs/v100/u1-v100-eval-1/out --u2 runs/v100/u2-v100-eval-1/out \
        --output experiments/10-unified/results/e4_b4_4b_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json

TASKS = ("quantity", "kinship", "rules", "calculator", "hops")


def ranking(rows, method):
    scored = [(metrics.score_of(r, method), r["right"]) for r in rows
              if r["answered"] and metrics.score_of(r, method) is not None]
    return {"aurc": metrics.aurc(rows, method), "auroc": metrics.auroc(scored), "scored": len(scored)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("b4", "u1", "u2", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs = args.u1 / "panels" / "inputs.json.gz", args.u1 / "panels" / "references.json.gz"
    _, u2 = metrics.load_run(args.u2 / "full", args.u2 / "panels" / "inputs.json.gz", args.u2 / "panels" / "references.json.gz")
    u2_by = {r["id"]: r for r in u2}
    report = {}
    for task in TASKS:
        _, items = metrics.load_run(args.b4 / task, inputs, refs)
        _, test = metrics.dev_split(items)
        raw = read_json(args.b4 / task / "outputs.json")
        same = [u2_by[r["id"]] for r in test]
        report[task] = {
            "n": len(items), "assessment_n": len(test), "accuracy_4b": float(np.mean([r["right"] for r in items])),
            "claims_per_answer": float(np.mean([len(r.get("claim_graph", [])) for r in raw if r["answer"] is not None])),
            "4b_answer_probability": ranking(test, "final"), "b4_claim_gate": ranking(test, "cross"),
            "u2_same_items": {"accuracy": float(np.mean([r["right"] for r in same])),
                              "own": ranking(same, "own"), "cross": ranking(same, "cross")}}
    write_json(args.output, report)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
