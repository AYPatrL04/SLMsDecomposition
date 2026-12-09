"""B3 (whole-question direct-answer fine-tunes) seed 2 against seed 17, and the final version against B3 averaged over
both seeds (December 7, development only, CPU, saved A6000 outputs).

Seed 2 was retrained with seed 17's data, config and update budget (`e4-b5-e2d-b3s2-a6000-1/out/b3-s2`) and scored on
the same panels as seed 17's A6000 rescoring (`e4-b3-eval-a6000-1`) and E2-d's A6000 runs.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_b3_seed2_readout.py \
        --output experiments/10-unified/results/e4_b3_seed2_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import write_json

S17 = Path("runs/a6000/e4-b3-eval-a6000-1/out")
S2 = Path("runs/a6000/e4-b5-e2d-b3s2-a6000-1/out/b3-s2-eval")
E2D = {"seed17": Path("runs/a6000/e2-polarity-s17-1/out/final"), "seed2": Path("runs/a6000/e2-polarity-s2-1/out/final")}
PANELS = Path("runs/a6000/e2-polarity-s17-1/out/panels")


def interval(rows, delta):
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs = PANELS / "inputs.json.gz", PANELS / "references.json.gz"
    load = lambda folder: {r["id"]: r for r in metrics.load_run(folder, inputs, refs)[1]}
    e2d = {k: load(v) for k, v in E2D.items()}
    report = {}
    for task in ("quantity", "kinship", "rules", "calculator"):
        a, b = load(S17 / task), load(S2 / task)
        if sorted(a) != sorted(b):
            raise ValueError(f"{task}: the two seeds were scored on different questions")
        ids = sorted(a)
        rows = [b[i] for i in ids]
        b3_mean = {i: (int(a[i]["right"]) + int(b[i]["right"])) / 2 for i in ids}
        e2d_mean = {i: (int(e2d["seed17"][i]["right"]) + int(e2d["seed2"][i]["right"])) / 2 for i in ids}
        report[task] = {
            "n": len(ids),
            "accuracy": {"B3 seed 17": float(np.mean([a[i]["right"] for i in ids])),
                         "B3 seed 2": float(np.mean([b[i]["right"] for i in ids])),
                         "final version, two-seed mean": float(np.mean(list(e2d_mean.values())))},
            "B3 seed 2 minus seed 17": interval(rows, [int(b[i]["right"]) - int(a[i]["right"]) for i in ids]),
            "B3 seeds agree": float(np.mean([a[i]["right"] == b[i]["right"] for i in ids])),
            "final version minus B3, two-seed means": interval(rows, [e2d_mean[i] - b3_mean[i] for i in ids]),
            "final version seed 2 minus B3 seed 2": interval(
                rows, [int(e2d["seed2"][i]["right"]) - int(b[i]["right"]) for i in ids])}
    write_json(args.output, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
