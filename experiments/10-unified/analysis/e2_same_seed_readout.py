"""E2-d against E2-b with two seeds each (17 and 2), all scored on the same A6000 panels: seed-matched differences,
E2-b's own seed-to-seed difference, and the difference of two-seed means, per task (paired group bootstrap).

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2_same_seed_readout.py \
        --output experiments/10-unified/results/e2_same_seed_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import sha256, write_json

RUNS = {"b17": "runs/a6000/e2-capacity-eval-1/out/final", "b2": "runs/a6000/e2-capacity-s2-1/out/final",
        "d17": "runs/a6000/e2-polarity-s17-1/out/final", "d2": "runs/a6000/e2-polarity-s2-1/out/final",
        "u1": "runs/a6000/e2-capacity-eval-1/out/u1"}
PANELS = ("runs/a6000/e2-capacity-s2-1/out/panels", "runs/a6000/e2-polarity-s2-1/out/panels",
          "runs/a6000/e2-polarity-s17-1/out/panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = Path(PANELS[0])
    if len({sha256(Path(p) / "inputs.json.gz") for p in PANELS}) != 1:
        raise ValueError("the runs were scored on different panels")
    inputs, refs = panels / "inputs.json.gz", panels / "references.json.gz"
    runs = {k: {r["id"]: r for r in metrics.load_run(Path(v), inputs, refs)[1]} for k, v in RUNS.items()}
    report = {}
    for task in ("quantity", "kinship", "rules", "calculator", "hops"):
        ids = [i for i, r in runs["b2"].items() if r["task"] == task]
        rows = [runs["b2"][i] for i in ids]
        right = lambda k, i: int(runs[k][i]["right"])

        def interval(delta):
            low, high = metrics.clustered_interval(rows, delta)
            return {"difference": float(np.mean(delta)), "ci95": [low, high]}
        report[task] = {
            "accuracy": {k: float(np.mean([right(k, i) for i in ids])) for k in runs},
            "e2d_s17_minus_e2b_s17": interval([right("d17", i) - right("b17", i) for i in ids]),
            "e2d_s2_minus_e2b_s2": interval([right("d2", i) - right("b2", i) for i in ids]),
            "e2b_s2_minus_e2b_s17": interval([right("b2", i) - right("b17", i) for i in ids]),
            "e2d_s2_minus_e2d_s17": interval([right("d2", i) - right("d17", i) for i in ids]),
            "two_seed_mean_e2d_minus_e2b": interval([(right("d17", i) + right("d2", i)) / 2
                                                      - (right("b17", i) + right("b2", i)) / 2 for i in ids])}
    write_json(args.output, report)
    for task, r in report.items():
        fmt = lambda v: f"{100 * v['difference']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
        print(task, {k: round(100 * v, 1) for k, v in r["accuracy"].items()},
              "| d2-b2", fmt(r["e2d_s2_minus_e2b_s2"]), "| b2-b17", fmt(r["e2b_s2_minus_e2b_s17"]),
              "| means", fmt(r["two_seed_mean_e2d_minus_e2b"]))


if __name__ == "__main__":
    main()
