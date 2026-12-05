"""E4 B2 read-out: the frozen 4B reasoning first with 2,048 output tokens (six V100 shards, merged with
`e4_frozen_dev.py merge`), paired with U1's hybrid run on every task, with the earlier 512-token 4B run on MuSiQue,
and on E1's fixed fit and assessment halves.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_frozen_4b_readout.py \
        --b2 runs/v100/e4-frozen-4b-cot-merged --u1 runs/v100/u1-v100-eval-1/out \
        --b2-512 runs/v100/u1-baselines-c-1/out/cot-4b --e1-manifest runs/local/future-e1/manifest.json \
        --output experiments/10-unified/results/e4_frozen_4b_readout.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json


def accuracy(rows):
    return {"n": len(rows), "accuracy": float(np.mean([r["right"] for r in rows])),
            "ci95": metrics.clustered_interval(rows, [float(r["right"]) for r in rows])}


def paired(rows, base_by):
    delta = [int(r["right"]) - int(base_by[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("b2", "u1", "b2-512", "e1-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs = args.u1 / "panels" / "inputs.json.gz", args.u1 / "panels" / "references.json.gz"
    _, b2 = metrics.load_run(args.b2, inputs, refs)
    _, u1 = metrics.load_run(args.u1 / "hybrid", inputs, refs)
    _, old = metrics.load_run(args.b2_512, inputs, refs)
    u1_by, old_by = {r["id"]: r for r in u1}, {r["id"]: r for r in old}
    raw = {r["id"]: r for r in read_json(args.b2 / "outputs.json")}
    old_raw = {r["id"]: r for r in read_json(args.b2_512 / "outputs.json")}
    report = {"by_task": {}, "musique": {}}
    for task, rows in metrics.per_task(b2).items():
        ids = [r["id"] for r in rows]
        report["by_task"][task] = {**accuracy(rows),
                                   "errors": dict(Counter(raw[i]["error"] for i in ids if raw[i].get("error"))),
                                   "u1_accuracy": accuracy([u1_by[i] for i in ids])["accuracy"],
                                   "u1_minus_b2": paired([u1_by[i] for i in ids], {r["id"]: r for r in rows}),
                                   "output_tokens_per_item": float(np.mean([raw[i]["cost"]["output_tokens"] for i in ids]))}
    hops = [r for r in b2 if r["task"] == "hops"]
    halves = {name: set(ids) for name, ids in read_json(args.e1_manifest).items() if name in ("fit", "assessment")}
    for name, keep in (("all_500", None), *halves.items()):
        rows = [r for r in hops if keep is None or r["id"] in keep]
        ids = [r["id"] for r in rows]
        report["musique"][name] = {
            "tokens_2048": accuracy(rows), "tokens_512": accuracy([old_by[i] for i in ids]),
            "2048_minus_512": paired(rows, old_by),
            "u1_selected_pair": accuracy([u1_by[i] for i in ids])["accuracy"],
            "cut_off_2048": sum(raw[i].get("error") == "generation_cap" for i in ids),
            "cut_off_512": sum(old_raw[i].get("error") == "generation_cap" for i in ids)}
    write_json(args.output, report)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
