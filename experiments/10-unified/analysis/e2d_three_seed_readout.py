"""Final version (E2-d) read-out across its three training seeds (17, 2, 3) on the same A6000 development panels:
accuracy per seed, each seed paired with the rank-32 version (E2-b) seeds 17 and 2, the three-seed mean against the
rank-32 version's two-seed mean, seed-to-seed spread, the wording audit (held-out polarity frames) and each seed
against B3 (whole-question fine-tune, A6000). Development only.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2d_three_seed_readout.py \
        --seeds runs/a6000/e2-polarity-s17-1/out runs/a6000/e2-polarity-s2-1/out runs/a6000/e2-polarity-s3-1/out \
        --rank32 runs/a6000/e2-capacity-eval-1/out/final runs/a6000/e2-capacity-s2-1/out/final \
        --u1 runs/a6000/e2-capacity-eval-1/out/u1 --b3 runs/a6000/e4-b3-eval-a6000-1/out \
        --output experiments/10-unified/results/e2d_three_seed_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json

TASKS = ("quantity", "kinship", "rules", "calculator", "hops")
SEEDS = ("seed17", "seed2", "seed3")
FRAMES = ("to_match", "take_for", "collect_before", "only_with_extra", "lacks", "pronoun", "q_short")


def mean_diff(rows, first, second):
    """Paired difference of per-question means of two groups of runs, with the group-bootstrap interval."""
    delta = [np.mean([int(r[q["id"]]["right"]) for r in first]) - np.mean([int(r[q["id"]]["right"]) for r in second])
             for q in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, nargs=3, required=True)
    parser.add_argument("--rank32", type=Path, nargs=2, required=True)
    parser.add_argument("--u1", type=Path, required=True)
    parser.add_argument("--b3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = args.seeds[0] / "panels"
    for folder in args.seeds[1:]:
        if sha256(folder / "panels" / "inputs.json.gz") != sha256(panels / "inputs.json.gz"):
            raise ValueError(f"{folder} was scored on different panels")
    inputs, refs = panels / "inputs.json.gz", panels / "references.json.gz"
    load = lambda folder: {r["id"]: r for r in metrics.load_run(folder, inputs, refs)[1]}
    seeds = {s: load(f / "final") for s, f in zip(SEEDS, args.seeds)}
    rank32 = {"rank32_s17": load(args.rank32[0]), "rank32_s2": load(args.rank32[1])}
    u1 = load(args.u1)
    report = {"tasks": {}, "against_b3": {}, "wording": {}, "selection": {}}
    for task in TASKS:
        rows = [r for r in seeds["seed3"].values() if r["task"] == task]
        acc = {k: float(np.mean([v[r["id"]]["right"] for r in rows])) for k, v in {**seeds, **rank32, "u1": u1}.items()}
        report["tasks"][task] = {
            "n": len(rows), "accuracy": acc,
            "seed3_minus_rank32_mean": mean_diff(rows, [seeds["seed3"]], list(rank32.values())),
            "seed3_minus_seed_mean_17_2": mean_diff(rows, [seeds["seed3"]], [seeds["seed17"], seeds["seed2"]]),
            "three_seed_mean_minus_rank32_mean": mean_diff(rows, list(seeds.values()), list(rank32.values())),
            "three_seed_mean_minus_u1": mean_diff(rows, list(seeds.values()), [u1]),
            "all_three_agree": float(np.mean([len({seeds[s][r["id"]]["right"] for s in SEEDS}) == 1 for r in rows]))}
    for task in TASKS[:4]:
        b3 = load(args.b3 / task)
        rows = [r for r in seeds["seed3"].values() if r["task"] == task]
        if sorted(b3) != sorted(r["id"] for r in rows):
            raise ValueError(f"B3 and the final version cover different {task} questions")
        report["against_b3"][task] = {"b3_accuracy": float(np.mean([r["right"] for r in b3.values()])),
                                      "seed3_minus_b3": mean_diff(rows, [seeds["seed3"]], [b3]),
                                      "three_seed_mean_minus_b3": mean_diff(rows, list(seeds.values()), [b3])}
    for seed, folder in zip(SEEDS, args.seeds):
        audit = read_json(folder / "wording_audit.json")
        report["wording"][seed] = {
            arm: {"passages": audit[arm]["accuracy"],
                  "sentences": {f: audit[arm]["sentence_accuracy"][f]["accuracy"]
                                for f in FRAMES if f in audit[arm]["sentence_accuracy"]}}
            for arm in ("final", "polarity-selected")}
        report["wording"][seed]["final"]["passage_errors"] = audit["final"]["passages"]
        report["selection"][seed] = read_json(folder / "selected.json")["selected"]
    write_json(args.output, report)
    pct = lambda d: (round(100 * d["difference"], 1), [round(100 * x, 1) for x in d["ci95"]])
    for task, r in report["tasks"].items():
        print(task, {k: round(100 * v, 1) for k, v in r["accuracy"].items()},
              "| s3-rank32", pct(r["seed3_minus_rank32_mean"]), "| s3-(17,2)", pct(r["seed3_minus_seed_mean_17_2"]),
              "| 3seed-rank32", pct(r["three_seed_mean_minus_rank32_mean"]), "| agree", round(100 * r["all_three_agree"], 1))
    for task, r in report["against_b3"].items():
        print("vs B3", task, round(100 * r["b3_accuracy"], 1), pct(r["seed3_minus_b3"]), pct(r["three_seed_mean_minus_b3"]))
    for seed, w in report["wording"].items():
        print(seed, report["selection"][seed], {a: {k: round(100 * v, 1) for k, v in x["sentences"].items()}
                                                 for a, x in w.items()}, w["final"]["passages"])


if __name__ == "__main__":
    main()
