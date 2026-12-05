"""E2-d read-out across its two seeds (17 and 2), each paired with E2-b seed 17 and U1 on the same A6000 panels, plus
the two-seed mean against E2-b and the wording audit of each seed.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2d_two_seed_readout.py \
        --seed17 runs/a6000/e2-polarity-s17-1/out --seed2 runs/a6000/e2-polarity-s2-1/out \
        --baselines runs/a6000/e2-capacity-eval-1/out --b3 runs/a6000/e4-b3-eval-a6000-1/out \
        --output experiments/10-unified/results/e2d_two_seed_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json

FRAMES = ("to_match", "take_for", "collect_before", "only_with_extra", "lacks", "pronoun", "q_short")


def paired(rows, other):
    delta = [int(r["right"]) - int(other[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("seed17", "seed2", "baselines", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--b3", type=Path, help="B3 (whole-question fine-tune) scored on the A6000, one folder per task")
    args = parser.parse_args()
    panels = args.seed2 / "panels"
    if sha256(panels / "inputs.json.gz") != sha256(args.seed17 / "panels" / "inputs.json.gz"):
        raise ValueError("the two seeds were scored on different panels")
    inputs, refs = panels / "inputs.json.gz", panels / "references.json.gz"
    load = lambda folder: {r["id"]: r for r in metrics.load_run(folder, inputs, refs)[1]}
    runs = {"seed17": load(args.seed17 / "final"), "seed2": load(args.seed2 / "final"),
            "e2b_s17": load(args.baselines / "final"), "u1": load(args.baselines / "u1")}
    report = {"tasks": {}, "wording": {}, "selection": {}}
    for task in ("quantity", "kinship", "rules", "calculator", "hops"):
        rows = {k: [r for r in v.values() if r["task"] == task] for k, v in runs.items()}
        two = rows["seed2"]
        mean_delta = [(int(runs["seed17"][r["id"]]["right"]) + int(r["right"])) / 2 - int(runs["e2b_s17"][r["id"]]["right"])
                      for r in two]
        report["tasks"][task] = {
            "accuracy": {k: float(np.mean([r["right"] for r in v])) for k, v in rows.items()},
            "seed17_minus_e2b": paired(rows["seed17"], runs["e2b_s17"]),
            "seed2_minus_e2b": paired(two, runs["e2b_s17"]),
            "seed2_minus_u1": paired(two, runs["u1"]),
            "seed2_minus_seed17": paired(two, runs["seed17"]),
            "two_seed_mean_minus_e2b": {"difference": float(np.mean(mean_delta)),
                                        "ci95": metrics.clustered_interval(two, mean_delta)},
            "seeds_agree": float(np.mean([runs["seed17"][r["id"]]["right"] == r["right"] for r in two]))}
    if args.b3:
        report["against_b3"] = {}
        for task in ("quantity", "kinship", "rules", "calculator"):
            b3 = load(args.b3 / task)
            rows = {seed: [r for r in runs[seed].values() if r["task"] == task] for seed in ("seed17", "seed2")}
            if sorted(b3) != sorted(r["id"] for r in rows["seed2"]):
                raise ValueError(f"B3 and E2-d cover different {task} questions")
            report["against_b3"][task] = {"b3_accuracy": float(np.mean([r["right"] for r in b3.values()])),
                                          **{f"{seed}_minus_b3": paired(rows[seed], b3) for seed in rows}}
    for seed, folder in (("seed17", args.seed17), ("seed2", args.seed2)):
        audit = read_json(folder / "wording_audit.json")
        report["wording"][seed] = {
            arm: {"passages": audit[arm]["accuracy"],
                  "sentences": {f: audit[arm]["sentence_accuracy"][f] for f in FRAMES if f in audit[arm]["sentence_accuracy"]}}
            for arm in ("ck2500", "ck5000", "ck7500", "final", "polarity-selected")}
        report["wording"][seed]["final"]["passage_errors"] = audit["final"]["passages"]
        report["selection"][seed] = read_json(folder / "selected.json")
    write_json(args.output, report)
    for task, r in report["tasks"].items():
        print(task, {k: round(100 * v, 1) for k, v in r["accuracy"].items()},
              "two-seed mean - E2-b", round(100 * r["two_seed_mean_minus_e2b"]["difference"], 1),
              [round(100 * x, 1) for x in r["two_seed_mean_minus_e2b"]["ci95"]])
    for task, r in report.get("against_b3", {}).items():
        print("vs B3", task, {k: (round(100 * v["difference"], 1), [round(100 * x, 1) for x in v["ci95"]])
                              for k, v in r.items() if k != "b3_accuracy"})
    print(json.dumps({s: {a: v["sentences"] for a, v in w.items() if a in ("final", "polarity-selected")}
                      for s, w in report["wording"].items()}, default=float)[:1500])


if __name__ == "__main__":
    main()
