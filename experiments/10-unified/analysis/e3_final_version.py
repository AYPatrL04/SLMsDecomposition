"""E3 on the final version, both seeds (December 7, development only, CPU, saved A6000 outputs).

`e3e5-e2d-a6000-1` answered the five development panels with E2-d seed 17 (`full`) and seed 2 (`full-s2`), each
cross-scored by the other seed, and drew 8 samples per question for self-consistency plus a P(True) query
(`uncertainty-s{17,2}/<task>/samples.json`). On the assessment half of the group-disjoint split, with ProofWriter's
all-theory rule and 2,000 resamples of problem groups:

  aurc         own, cross, last step ("final"), self-consistency, P(True), per seed
  diff         paired differences per seed, and the two-seed mean of each difference (one shared resample of groups)
  audit        how often the 8 samples are unanimous on wrong and on right answers, and self-consistency's AUROC
  v100         when `e2d-v100-eval-1` is present: per-question agreement of answers and own/cross scores with the
               V100 rerun of the same seeds (all 6,912 questions)

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e3_final_version.py \
        --output experiments/10-unified/results/e3_final_version.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, write_json

RUN = Path("runs/a6000/e3e5-e2d-a6000-1/out")
V100 = Path("runs/v100/e2d-v100-eval-1/out")
SEEDS = {"seed17": ("full", "uncertainty-s17"), "seed2": ("full-s2", "uncertainty-s2")}
TASKS = ("quantity", "kinship", "rules", "calculator", "hops")
METHODS = ("own", "cross", "final", "self_consistency", "p_true")
PAIRS = (("cross", "self_consistency"), ("own", "self_consistency"), ("cross", "own"), ("cross", "p_true"),
         ("own", "final"), ("cross", "final"))


def load(folder, all_theory=True):
    panels = RUN / "panels"
    return M.load_run(folder, panels / "inputs.json.gz", panels / "references.json.gz", all_theory)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    items = {seed: load(RUN / run) for seed, (run, _) in SEEDS.items()}
    report = {"tasks": {}}
    for task in TASKS:
        tests, out = {}, {"aurc": {}, "diff": {}, "audit": {}}
        for seed, (_, folder) in SEEDS.items():
            samples = {r["id"]: r for r in read_json(RUN / folder / task / "samples.json")}
            rows = [r for r in items[seed] if r["task"] == task]
            for r in rows:
                r["scores"]["self_consistency"] = (samples[r["id"]]["agreement"], None)
                r["scores"]["p_true"] = (samples[r["id"]]["p_true"], None)
            _, tests[seed] = M.dev_split(rows)
            test = tests[seed]
            out["aurc"][seed] = {m: M.aurc(test, m) for m in METHODS}
            out["aurc"][seed]["accuracy"] = float(np.mean([r["right"] for r in test]))
            answered = [r for r in test if r["answered"]]
            wrong = [r for r in answered if not r["right"]]
            right = [r for r in answered if r["right"]]
            out["audit"][seed] = {
                "answered": len(answered), "wrong": len(wrong),
                "wrong_unanimous": sum(M.score_of(r, "self_consistency") == 1.0 for r in wrong),
                "right_unanimous_share": float(np.mean([M.score_of(r, "self_consistency") == 1.0 for r in right]))
                if right else None,
                "auroc": {m: M.auroc([(M.score_of(r, m), r["right"]) for r in answered
                                      if M.score_of(r, m) is not None]) for m in METHODS}}
        if [r["group"] for r in tests["seed17"]] != [r["group"] for r in tests["seed2"]]:
            raise ValueError(f"{task}: the two seeds' assessment halves differ")
        groups = defaultdict(lambda: {"seed17": [], "seed2": []})
        for seed, test in tests.items():
            for r in test:
                groups[r["group"]][seed].append(r)
        keys = list(groups)
        rng = np.random.default_rng(17)
        boots = defaultdict(list)
        for _ in range(2000):
            pick = rng.integers(0, len(keys), len(keys))
            a = {seed: {m: M.aurc([r for i in pick for r in groups[keys[i]][seed]], m) for m in METHODS}
                 for seed in SEEDS}
            for x, y in PAIRS:
                d = [a[s][x] - a[s][y] for s in SEEDS]
                boots[(x, y, "seed17")].append(d[0])
                boots[(x, y, "seed2")].append(d[1])
                boots[(x, y, "mean")].append(np.mean(d))
        for x, y in PAIRS:
            point = {s: out["aurc"][s][x] - out["aurc"][s][y] for s in SEEDS}
            point["mean"] = float(np.mean(list(point.values())))
            out["diff"][f"{x}-{y}"] = {k: [v, *np.percentile(boots[(x, y, k)], [2.5, 97.5]).tolist()]
                                       for k, v in point.items()}
        out["n"], out["groups"] = len(tests["seed17"]), len(keys)
        report["tasks"][task] = out
    if (V100 / "full-s2" / "outputs.json").exists():
        panels = V100 / "panels"
        report["v100"] = {}
        for seed, (run, _) in SEEDS.items():
            a = {r["id"]: r for r in items[seed]}
            b = {r["id"]: r for r in M.load_run(V100 / run, panels / "inputs.json.gz", panels / "references.json.gz",
                                                 True)[1]}
            per = {}
            for task in TASKS:
                ids = [i for i in a if a[i]["task"] == task]
                same = [i for i in ids if a[i]["right"] == b[i]["right"]]
                per[task] = {"same_right": len(same) / len(ids)}
                for m in ("own", "cross"):
                    pairs = [(M.score_of(a[i], m), M.score_of(b[i], m)) for i in ids
                             if M.score_of(a[i], m) is not None and M.score_of(b[i], m) is not None]
                    x, y = np.array(pairs).T
                    per[task][m] = {"pearson": float(np.corrcoef(x, y)[0, 1]),
                                    "median_abs_difference": float(np.median(np.abs(x - y))),
                                    "a6000_aurc": M.aurc([a[i] for i in ids], m),
                                    "v100_aurc": M.aurc([b[i] for i in ids], m)}
            report["v100"][seed] = per
    write_json(args.output, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
