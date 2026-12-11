"""E10 post-hoc correction to the first results table's panel B (December 8, 2026, after the primary scoring).

e10_tables.py (amendment 7(d), hashed in the freeze receipt and left unchanged) reports "own coverage at structural
risk": the largest own-score threshold set, among the answers structural refusal keeps, whose risk is at most
structural refusal's. That quantity is degenerate: the whole kept set attains exactly that risk, so it always returns
structural refusal's own coverage (a review pointed this out). This script reports the intended comparison, at
matched coverage over all answers: rank every answered item by the producing adapter's own score (refusals last, tied
scores sharing their average error, as unified_metrics.aurc) and read the risk at the coverage structural refusal
attains, with a group-bootstrap interval of the difference (own minus structural; resampled as clustered_interval,
default_rng(46)). POST HOC: chosen after the held-out outcomes were read; descriptive only.

Result (December 8): the difference is exactly zero on every task and seed. The own score is 0 on every answer whose
path failed a code check, which is exactly the set structural refusal removes, so ranking by the own score nests
structural refusal: at structural refusal's coverage both keep the same answers. The score can add value only below
that coverage, which the descriptive 1%/2% targets and the risk-coverage curves measure.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_tables_posthoc.py
"""
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import write_json

HERE = Path(__file__).resolve().parent
OUT = Path("experiments/10-unified/results/e10_tables_posthoc.json")


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def own_order_weights(rows, k):
    """Expected inclusion of each row in the own score's top k (ties shared evenly), refusals last."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        s = M.score_of(r, "own")
        groups[s if r["answered"] and s is not None else -1].append(i)
    weight, left = np.zeros(len(rows)), float(k)
    for _, idx in sorted(groups.items(), reverse=True):
        take = min(len(idx), left)
        weight[idx] = take / len(idx)
        left -= take
        if left <= 0:
            break
    return weight


def main():
    if not Path("experiments/10-unified/results/e10_primary.json").exists():
        raise SystemExit("E10 has not been scored")
    S, C = module("e10_score"), module("e10_code_only_control")
    src = S.held_out("final")
    report = {"note": ("post hoc (after the held-out outcomes were read); descriptive. The own score is 0 exactly on the "
                       "answers structural refusal removes, so at structural refusal's coverage both keep the same "
                       "answers; the score can add value only below that coverage"), "tasks": {}}
    for task in ("quantity", "kinship", "rules", "calculator"):
        report["tasks"][task] = {}
        for seed in (17, 2):
            rows = list(S.load(src["pipeline"][(task, seed)], task).values())
            kept = np.array([C.code_only(r)[1] for r in rows], dtype=float)
            wrong = np.array([not r["right"] for r in rows], dtype=float)
            k = kept.sum()
            w = own_order_weights(rows, k)
            sums, _ = S.clustered_draws([r["group"] for r in rows], {
                "own_wrong": w * wrong, "own_n": w, "st_wrong": kept * wrong, "st_n": kept})
            diff = sums["own_wrong"] / sums["own_n"] - sums["st_wrong"] / sums["st_n"]
            report["tasks"][task][f"seed{seed}"] = {
                "coverage": k / len(rows), "structural_risk": float((kept * wrong).sum() / k),
                "own_risk_at_same_coverage": float((w * wrong).sum() / w.sum()),
                "difference": float((w * wrong).sum() / w.sum() - (kept * wrong).sum() / k),
                "difference_ci95": list(map(float, np.quantile(diff, (0.025, 0.975))))}
            x = report["tasks"][task][f"seed{seed}"]
            print(f"{task:10s} s{seed:<2d} coverage {x['coverage']:.3f}  structural {x['structural_risk']:.4f}  "
                  f"own {x['own_risk_at_same_coverage']:.4f}  diff {x['difference']:+.4f} "
                  f"[{x['difference_ci95'][0]:+.4f}, {x['difference_ci95'][1]:+.4f}]")
    write_json(OUT, report)


if __name__ == "__main__":
    main()
