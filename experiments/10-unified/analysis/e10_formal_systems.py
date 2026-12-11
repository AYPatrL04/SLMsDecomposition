"""E10 endpoint 3b on the four formal tasks (held-out, V100; descriptive: paired CIs, no tests).

The freeze receipt lists 3b as: system comparisons against B3 direct (seeds 17 and 2), B3-CoT (seed 17, whole-output
score), archived B5 (whole-translation rejection) and the path-matched code-only control (reported separately in
e10_code_only_control.json); AUROC two ways, risk at coverage 20/50/80%, full-coverage accuracy, per-item time. MuSiQue's
3b was scored on December 7 (REPORT 11.51). Computed December 10, after the primary scoring, together with B3-CoT
seed 2 (descriptive run recorded in specs/e10-descriptive-2026-12-09.json before its outputs existed).

Ranking scores: the final version and B5, the producing adapter's own probability of the weakest path element (the
primary score); B3 direct, the answer's probability; B3-CoT, the whole output's mean token log-probability (REPORT
11.37). ProofWriter uses the all-theory rule. AUROC: among answered items, and over all items with refusals at the
bottom. Risk at coverage c: errors among the top c of all questions by score (refusals last), ties sharing their
average error as in unified_metrics.aurc. Per-item time: generation batch seconds per question. Differences: the final
version's two-seed mean minus the other system's two-seed mean, and same-seed pairs (final s17 - other s17, s2 - s2).

B3-CoT shards are first merged without answer keys (e4_whole_sft.py merge --panels data/e10/panel) into
runs/local/e10-b3cot-merged-s{17,2}/{task}.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_formal_systems.py
"""
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import write_json

HERE = Path(__file__).resolve().parent
OUT = Path("experiments/10-unified/results/e10_formal_systems.json")
V100, LOCAL = Path("runs/v100"), Path("runs/local")
PANEL = (Path("data/e10/panel/inputs.json.gz"), Path("runs/local/e10-keys/panel/references.json.gz"))
FORMAL = ("quantity", "kinship", "rules", "calculator")
B5_PART = {"quantity": "qr", "rules": "qr", "kinship": "kc", "calculator": "kc"}
COVERAGES = (0.2, 0.5, 0.8)


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = module("e10_score")


def load(folder, task):
    _, items = M.load_run(folder, *PANEL, all_theory=True)
    return {r["id"]: r for r in items if r["task"] == task}


def systems(task):
    src = S.held_out("final")["pipeline"]
    out = {f"final_s{s}": (load(src[(task, s)][0], task), "own") for s in (17, 2)}
    for s in (17, 2):
        out[f"b3_s{s}"] = (load(V100 / f"e10-b3-1/out/b3-s{s}/{task}", task), "final")
        out[f"b3cot_s{s}"] = (load(LOCAL / f"e10-b3cot-merged-s{s}/{task}", task), "sequence")
        out[f"b5_s{s}"] = (load(V100 / f"e10-1g-b5-s{s}-{B5_PART[task]}/out/b5-s{s}/{task}", task), "own")
    return out


def score(row, method):
    s = row["scores"][method][0]
    return s if row["answered"] and s is not None else -1.0


def risk_at(rows, method, coverage):
    groups = defaultdict(list)
    for r in rows:
        groups[score(r, method)].append(not r["right"])
    k, taken, errors = int(round(coverage * len(rows))), 0, 0.0
    for _, group in sorted(groups.items(), reverse=True):
        take = min(len(group), k - taken)
        errors += take * np.mean(group)
        taken += take
        if taken >= k:
            break
    return errors / k


def describe(rows, method):
    answered = [r for r in rows if r["answered"] and r["scores"][method][0] is not None]
    return {"accuracy": float(np.mean([r["right"] for r in rows])),
            "accuracy_ci95": M.clustered_interval(rows, [float(r["right"]) for r in rows]),
            "answered": len(answered) / len(rows),
            "aurc": M.aurc(rows, method),
            "auroc_answered": M.auroc([(r["scores"][method][0], r["right"]) for r in answered]),
            "auroc_all": M.auroc([(score(r, method), r["right"]) for r in rows]),
            "risk_at_coverage": {str(c): risk_at(rows, method, c) for c in COVERAGES},
            "seconds_per_item": float(np.mean([r["cost"].get("batch_seconds_share", 0.0) for r in rows]))}


def paired(ids, rows_of, first, second):
    """Mean correctness of the `first` runs minus that of the `second` runs, per question; group-bootstrap CI."""
    base = [rows_of[first[0]][i] for i in ids]
    delta = [np.mean([rows_of[f][i]["right"] for f in first]) - np.mean([rows_of[s][i]["right"] for s in second])
             for i in ids]
    return {"difference": float(np.mean(delta)), "ci95": M.clustered_interval(base, delta)}


def main():
    report = {}
    for task in FORMAL:
        runs = systems(task)
        ids = sorted(runs["final_s17"][0])
        for name, (rows, _) in runs.items():
            if sorted(rows) != ids:
                raise ValueError(f"{name} covers different {task} questions")
        rows_of = {k: v[0] for k, v in runs.items()}
        final = ["final_s17", "final_s2"]
        report[task] = {
            "n": len(ids),
            "systems": {k: {"score": m, **describe([rows[i] for i in ids], m)} for k, (rows, m) in runs.items()},
            "final_mean_minus": {f"{a}_mean": paired(ids, rows_of, final, [f"{a}_s17", f"{a}_s2"])
                                 for a in ("b3", "b3cot", "b5")},
            "same_seed": {f"final_s{s}_minus_{a}_s{s}": paired(ids, rows_of, [f"final_s{s}"], [f"{a}_s{s}"])
                          for a in ("b3", "b3cot", "b5") for s in (17, 2)},
            "b3cot_s2_minus_s17": paired(ids, rows_of, ["b3cot_s2"], ["b3cot_s17"])}
    write_json(OUT, report)
    pct = lambda d: f"{100 * d['difference']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
    for task, r in report.items():
        print(f"== {task} (n={r['n']})")
        for k, v in r["systems"].items():
            print(f"  {k:10s} acc {100 * v['accuracy']:5.1f}  ans {100 * v['answered']:5.1f}  AURC {v['aurc']:.3f}  "
                  f"AUROC {v['auroc_answered'] and round(v['auroc_answered'], 3)}/{v['auroc_all'] and round(v['auroc_all'], 3)}  "
                  f"risk@20/50/80 {[round(100 * x, 1) for x in v['risk_at_coverage'].values()]}  s/item {v['seconds_per_item']:.2f}")
        print("  final mean minus:", {k: pct(v) for k, v in r["final_mean_minus"].items()})
        print("  same seed:", {k: pct(v) for k, v in r["same_seed"].items()})
        print("  b3cot s2 - s17:", pct(r["b3cot_s2_minus_s17"]))


if __name__ == "__main__":
    main()
