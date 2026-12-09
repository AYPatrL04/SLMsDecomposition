"""E10 primary scorer: the 20 Holm-corrected tests of endpoints 2-5 and the E7 addendum (December 8, 2026).

Written before any formal held-out outcome was read, from the frozen decisions in
experiments/10-unified/e10/freeze.json ("endpoints", "statistics", "multiplicity", "thresholds", "e7_addendum").

Tests (each per task; the statistic is the two-seed mean of the per-seed statistic, with one shared resample):
  2  formal accuracy: final version minus the task-specific translator; holds if > -2.0 points       (4 tests)
  3  ranking the same answers: AURC(primary) minus AURC(8-sample self-consistency); holds if < delta,
     delta 0.01 formal (primary = own), 0.02 MuSiQue (primary = final hop's own probability)           (5 tests)
  4  pointing: hit rate of the weakest cross-scored path element minus case-specific chance;
     holds if > +0.25 formal, > 0 MuSiQue                                                             (5 tests)
  5  selective risk at each seed's frozen own-score cutoff; holds if risk < target for BOTH seeds       (4 tests)
  E7 2WikiMultiHopQA: ranking as endpoint 3 (delta 0.02), pointing as endpoint 4 (> 0)                 (2 tests)

Statistics, as frozen: group bootstrap with 2,000 resamples; accuracy, pointing and risk resample groups exactly as
unified_metrics.clustered_interval (default_rng(46), blocks of 100); paired AURC differences resample groups exactly as
e3_final_version.py (default_rng(17)). Groups: MathGAP canonical case, CLUTRR story, ProofWriter theory, MedCalc source
note, MuSiQue connected component, 2WikiMultiHopQA shared-article component.

p-values and Holm (the frozen documents give bounds and Holm but no p-value; this follows the earlier pre-registered
ladder tests, LADDER_ANALYSIS_SPEC.md H1/H4): one-sided bootstrap p = share of draws on the null side of the margin
(at or below a lower margin; at or above an upper one). Endpoint 5 requires both seeds, so its p is the larger of
the two seeds' p (intersection-union). Holm over the 20 tests (ladder_score.holm); a test holds if its Holm-adjusted
p < 0.05. Each test also reports its point estimate, its unadjusted two-sided 95% interval and whether the frozen
bound rule ("lower/upper 95% bound beyond the margin") holds without adjustment.

Modes:
  --check     held-out completeness, linkage and freeze verification; never opens an answer key
  --dev       the same computations on development data (A6000 E3/E5 run; task-specific translators from
              e2-capacity-eval-1), as a code test; --assessment restricts to the assessment halves so endpoint 3
              can be checked against e3_final_version.json
  --unblind   the one-time held-out scoring; requires --check to pass and --musique-system

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_score.py --check --musique-system final
    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_score.py --dev --assessment
    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_score.py --unblind --musique-system final
"""
import argparse
from collections import defaultdict
import datetime
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, sha256, write_json

RECEIPT = Path("experiments/10-unified/e10/freeze.json")
RESULTS = Path("experiments/10-unified/results")
FORMAL = ("quantity", "kinship", "rules", "calculator")
SEEDS = (17, 2)
ALPHA, REPLICATIONS = 0.05, 2000
MARGIN = {"accuracy": -0.02, "aurc_formal": 0.01, "aurc_hops": 0.02, "pointing_formal": 0.25, "pointing_hops": 0.0}
TARGET = {"quantity": 0.2, "kinship": 0.1, "rules": 0.2, "calculator": 0.2}
PART = {"quantity": "qh", "hops": "qh", "kinship": "kc", "calculator": "kc", "rules": "rules"}
V100, A6000 = Path("runs/v100"), Path("runs/a6000")


# ---------------------------------------------------------------- sources

def held_out(musique_system):
    """Every input of the held-out scoring, as (folder, inputs, references) plus self-consistency sample globs."""
    panel_in, panel_ref = Path("data/e10/panel/inputs.json.gz"), Path("runs/local/e10-keys/panel/references.json.gz")
    e7_in, e7_ref = Path("data/e10/e7/inputs.json.gz"), Path("runs/local/e10-keys/e7/references.json.gz")
    src = {"pipeline": {}, "sc": {}, "task_specific": {}}
    for seed in SEEDS:
        for task in (*FORMAL, "hops"):
            folder = V100 / f"e10-1g-hybrid-s{seed}-{PART[task]}/out/hybrid/{task}"
            src["pipeline"][(task, seed)] = (folder, panel_in, panel_ref)
            src["sc"][(task, seed)] = sorted(V100.glob(f"e10-1g-sc-s{seed}-*/out/sc/{task}/**/samples.json"))
        src["pipeline"][("e7", seed)] = (V100 / f"e10-e7-s{seed}/out/hybrid/hops", e7_in, e7_ref)
        src["sc"][("e7", seed)] = sorted(V100.glob(f"e10-e7-s{seed}/out/sc/hops/**/samples.json"))
    for task in FORMAL:
        folder = V100 / f"e10-1g-ts-{'rules' if task == 'rules' else 'qkc'}/out/task-specific/{task}"
        src["task_specific"][task] = (folder, panel_in, panel_ref)
    if musique_system == "e1":  # E1's pipeline answers with one seed (17); its self-consistency run is separate
        src["pipeline"][("hops", 17)] = (V100 / "e10-musique-1/out/e1-pipeline", panel_in, panel_ref)
        src["sc"][("hops", 17)] = sorted(V100.glob("e10-musique-sc-e1*/out/sc/hops/**/samples.json"))
        del src["pipeline"][("hops", 2)], src["sc"][("hops", 2)]
    return src


def development():
    run = A6000 / "e3e5-e2d-a6000-1/out"
    inputs, refs = run / "panels/inputs.json.gz", run / "panels/references.json.gz"
    src = {"pipeline": {}, "sc": {}, "task_specific": {}}
    for seed, arm in ((17, "full"), (2, "full-s2")):
        for task in (*FORMAL, "hops"):
            src["pipeline"][(task, seed)] = (run / arm, inputs, refs)
            src["sc"][(task, seed)] = [run / f"uncertainty-s{seed}/{task}/samples.json"]
    ts = A6000 / "e2-capacity-eval-1/out"
    for task in FORMAL:
        src["task_specific"][task] = (ts / f"task-specific-{task}", ts / "panels/inputs.json.gz",
                                      ts / "panels/references.json.gz")
    return src


# ---------------------------------------------------------------- checks that never read an answer key

def output_ids(folder, task):
    return [r["id"] for r in read_json(folder / "outputs.json") if task in (None, "e7") or r["task"] == task]


def check(src):
    problems = []
    verify = subprocess.run([sys.executable, "experiments/10-unified/analysis/e10_freeze.py", "--verify"],
                            capture_output=True, text=True)
    if verify.returncode:
        problems.append(f"freeze verification failed: {verify.stdout.strip()}")
    recorded = read_json(RECEIPT)["files"].get("e10_scorer", {}).get("scorer", {}).get("sha256")
    if recorded != sha256(Path(__file__)):
        problems.append("this scorer is not the one recorded in the freeze receipt (amendment 5)")
    for key, (folder, inputs, _) in list(src["pipeline"].items()) + [((t, "ts"), v) for t, v in src["task_specific"].items()]:
        manifest = folder / "manifest.json"
        if not (folder / "outputs.json").exists():
            problems.append(f"{key}: no outputs at {folder}")
            continue
        if read_json(manifest)["inputs"] != sha256(inputs):
            problems.append(f"{key}: outputs were made from other inputs")
    for (task, seed), files in src["sc"].items():
        folder = src["pipeline"][(task, seed)][0]
        if not (folder / "outputs.json").exists():
            continue
        ids = output_ids(folder, "e7" if task == "e7" else task)
        if not files:
            problems.append(f"self-consistency ({task}, seed {seed}): no samples")
            continue
        seen = []
        for path in files:
            protocol = read_json(path.parent / "protocol.json")
            if protocol["u2"] != sha256(folder / "manifest.json"):
                problems.append(f"{path}: drawn on other answers than {folder}")
            seen += [r["id"] for r in read_json(path)]
        if sorted(seen) != sorted(ids):
            problems.append(f"self-consistency ({task}, seed {seed}): {len(set(seen))} of {len(ids)} questions, "
                            f"{len(seen) - len(set(seen))} duplicates")
    return problems


# ---------------------------------------------------------------- loading (reads answer keys)

def load(source, task):
    folder, inputs, refs = source
    _, items = M.load_run(folder, inputs, refs, all_theory=True)
    return {r["id"]: r for r in items if task in ("e7", None) or r["task"] == task}


def attach_sc(items, files):
    samples = {r["id"]: r for path in files for r in read_json(path)}
    for id_, row in items.items():
        row["scores"]["self_consistency"] = (samples[id_]["agreement"], None)
        row["scores"]["p_true"] = (samples[id_]["p_true"], None)


# ---------------------------------------------------------------- bootstrap

def clustered_draws(groups, columns):
    """Resample groups exactly as unified_metrics.clustered_interval; returns per-column sums for every draw."""
    names = list(columns)
    totals = defaultdict(lambda: np.zeros(len(names)))
    for i, group in enumerate(groups):
        totals[group] += [columns[n][i] for n in names]
    a = np.array([totals[k] for k in sorted(totals)])
    rng = np.random.default_rng(46)
    sampled = np.concatenate([a[rng.integers(len(a), size=(size, len(a)))].sum(axis=1)
                              for size in [min(100, REPLICATIONS - i) for i in range(0, REPLICATIONS, 100)]])
    return {n: sampled[:, j] for j, n in enumerate(names)}, {n: float(a[:, j].sum()) for j, n in enumerate(names)}


def summary(point, draws, margin, side):
    """side 'lower': holds if the statistic exceeds margin; 'upper': if it is below margin."""
    if point is None or draws is None:
        return {"point": point, "ci95": None, "p": 1.0, "bound_holds": False, "margin": margin, "side": side}
    low, high = map(float, np.quantile(draws, (0.025, 0.975)))
    p = float(np.mean(draws <= margin)) if side == "lower" else float(np.mean(draws >= margin))
    bound = low > margin if side == "lower" else high < margin
    return {"point": float(point), "ci95": [low, high], "p": p, "bound_holds": bool(bound), "margin": margin,
            "side": side}


def ratio_draws(sums, num, den):
    good = sums[den] > 0
    if good.mean() < 0.975:  # as clustered_interval: too many resamples without a denominator
        return None
    out = np.full(len(good), np.nan)
    out[good] = sums[num][good] / sums[den][good]
    return out


# ---------------------------------------------------------------- endpoints

def accuracy_test(task, by_seed, ts):
    ids = list(ts)
    seeds = list(by_seed)
    columns = {f"right_{s}": [float(by_seed[s][i]["right"]) for i in ids] for s in seeds}
    columns["right_ts"] = [float(ts[i]["right"]) for i in ids]
    columns["n"] = [1.0] * len(ids)
    sums, full = clustered_draws([ts[i]["group"] for i in ids], columns)
    stat = lambda s: np.mean([s[f"right_{x}"] for x in seeds], axis=0) / s["n"] - s["right_ts"] / s["n"]
    out = summary(stat(full), stat(sums), MARGIN["accuracy"], "lower")
    out["accuracy"] = {**{f"seed{s}": full[f"right_{s}"] / full["n"] for s in seeds}, "task_specific":
                       full["right_ts"] / full["n"], "n": int(full["n"])}
    return out


def pointing_row(row):
    """None if the answer is right or has no labelled error; else (eligible, hit, chance)."""
    if row["right"] or not any(not good for good in row["labels"].values()):
        return None
    pointer = row["scores"]["cross"][1]
    if pointer not in row["labels"]:
        return (False, 0.0, 0.0)
    chance = sum(not v for v in row["labels"].values()) / len(row["labels"])
    return (True, float(not row["labels"][pointer]), chance)


def pointing_test(by_seed, margin):
    seeds = list(by_seed)
    ids = list(by_seed[seeds[0]])
    columns, funnel = {}, {}
    for s in seeds:
        rows = [by_seed[s][i] for i in ids]
        marks = [pointing_row(r) for r in rows]
        columns[f"num_{s}"] = [m[1] - m[2] if m and m[0] else 0.0 for m in marks]
        columns[f"den_{s}"] = [1.0 if m and m[0] else 0.0 for m in marks]
        eligible = [m for m in marks if m and m[0]]
        funnel[f"seed{s}"] = {
            "questions": len(rows), "wrong_or_refused": sum(not r["right"] for r in rows),
            "with_labelled_error_on_path": sum(m is not None for m in marks), "pointer_on_labelled_element": len(eligible),
            "correct_pointers": int(sum(m[1] for m in eligible)),
            "hit": float(np.mean([m[1] for m in eligible])) if eligible else None,
            "chance": float(np.mean([m[2] for m in eligible])) if eligible else None}
        funnel[f"seed{s}"]["hits_per_total_failure"] = (funnel[f"seed{s}"]["correct_pointers"] /
                                                        funnel[f"seed{s}"]["wrong_or_refused"]
                                                        if funnel[f"seed{s}"]["wrong_or_refused"] else None)
    sums, full = clustered_draws([by_seed[seeds[0]][i]["group"] for i in ids], columns)
    per_seed = [ratio_draws(sums, f"num_{s}", f"den_{s}") for s in seeds]
    draws = None
    if all(d is not None for d in per_seed):
        stack = np.vstack(per_seed)
        draws = stack[:, ~np.isnan(stack).any(axis=0)].mean(axis=0)  # resamples where every seed has a case
    point = (np.mean([full[f"num_{s}"] / full[f"den_{s}"] for s in seeds])
             if all(full[f"den_{s}"] for s in seeds) else None)
    out = summary(point, draws, margin, "lower")
    out["funnel"] = funnel
    return out


def risk_test(task, by_seed, cutoffs):
    per, p = {}, []
    for s, items in by_seed.items():
        rows = list(items.values())
        cutoff = cutoffs[f"seed{s}"][task]["cutoff"]
        accepted = [M.selected(r, "own", cutoff) for r in rows]
        columns = {"wrong": [float(a and not r["right"]) for a, r in zip(accepted, rows)],
                   "accepted": [float(a) for a in accepted]}
        sums, full = clustered_draws([r["group"] for r in rows], columns)
        risk = full["wrong"] / full["accepted"] if full["accepted"] else None
        draws = ratio_draws(sums, "wrong", "accepted")
        if draws is not None:
            draws = draws[~np.isnan(draws)]
        res = summary(risk, draws, TARGET[task], "upper")
        res.update(cutoff=cutoff, accepted=int(full["accepted"]), total=len(rows), errors_accepted=int(full["wrong"]),
                   coverage=full["accepted"] / len(rows))
        per[f"seed{s}"] = res
        p.append(res["p"])
    return {"point": max((v["point"] for v in per.values() if v["point"] is not None), default=None),
            "p": max(p), "bound_holds": all(v["bound_holds"] for v in per.values()), "margin": TARGET[task],
            "side": "upper", "per_seed": per, "note": "point = the larger seed risk; p = the larger seed p"}


def aurc_test(by_seed, primary, comparator, margin, secondary=()):
    """Paired AURC difference as e3_final_version.py: groups in first-seen order, default_rng(17)."""
    seeds = list(by_seed)
    groups = defaultdict(lambda: {s: [] for s in seeds})
    for s in seeds:
        for r in by_seed[s].values():
            groups[r["group"]][s].append(r)
    keys = list(groups)
    pairs = [(primary, comparator), *secondary]
    methods = sorted({m for pair in pairs for m in pair})
    rng = np.random.default_rng(17)
    boots = defaultdict(list)
    for _ in range(REPLICATIONS):
        pick = rng.integers(0, len(keys), len(keys))
        a = {s: {m: M.aurc([r for i in pick for r in groups[keys[i]][s]], m) for m in methods} for s in seeds}
        for x, y in pairs:
            boots[(x, y)].append(np.mean([a[s][x] - a[s][y] for s in seeds]))
    full = {s: {m: M.aurc(list(by_seed[s].values()), m) for m in methods} for s in seeds}
    point = lambda x, y: float(np.mean([full[s][x] - full[s][y] for s in seeds]))
    out = summary(point(primary, comparator), np.array(boots[(primary, comparator)]), margin, "upper")
    out["aurc"] = {f"seed{s}": full[s] for s in seeds}
    out["errors"] = {f"seed{s}": sum(not r["right"] for r in by_seed[s].values()) for s in seeds}
    out["secondary_two_sided"] = {f"{x}-{y}": {"point": point(x, y), "ci95": list(map(float, np.percentile(
        boots[(x, y)], [2.5, 97.5])))} for x, y in secondary}
    return out


def holm(tests):
    ordered = sorted(tests, key=lambda name: tests[name]["p"])
    running = 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * tests[name]["p"]))
        tests[name]["holm_p"] = running
        tests[name]["holds"] = running < ALPHA
    return tests


# ---------------------------------------------------------------- main

def score(src, cutoffs, assessment=False):
    tests, seeds_of = {}, defaultdict(list)
    for task, seed in src["pipeline"]:
        seeds_of[task].append(seed)
    data = {}
    for (task, seed), source in src["pipeline"].items():
        items = load(source, task)
        attach_sc(items, src["sc"][(task, seed)])
        if assessment:
            _, kept = M.dev_split(list(items.values()))
            items = {r["id"]: r for r in kept}
        data[(task, seed)] = items
    for task in FORMAL:
        by_seed = {s: data[(task, s)] for s in seeds_of[task]}
        ts = load(src["task_specific"][task], task)
        ts = {i: ts[i] for i in by_seed[seeds_of[task][0]]}
        tests[f"2:{task}"] = accuracy_test(task, by_seed, ts)
        tests[f"3:{task}"] = aurc_test(by_seed, "own", "self_consistency", MARGIN["aurc_formal"],
                                       secondary=(("cross", "own"), ("p_true", "own")))
        tests[f"4:{task}"] = pointing_test(by_seed, MARGIN["pointing_formal"])
        tests[f"5:{task}"] = risk_test(task, by_seed, cutoffs)
    for task, name in (("hops", "musique"), ("e7", "e7")):
        if task not in seeds_of:
            continue
        by_seed = {s: data[(task, s)] for s in seeds_of[task]}
        tests[f"3:{name}"] = aurc_test(by_seed, "final", "self_consistency", MARGIN["aurc_hops"],
                                       secondary=(("cross", "final"), ("own", "final")))
        tests[f"4:{name}"] = pointing_test(by_seed, MARGIN["pointing_hops"])
    return holm(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--unblind", action="store_true")
    parser.add_argument("--musique-system", choices=("e1", "final"))
    parser.add_argument("--assessment", action="store_true", help="--dev only: assessment halves")
    args = parser.parse_args()
    receipt = read_json(RECEIPT)
    if args.dev:
        tests = score(development(), receipt["thresholds"], args.assessment)
        out = RESULTS / f"e10_score_devtest{'_assessment' if args.assessment else ''}.json"
        write_json(out, {"mode": "development code test (not E10)", "assessment_only": args.assessment, "tests": tests})
        brief(tests)
        return
    if not args.musique_system:
        parser.error("--musique-system is required for --check and --unblind")
    decided = receipt["decisions"].get("scoring", {}).get("musique_system")
    if decided in ("e1", "final") and args.musique_system != decided:
        parser.error(f"the receipt records --musique-system {decided} (amendment 6)")
    src = held_out(args.musique_system)
    problems = check(src)
    if args.check or problems:
        print("\n".join(problems) if problems else "held-out inputs complete, linked and verified; nothing scored")
        raise SystemExit(1 if problems else 0)
    out = RESULTS / "e10_primary.json"
    if out.exists():
        raise SystemExit(f"{out} exists: E10 is scored once")
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    tests = score(src, receipt["thresholds"])
    write_json(out, {"scored_at": started, "receipt_sha256": sha256(RECEIPT), "scorer_sha256": sha256(Path(__file__)),
                     "musique_system": args.musique_system, "alpha": ALPHA, "family": len(tests), "tests": tests})
    brief(tests)


def brief(tests):
    for name, t in tests.items():
        ci = t.get("ci95")
        print(f"{name:14s} point {t['point'] if t['point'] is None else round(t['point'], 4)!s:>8}  "
              f"ci95 {[round(x, 4) for x in ci] if ci else '-'}  margin {t['margin']}  p {t['p']:.4f}  "
              f"holm {t['holm_p']:.4f}  {'HOLDS' if t['holds'] else 'fails'}")


if __name__ == "__main__":
    main()
