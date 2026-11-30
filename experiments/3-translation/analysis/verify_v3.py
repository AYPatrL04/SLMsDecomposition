"""V3 (plan Section 16): a step verifier whose only learned part is the public V0 model.

Step score = S x K x L:
  S  soundness: V0's lowest entailment score over the step's own statements (None -> 1.0, unparseable -> 0.0);
  K  completeness (CLUTRR): the share of supported relations (stated by either candidate, V0 >= 0.5)
     the step implies (verify.completeness);
  L  the translator's exp(mean token log-probability).
Nothing is fitted. Conditions: C0, C2, C3, C4 (L), C5 (S), C9 (S x L), C10 (S x K x L, V3), C11 (S x K), C8.
MedCalc uses C9 only (no K; Section 16). Thresholds for early stopping come from each task's dev split.

    python experiments/3-translation/analysis/verify_v3.py \
        --scores runs/a6000/v-verifier-1/out/scores --fresh runs/a6000/v3-test2-1/out
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_failures as vf  # noqa: E402
from slm_decomposition import verify  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

RULES = {"C9": "S*L", "C10": "S*K*L", "C11": "S*K"}
SPLITS = {"clutrr": ("dev", "test", "test2"), "medcalc": ("dev", "test")}
CONDITIONS = {"clutrr": ["C0", "C2", "C3", "C4", "C5", "C9", "C10", "C11", "C8"],
              "medcalc": ["C0", "C2", "C3", "C4", "C5", "C9", "C8"]}
STOPPERS = {"v3": "C10", "verifier only (S*K)": "C11", "S*L": "C9", "logprob": "C4", "v0": "C5", "agreement": "C2"}
PRIMARY = {"clutrr": "v3", "medcalc": "S*L"}


def merge_scores(directories):
    scores = {name: {} for name in va.VERIFIERS + ("logprob",)}
    for d in directories:
        if d and Path(d).exists():
            for name, files in va.load_scores(d).items():
                scores[name].update(files)
    return scores


def load(task, split, scores):
    problems = va.load_steps(task, split, scores)
    vf.annotate(task, problems)
    v0 = scores["v0"].get(f"units-{task}-{split}", {})
    for p in problems:
        if task == "clutrr":
            pieces = verify.clutrr_steps(p["row"])
            for st, (_, premise) in zip(p["steps"], pieces):
                texts = [st[s]["text"] for s in va.SIZES]
                for s in va.SIZES:
                    st[s]["K"] = verify.completeness(st[s]["text"], texts, premise, v0)
        else:
            for st in p["steps"]:
                for s in va.SIZES:
                    st[s]["K"] = 1.0
    return problems


def step_score(c, rule):
    S, L, K = max(vf.value(c, "v0"), 0.0), max(vf.value(c, "logprob"), 0.0), c["K"]
    return {"S*L": S * L, "S*K*L": S * K * L, "S*K": S * K}[rule]


def choose(st, cond, rng=None):
    if cond not in RULES:
        return va.choose(st, cond, rng)
    if st["agree"]:
        return "0.8b"
    passing = [s for s in va.SIZES if not st[s]["flags"]] or list(va.SIZES)
    return max(passing, key=lambda s: step_score(st[s], RULES[cond]))


def run_conditions(task, problems, draws=20):
    out = {}
    for c in CONDITIONS[task]:
        if c == "C3":
            per = [[va.answer(task, p, [choose(st, c, random.Random(f"{d}|{p['id']}|{j}"))
                                        for j, st in enumerate(p["steps"])]) for p in problems] for d in range(draws)]
            out[c] = {"correct": per[0], "mean_accuracy": sum(map(sum, per)) / (draws * len(problems))}
        else:
            picks = [[choose(st, c) for st in p["steps"]] for p in problems]
            correct = [va.answer(task, p, pk) for p, pk in zip(problems, picks)]
            out[c] = {"correct": correct, "picks": picks, "mean_accuracy": sum(correct) / len(correct)}
    return out


def confidence(problem, picks, stopper):
    vals = []
    for st, s in zip(problem["steps"], picks):
        c = st[s]
        if stopper == "agreement":
            vals.append(1.0 if st["agree"] else 0.0)
        elif stopper == "logprob":
            vals.append(max(vf.value(c, "logprob"), 0.0))
        elif stopper == "v0":
            vals.append(max(vf.value(c, "v0"), 0.0))
        else:
            vals.append(step_score(c, RULES[STOPPERS[stopper]]))
    return min(vals) if vals else 1.0


def stoppers(task):
    return [s for s in STOPPERS if STOPPERS[s] in CONDITIONS[task]]


def early_stopping(task, problems, conds, dev_thresholds):
    out = {}
    for name in stoppers(task):
        cond = STOPPERS[name]
        conf = [confidence(p, pk, name) for p, pk in zip(problems, conds[cond]["picks"])]
        correct = conds[cond]["correct"]
        entry = {"condition": cond, "aurc": va.aurc(conf, correct), "conf": conf, "correct": correct}
        if name == "agreement":
            entry["grid"] = [va.selective(conf, correct, 1.0)]
        else:
            entry["grid"] = [va.selective(conf, correct, t) for t in va.THRESHOLDS]
            thresholds = dev_thresholds[name] if dev_thresholds else {str(c): va.threshold_for(conf, c) for c in va.COVERAGES}
            entry["thresholds"] = thresholds
            entry["coverage_targets"] = {str(c): va.selective(conf, correct, thresholds[str(c)]) for c in va.COVERAGES}
        out[name] = entry
    return out


def decisive_picks(problems):
    """Pick rates on steps where the candidates disagree, both pass the code checks and exactly one is right."""
    rules = {"C4 (L)": lambda c: max(vf.value(c, "logprob"), 0.0), "C5 (S)": lambda c: max(vf.value(c, "v0"), 0.0)}
    rules.update({f"{k} ({v})": (lambda r: lambda c: step_score(c, r))(v) for k, v in RULES.items()})
    hits = defaultdict(lambda: defaultdict(list))
    n = 0
    for r, w in vf.decisive(problems):
        n += 1
        for name, f in rules.items():
            hits[name]["all"].append(f(r) > f(w))
            hits[name][w["error"]].append(f(r) > f(w))
    return {"steps": n, "rates": {name: {e: [sum(h) / len(h), len(h)] for e, h in d.items()} for name, d in hits.items()}}


def baselines(fresh):
    out = {}
    for mode in ("direct", "cot"):
        f = Path(fresh) / "baseline-4b" / f"clutrr-{mode}" / "scores.json"
        if f.exists():
            out[f"frozen 4B {mode}"] = read_json(f)["accuracy"]["all"]["accuracy"]
    for size, run in (("0.8b", "clutrr-0.8b/test2-final"), ("4b", "clutrr-4b/test2-update-100")):
        f = Path(fresh) / run / "scores.json"
        if f.exists():
            out[f"translator {size} alone"] = read_json(f)["answers"]["all"]["accuracy"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=va.ROOT / "runs/a6000/v-verifier-1/out/scores")
    parser.add_argument("--fresh", type=Path, default=va.ROOT / "runs/a6000/v3-test2-1/out")
    parser.add_argument("--splits", nargs="*", help="Limit to task-split pairs such as clutrr-dev")
    parser.add_argument("--output", type=Path, default=va.ROOT / "experiments/3-translation/results/verify_v3_results.json")
    args = parser.parse_args()
    scores = merge_scores([args.scores, args.fresh / "scores"])
    report = {}
    for task, splits in SPLITS.items():
        dev_thresholds = None
        for split in splits:
            if args.splits and f"{task}-{split}" not in args.splits:
                continue
            if split == "test2" and not (va.ROOT / verify.FRESH[(task, split)]["0.8b"]).exists():
                print(f"\n{task} {split}: translator outputs not fetched yet; skipped")
                continue
            problems = load(task, split, scores)
            conds = run_conditions(task, problems)
            stop = early_stopping(task, problems, conds, dev_thresholds)
            if split == "dev":
                dev_thresholds = {n: e["thresholds"] for n, e in stop.items() if "thresholds" in e}
            acc = {c: conds[c]["mean_accuracy"] for c in CONDITIONS[task]}
            c3, c8 = acc["C3"], acc["C8"]
            test = {}
            if task == "clutrr":
                test = {"H1: C10 vs C4": va.mcnemar(conds["C10"]["correct"], conds["C4"]["correct"]),
                        "H2: C11 vs C4": va.mcnemar(conds["C11"]["correct"], conds["C4"]["correct"]),
                        "completeness: C10 vs C9": va.mcnemar(conds["C10"]["correct"], conds["C9"]["correct"]),
                        "translator signal: C10 vs C11": va.mcnemar(conds["C10"]["correct"], conds["C11"]["correct"]),
                        "C10 vs C0": va.mcnemar(conds["C10"]["correct"], conds["C0"]["correct"])}
                best = "C10"
            else:
                test = {"C9 vs C4": va.mcnemar(conds["C9"]["correct"], conds["C4"]["correct"]),
                        "C9 vs C0": va.mcnemar(conds["C9"]["correct"], conds["C0"]["correct"])}
                best = "C9"
            primary = PRIMARY[task]
            matched = {}
            for cov in va.COVERAGES:
                a, b = stop[primary], stop["logprob"]
                matched[str(cov)] = {primary: a["coverage_targets"][str(cov)], "logprob": b["coverage_targets"][str(cov)],
                                     "difference_ci95": va.bootstrap_diff(a["conf"], a["correct"], b["conf"], b["correct"],
                                                                          a["thresholds"][str(cov)], b["thresholds"][str(cov)])}
            groups = defaultdict(lambda: defaultdict(list))
            for c in CONDITIONS[task]:
                for p, ok in zip(problems, conds[c]["correct"]):
                    groups[p["group"]][c].append(ok)
            r = {"n": len(problems), "seen_before_design": split != "test2", "accuracy": acc, "tests": test,
                 "share_of_available_gain": (acc[best] - c3) / (c8 - c3) if c8 > c3 else math.nan,
                 "share_of_available_gain_C4": (acc["C4"] - c3) / (c8 - c3) if c8 > c3 else math.nan,
                 "by_group": {g: {c: sum(v) / len(v) for c, v in d.items()} for g, d in sorted(groups.items())},
                 "early_stopping": {n: {k: v for k, v in e.items() if k not in ("conf", "correct")} for n, e in stop.items()},
                 "matched_coverage": matched, "decisive_picks": decisive_picks(problems)}
            if split == "test2":
                r["pipeline_baselines"] = baselines(args.fresh)
            report[f"{task}-{split}"] = r
            show(task, split, r)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def show(task, split, r):
    tag = "seen before the design" if r["seen_before_design"] else "FRESH, primary"
    print(f"\n==== {task} {split} (n={r['n']}; {tag})")
    print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
    for name, t in r["tests"].items():
        print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    print(f"  share of available gain: best {r['share_of_available_gain'] * 100:.0f}%  (C4 {r['share_of_available_gain_C4'] * 100:.0f}%)")
    if "pipeline_baselines" in r:
        print("  pipeline baselines: " + "  ".join(f"{k} {v * 100:.1f}" for k, v in r["pipeline_baselines"].items()))
    for name, e in r["early_stopping"].items():
        grid = "  ".join(f"{g['threshold']:.2f}:{g['answered'] * 100:.0f}%/{va._pct(g['accuracy_answered'])}" for g in e["grid"])
        print(f"  stop[{name:20s}] AURC {e['aurc']:.3f}  {grid}")
        if "coverage_targets" in e:
            print(" " * 30 + "dev-chosen: " + "  ".join(
                f"{c}: {d['answered'] * 100:.0f}%/{va._pct(d['accuracy_answered'])}" for c, d in e["coverage_targets"].items()))
    for cov, m in r["matched_coverage"].items():
        print(f"  matched {cov}: CI95 of difference vs logprob {[round(x * 100, 1) for x in m['difference_ci95']]}")
    d = r["decisive_picks"]
    print(f"  decisive steps {d['steps']}:")
    for name, rates in d["rates"].items():
        print(f"    {name:14s} " + "  ".join(f"{e} {v[0] * 100:.0f}% ({v[1]})" for e, v in rates.items()))


if __name__ == "__main__":
    main()
