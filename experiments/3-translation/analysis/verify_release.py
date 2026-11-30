"""Plan Section 17: V3 (Section 16, unchanged) on CLUTRR's own released test sets.

The only change from verify_v3.py is the final-answer solver: xtasks.clutrr_solve_any_order, with CLUTRR's full
rule store (xtasks.RELEASE_RULES) where the labels are taken as released and the sound rules otherwise.
Early-stopping thresholds are the ones chosen on our CLUTRR dev split. Also recomputes the Section 16 numbers
on dev, test and test2 with the any-order solver (check on seen data).

    python experiments/3-translation/analysis/verify_release.py \
        --scores runs/a6000/v-verifier-1/out/scores --fresh runs/a6000/v3-test2-1/out \
        --release runs/a6000/v3-release-1/out
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_v3 as v3  # noqa: E402
from slm_decomposition import verify, xtasks  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

GEN = ("gen23", "gen234")
ROB = ("rob-clean", "rob-sup", "rob-irr", "rob-disc")
SOUND, FULL = ("sound", xtasks.RULES), ("release", xtasks.RELEASE_RULES)
# name: (stories, final-answer rules, step-level gold usable?, frozen in the design before the text check)
ANALYSES = {
    "P": (lambda r: r["set"] in GEN, FULL, True, True),
    "S1": (lambda r: r["set"] in GEN and r["proof_sound"], SOUND, True, True),
    "S2": (lambda r: r["set"] in ROB, FULL, False, True),
    "S3": (lambda r: r["set"] in GEN and r["text_check"] != "contradiction", FULL, True, False),
    "S4": (lambda r: r["set"] in GEN and r["text_check"] != "contradiction" and r["proof_sound"], SOUND, True, False),
}
DESCRIPTION = {
    "P": "primary: both generalisation sets as released, CLUTRR's full rules",
    "S1": "generalisation stories whose released proof is sound, sound rules",
    "S2": "robustness sets as released, CLUTRR's full rules (answer level only)",
    "S3": "added: generalisation stories with no template contradicting its relation, CLUTRR's full rules",
    "S4": "added: S3 and a sound proof, sound rules",
}
SEEN = ("dev", "test", "test2")
REPORTED = ("C0", "C4", "C9", "C10", "C11", "C8")


def solver(rules):
    return lambda texts, question: xtasks.clutrr_solve_any_order(texts, question, rules)


def tests(conds):
    return {"H1: C10 vs C4": va.mcnemar(conds["C10"]["correct"], conds["C4"]["correct"]),
            "H2: C11 vs C4": va.mcnemar(conds["C11"]["correct"], conds["C4"]["correct"]),
            "completeness: C10 vs C9": va.mcnemar(conds["C10"]["correct"], conds["C9"]["correct"]),
            "translator signal: C10 vs C11": va.mcnemar(conds["C10"]["correct"], conds["C11"]["correct"]),
            "C10 vs C0": va.mcnemar(conds["C10"]["correct"], conds["C0"]["correct"])}


def matched(stop):
    out = {}
    for cov in va.COVERAGES:
        a, b = stop["v3"], stop["logprob"]
        out[str(cov)] = {"v3": a["coverage_targets"][str(cov)], "logprob": b["coverage_targets"][str(cov)],
                         "difference_ci95": va.bootstrap_diff(a["conf"], a["correct"], b["conf"], b["correct"],
                                                              a["thresholds"][str(cov)], b["thresholds"][str(cov)])}
    return out


def baseline_items(release):
    out = {}
    for mode in ("direct", "cot"):
        f = Path(release) / "baseline-4b" / f"clutrr-{mode}" / "scores.json"
        if f.exists():
            out[f"frozen 4B {mode}"] = {i["id"]: i["correct"] for i in read_json(f)["items"]}
    return out


def analyse(name, problems, dev_thresholds, baselines):
    keep, (rules_name, rules), step_gold, frozen = ANALYSES[name]
    va.SOLVE = solver(rules)
    sub = [p for p in problems if keep(p["ref"])]
    conds = v3.run_conditions("clutrr", sub)
    stop = v3.early_stopping("clutrr", sub, conds, dev_thresholds)
    acc = {c: conds[c]["mean_accuracy"] for c in v3.CONDITIONS["clutrr"]}
    acc["4B alone"] = sum(va.answer("clutrr", p, ["4b"] * len(p["steps"])) for p in sub) / len(sub)
    groups = defaultdict(lambda: defaultdict(list))
    for c in ("C0", "C4", "C10", "C11", "C8"):
        for p, ok in zip(sub, conds[c]["correct"]):
            for g in (f"k={p['ref']['k']}", f"set={p['ref']['set']}", f"noise={p['ref']['noise']}",
                      f"text={p['ref']['text_check']}"):
                groups[g][c].append(ok)
    c3, c8 = acc["C3"], acc["C8"]
    r = {"description": DESCRIPTION[name], "frozen_before_text_check": frozen, "rules": rules_name, "n": len(sub),
         "ceiling_perfect_translation": sum(p["ref"]["gold_solves"][rules_name] for p in sub) / len(sub),
         "accuracy": acc, "tests": tests(conds),
         "early_stopping": {n: {k: v for k, v in e.items() if k not in ("conf", "correct")} for n, e in stop.items()},
         "matched_coverage": matched(stop),
         "by_group": {g: {c: [sum(v) / len(v), len(v)] for c, v in d.items()}
                      for g, d in sorted(groups.items(), key=lambda x: (x[0].split("=")[0], _order(x[0])))},
         "baselines": {b: sum(items[p["id"]] for p in sub) / len(sub) for b, items in baselines.items()}}
    if step_gold:
        r["share_of_available_gain"] = (acc["C10"] - c3) / (c8 - c3) if c8 > c3 else math.nan
        r["share_of_available_gain_C4"] = (acc["C4"] - c3) / (c8 - c3) if c8 > c3 else math.nan
        r["decisive_picks"] = v3.decisive_picks(sub)
    else:
        r["note"] = "noise facts have no gold relation type, so step-level gold (C8, decisive picks) is not reported"
    return r


def _order(g):
    v = g.split("=", 1)[1]
    return (0, int(v), "") if v.isdigit() else (1, 0, v)


def seen_check(scores):
    """Section 16 accuracies on dev, test and test2 with the left-to-right and the any-order solver."""
    out = {}
    for split in SEEN:
        if split in ("test2",) and not (va.ROOT / verify.FRESH[("clutrr", split)]["0.8b"]).exists():
            continue
        problems = v3.load("clutrr", split, scores)
        row = {}
        for name, solve in (("left to right", xtasks.clutrr_solve), ("any order", solver(xtasks.RULES))):
            va.SOLVE = solve
            conds = v3.run_conditions("clutrr", problems, draws=1)
            row[name] = {c: conds[c]["mean_accuracy"] for c in REPORTED}
            row[name]["H1 p"] = va.mcnemar(conds["C10"]["correct"], conds["C4"]["correct"])["p"]
        out[split] = row
    va.SOLVE = xtasks.clutrr_solve
    return out


def dev_thresholds(scores):
    va.SOLVE = xtasks.clutrr_solve  # thresholds depend on the step scores only, not on the solver
    dev = v3.load("clutrr", "dev", scores)
    conds = v3.run_conditions("clutrr", dev, draws=1)
    stop = v3.early_stopping("clutrr", dev, conds, None)
    return {n: e["thresholds"] for n, e in stop.items() if "thresholds" in e}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=va.ROOT / "runs/a6000/v-verifier-1/out/scores")
    parser.add_argument("--fresh", type=Path, default=va.ROOT / "runs/a6000/v3-test2-1/out")
    parser.add_argument("--release", type=Path, default=va.ROOT / "runs/a6000/v3-release-1/out")
    parser.add_argument("--skip-seen", action="store_true", help="Skip the check on seen data")
    parser.add_argument("--output", type=Path, default=va.ROOT / "experiments/3-translation/results/verify_release_results.json")
    args = parser.parse_args()
    scores = v3.merge_scores([args.scores, args.fresh / "scores", args.release / "scores"])
    report = {"dev_thresholds": dev_thresholds(scores)}
    if not args.skip_seen:
        report["seen_check"] = seen_check(scores)
        show_seen(report["seen_check"])
    if (va.ROOT / verify.FRESH[("clutrr", "release")]["0.8b"]).exists():
        problems = v3.load("clutrr", "release", scores)
        baselines = baseline_items(args.release)
        for name in ANALYSES:
            report[name] = analyse(name, problems, report["dev_thresholds"], baselines)
            show(name, report[name])
    else:
        print("\nrelease: translator outputs not fetched yet; skipped")
    va.SOLVE = xtasks.clutrr_solve
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def show_seen(seen):
    print("\n==== check on seen data: Section 16 accuracies, left-to-right vs any-order solver")
    for split, row in seen.items():
        for name, acc in row.items():
            print(f"  {split:6s} {name:13s} " + "  ".join(f"{c} {acc[c] * 100:.1f}" for c in REPORTED)
                  + f"  H1 p={acc['H1 p']:.2g}")


def show(name, r):
    print(f"\n==== {name} (n={r['n']}): {r['description']}; ceiling {r['ceiling_perfect_translation'] * 100:.1f}%")
    print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
    if r["baselines"]:
        print("  baselines: " + "  ".join(f"{k} {v * 100:.1f}" for k, v in r["baselines"].items()))
    for t, x in r["tests"].items():
        print(f"  {t}: {x['first_only']} vs {x['second_only']} discordant, p={x['p']:.3g}")
    if "share_of_available_gain" in r:
        print(f"  share of available gain: C10 {r['share_of_available_gain'] * 100:.0f}%"
              f"  (C4 {r['share_of_available_gain_C4'] * 100:.0f}%)")
    for n in ("v3", "logprob"):
        e = r["early_stopping"][n]
        grid = "  ".join(f"{g['threshold']:.2f}:{g['answered'] * 100:.0f}%/{va._pct(g['accuracy_answered'])}" for g in e["grid"])
        print(f"  stop[{n:7s}] AURC {e['aurc']:.3f}  {grid}")
    for cov, m in r["matched_coverage"].items():
        print(f"  dev-chosen {cov}: v3 {m['v3']['answered'] * 100:.0f}%/{va._pct(m['v3']['accuracy_answered'])}"
              f"  logprob {m['logprob']['answered'] * 100:.0f}%/{va._pct(m['logprob']['accuracy_answered'])}"
              f"  CI95 {[round(x * 100, 1) for x in m['difference_ci95']]}")
    for g, d in r["by_group"].items():
        print(f"    {g:22s} " + "  ".join(f"{c} {v[0] * 100:.1f}" for c, v in d.items()) + f"  (n={d['C0'][1]})")


if __name__ == "__main__":
    main()
