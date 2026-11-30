"""Where the step verifiers fail (Section 15, run v-verifier-1).

Reads the same scores as verify_analysis.py and asks:
  A. On steps where the two translators disagree, both pass the code checks and exactly one is right,
     how often does each scorer pick the right one, split by the type of the wrong candidate's error?
  B. Which error types does each scorer catch at 5% false alarms?
  C. How are V1's scores calibrated on correct steps?
  D. MedCalc: does detection fall with note length (V0 reads 400-word windows)?
  E. Exploratory, not part of the pre-registered design: does an untuned product of V0 and the
     translator's confidence pick better than either alone?

    python experiments/3-translation/analysis/verify_failures.py --scores runs/a6000/v-verifier-1/out/scores
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
from slm_decomposition import xtasks  # noqa: E402

SCORERS = ("v0", "v1", "v2", "logprob")


def value(c, scorer):
    x = c["logprob"] if scorer == "logprob" else c["scores"][scorer]
    return -1.0 if x is None or (isinstance(x, float) and math.isnan(x)) else x


def clutrr_error(text, world):
    facts = xtasks.read_relations(text)
    if facts is None:
        return "unparseable"
    if any(not xtasks.holds(f, world) for f in facts):
        return "states a false relation"
    if not facts:
        return "says None (misses a relation)"
    return "true but incomplete"


def medcalc_error(text, gold):
    ok, v = xtasks.read_value(text)
    if not ok:
        return "unparseable"
    if v is None:
        return "says not stated (gold has a value)"
    if gold is None:
        return "gives a value (gold: not stated)"
    k = xtasks.kind(gold)
    if k == "measurement" and isinstance(v, list) and len(v) == 2 and xtasks.same_value(v[0], gold[0]):
        return "measurement: unit only"
    return f"wrong {k}"


def annotate(task, problems):
    """Attach the error type of every wrong candidate."""
    for p in problems:
        if task == "clutrr":
            _, gold = xtasks.clutrr_gold(p["row"]["document"], p["ref"])
            world = [line for lines in gold for line in lines]
        names = va.training_parameters()[p["row"]["calculator_id"]] if task == "medcalc" else None
        for i, st in enumerate(p["steps"]):
            for s in va.SIZES:
                c = st[s]
                if c["right"]:
                    c["error"] = None
                elif task == "clutrr":
                    c["error"] = clutrr_error(c["text"], world)
                else:
                    c["error"] = medcalc_error(c["text"], p["ref"]["entities"].get(names[i]))
                if task == "medcalc":
                    c["words"] = len(p["row"]["note"].split())


def decisive(problems):
    for p in problems:
        for st in p["steps"]:
            a, b = st["0.8b"], st["4b"]
            if st["agree"] or a["flags"] or b["flags"] or a["right"] == b["right"]:
                continue
            yield (a, b) if a["right"] else (b, a)


def pick_rates(problems):
    rows = list(decisive(problems))
    out = {"steps": len(rows), "overall": {}, "by_error": defaultdict(dict), "error_counts": Counter()}
    for _, wrong in rows:
        out["error_counts"][wrong["error"]] += 1
    for sc in SCORERS + ("v0*logprob",):
        def better(r, w):
            if sc == "v0*logprob":
                return max(value(r, "v0"), 0) * max(value(r, "logprob"), 0) > max(value(w, "v0"), 0) * max(value(w, "logprob"), 0)
            return value(r, sc) > value(w, sc)
        hits = [(w["error"], better(r, w)) for r, w in rows]
        out["overall"][sc] = sum(h for _, h in hits) / len(hits) if hits else math.nan
        groups = defaultdict(list)
        for e, h in hits:
            groups[e].append(h)
        for e, hs in groups.items():
            out["by_error"][e][sc] = sum(hs) / len(hs)
    # complementarity of V0 and log-prob
    both = Counter()
    for r, w in rows:
        both[(value(r, "v0") > value(w, "v0"), value(r, "logprob") > value(w, "logprob"))] += 1
    out["v0_logprob"] = {"both right": both[(True, True)], "only v0": both[(True, False)],
                         "only logprob": both[(False, True)], "neither": both[(False, False)]}
    return out


def catch_by_error(problems):
    """Share of each error type scored below the 5%-false-alarm threshold of each scorer."""
    cands = [st[s] for p in problems for st in p["steps"] for s in va.SIZES]
    out = defaultdict(dict)
    for sc in SCORERS:
        right = sorted(value(c, sc) for c in cands if c["right"])
        t = right[int(0.05 * len(right))]
        groups = defaultdict(list)
        for c in cands:
            if not c["right"]:
                groups[c["error"]].append(value(c, sc) < t)
        for e, hs in groups.items():
            out[e][sc] = sum(hs) / len(hs)
            out[e]["n"] = len(hs)
    return out


def calibration(problems, sc):
    cands = [st[s] for p in problems for st in p["steps"] for s in va.SIZES]
    right = [value(c, sc) for c in cands if c["right"]]
    wrong = [value(c, sc) for c in cands if not c["right"]]
    return {"median_right": statistics.median(right), "median_wrong": statistics.median(wrong),
            "right_below_0.5": sum(x < 0.5 for x in right) / len(right)}


def auroc(right, wrong):
    if not right or not wrong:
        return math.nan
    wins = 0.0
    srt = sorted(wrong)
    import bisect
    for x in right:
        lo, hi = bisect.bisect_left(srt, x), bisect.bisect_right(srt, x)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(right) * len(wrong))


def by_length(problems):
    buckets = {"<=400 words": (0, 400), "401-800": (401, 800), ">800": (801, 10 ** 9)}
    cands = [st[s] for p in problems for st in p["steps"] for s in va.SIZES]
    out = {}
    for name, (lo, hi) in buckets.items():
        cs = [c for c in cands if lo <= c["words"] <= hi]
        out[name] = {"candidates": len(cs), **{sc: auroc([value(c, sc) for c in cs if c["right"]],
                                                         [value(c, sc) for c in cs if not c["right"]]) for sc in SCORERS}}
    return out


def combined_accuracy(task, problems):
    """Exploratory C9: on disagreement, pick the code-passing candidate with the larger V0 x log-prob."""
    picks = []
    for p in problems:
        pk = []
        for st in p["steps"]:
            if st["agree"]:
                pk.append("0.8b")
                continue
            passing = [s for s in va.SIZES if not st[s]["flags"]] or list(va.SIZES)
            pk.append(max(passing, key=lambda s: max(value(st[s], "v0"), 0) * max(value(st[s], "logprob"), 0)))
        picks.append(pk)
    correct = [va.answer(task, p, pk) for p, pk in zip(problems, picks)]
    return sum(correct) / len(correct), correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=va.ROOT / "experiments/3-translation/results/verify_failures.json")
    args = parser.parse_args()
    scores = va.load_scores(args.scores)
    report = {}
    for task in ("clutrr", "medcalc"):
        for split in ("dev", "test"):
            problems = va.load_steps(task, split, scores)
            annotate(task, problems)
            conds = va.run_conditions(task, problems, draws=1)
            c9, c9_correct = combined_accuracy(task, problems)
            r = {"pick": pick_rates(problems), "catch_at_5pct": catch_by_error(problems),
                 "calibration": {sc: calibration(problems, sc) for sc in ("v0", "v1", "v2")},
                 "C9_v0_x_logprob": {"accuracy": c9, "vs_C4": va.mcnemar(c9_correct, conds["C4"]["correct"]),
                                     "C4": conds["C4"]["mean_accuracy"]}}
            if task == "medcalc":
                r["auroc_by_note_length"] = by_length(problems)
            report[f"{task}-{split}"] = r
            show(task, split, r)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def show(task, split, r):
    pk = r["pick"]
    print(f"\n==== {task} {split}: decisive disagreements {pk['steps']}")
    print("  picks right: " + "  ".join(f"{k} {v * 100:.1f}" for k, v in pk["overall"].items()))
    print("  v0 vs logprob on these steps:", pk["v0_logprob"])
    for e, n in pk["error_counts"].most_common():
        print(f"   [{n:4d}] {e:38s} " + "  ".join(f"{k} {v * 100:.0f}" for k, v in pk["by_error"][e].items()))
    print("  catch at 5% false alarms, by error type (all wrong candidates):")
    for e, d in sorted(r["catch_at_5pct"].items(), key=lambda x: -x[1]["n"]):
        print(f"   [{d['n']:5d}] {e:38s} " + "  ".join(f"{k} {d[k] * 100:.0f}" for k in SCORERS))
    print("  calibration:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in r["calibration"].items()})
    c = r["C9_v0_x_logprob"]
    print(f"  exploratory C9 (v0 x logprob): {c['accuracy'] * 100:.1f} vs C4 {c['C4'] * 100:.1f}  {c['vs_C4']}")
    if "auroc_by_note_length" in r:
        for b, d in r["auroc_by_note_length"].items():
            print(f"   {b:12s} n={d['candidates']:5d} " + "  ".join(f"{k} {d[k]:.3f}" for k in SCORERS))


if __name__ == "__main__":
    main()
