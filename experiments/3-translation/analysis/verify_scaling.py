"""Plan Section 21 analysis (CLUTRR): V3 choosing among 4, 8 or 16 seeded samples per translator (V6).

One study = one server. A split's candidates may sit in several runs of that study (generation spread over many
jobs), so --dir may repeat a split. Candidates, flags, S x K x L and the solvers are exactly those of
verify_candidates.py (Section 18), with more samples in the pool.

Conditions: C10 (V3 on the greedy pair), N4 (V4: greedy + 4 samples on open steps), N8, N16 (8, 16 samples, open
steps) and N4u, N8u, N16u (the same pools on every step). Oracles O2, O4, O8, O16.
Dev chooses one condition D among N4, N4u, N8, N8u, N16, N16u: the highest dev accuracy; among those within 0.5
points of it, the cheapest (fewest samples, then gated before ungated). Frozen before any V6 sample is drawn.
Tests on each test split: H6 D vs N4 (primary on test3; untested if D is N4); H4 replicated: N4 vs C10; secondary:
D vs C10, each Nk vs Nku, and early stopping (AURC; dev-chosen thresholds; CI95 of D and N4 vs C10 at 70%).

    python experiments/3-translation/analysis/verify_scaling.py --dir dev=RUN_A/out/dev --dir dev=RUN_B/out/dev ... \
        --dir test3=RUN_C/out/test3 ... --dev dev --splits test3 --output OUT.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402


def samples(k):
    return ["g"] + [f"s{i}" for i in range(1, k + 1)]


POOLS = {"C4": ["g"], "C10": ["g"]}
for _k in (4, 8, 16):
    POOLS[f"N{_k}"] = POOLS[f"N{_k}u"] = samples(_k)
ORACLES = {"O2": ["g"], "O4": samples(4), "O8": samples(8), "O16": samples(16)}
CHOICES = ["N4", "N4u", "N8", "N8u", "N16", "N16u"]  # cheapest first
MARGIN = 0.005


def choose(accuracy):
    best = max(accuracy[c] for c in CHOICES)
    return next(c for c in CHOICES if accuracy[c] >= best - MARGIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder (repeatable, also per split)")
    parser.add_argument("--dev", default="dev")
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {}
    for split, path in (x.split("=", 1) for x in args.dir):
        roots.setdefault(split, []).append(Path(path))
    report, chosen, thresholds = {}, None, {}
    for split in [args.dev] + args.splits:
        problems = vc.load(roots[split], split)
        missing = [s for s in samples(16) if not any(c["src"] == s for st in problems[0]["steps"] for c in st["cands"])]
        if missing:
            raise SystemExit(f"{split}: no candidates from {missing}; check the --dir folders")
        v0 = vc.read_v0(roots[split])
        res = vc.evaluate(problems, split, v0, POOLS, ORACLES)
        acc = {c: d["accuracy"] for c, d in res.items()}
        r = {"stats": vc.stats(problems), "accuracy": acc}
        stop = ["C10", "N4"]
        if split == args.dev:
            chosen = choose(acc)
            r["chosen"] = chosen
            stop += [chosen] if chosen not in stop else []
            thresholds = {c: {str(cov): va.threshold_for(res[c]["conf"], cov) for cov in va.COVERAGES} for c in stop}
        else:
            stop += [chosen] if chosen not in stop else []
            t = {}
            t["H6: dev-chosen " + chosen + " vs N4"] = (va.mcnemar(res[chosen]["correct"], res["N4"]["correct"])
                                                       if chosen != "N4" else "untested: dev chose N4")
            t["H4 replicated: N4 vs C10"] = va.mcnemar(res["N4"]["correct"], res["C10"]["correct"])
            t[f"{chosen} vs C10"] = va.mcnemar(res[chosen]["correct"], res["C10"]["correct"])
            for k in (4, 8, 16):
                t[f"N{k}u vs N{k} (gate)"] = va.mcnemar(res[f"N{k}u"]["correct"], res[f"N{k}"]["correct"])
            r["tests"] = t
            r["selection_gap"] = {f"O{k} - N{k}u": acc[f"O{k}"] - acc[f"N{k}u"] for k in (4, 8, 16)}
        r["early_stopping"] = {}
        for c in stop:
            e = {"aurc": va.aurc(res[c]["conf"], res[c]["correct"]),
                 "targets": {cov: va.selective(res[c]["conf"], res[c]["correct"], thresholds[c][cov]) for cov in thresholds[c]}}
            if split != args.dev and c != "C10":
                e["ci95_vs_C10_at_0.7"] = va.bootstrap_diff(res[c]["conf"], res[c]["correct"], res["C10"]["conf"],
                                                             res["C10"]["correct"], thresholds[c]["0.7"], thresholds["C10"]["0.7"])
            r["early_stopping"][c] = e
        report[split] = r
        show(split, r)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def show(split, r):
    print(f"\n==== {split}: {r['stats']}" + (f"  dev-chosen: {r['chosen']}" if "chosen" in r else ""))
    print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
    for name, t in r.get("tests", {}).items():
        print(f"  {name}: " + (t if isinstance(t, str) else f"{t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}"))
    if "selection_gap" in r:
        print("  selection gap: " + "  ".join(f"{k} {v * 100:.1f}" for k, v in r["selection_gap"].items()))
    for c, e in r["early_stopping"].items():
        tg = "  ".join(f"{cov}: {d['answered'] * 100:.0f}%/{va._pct(d['accuracy_answered'])}" for cov, d in e["targets"].items())
        ci = e.get("ci95_vs_C10_at_0.7")
        print(f"  stop[{c:4s}] AURC {e['aurc']:.3f}  {tg}" + (f"  CI95 vs C10 @0.7 {[round(x * 100, 1) for x in ci]}" if ci else ""))


if __name__ == "__main__":
    main()
