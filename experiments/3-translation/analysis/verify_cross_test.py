"""Plan Section 28 analysis (VT, pre-registered): cross-scoring on fresh CLUTRR stories (test4).

Candidates, flags, S, K, L and the solver are exactly those of verify_candidates.py (V3, Sections 16, 18, 21, 27), read
from the generation and scoring runs (--dir). Lb = sqrt(L_0.8B x L_4B) per candidate, both terms read from the
cross-scoring run (--cross). Pool: greedy + samples 1..N of each translator on every step (N8u for N = 8).
Rankers: V3 = S*K*L (unchanged), V3b = S*K*Lb, L alone and Lb alone (after code flags; ties to greedy, then 0.8B).

Tests (stories; McNemar, two-sided; Holm over HX1 and HX2): HX1 N8u-V3b > N8u-V3 (primary); HX2 N8u-Lb > N8u-L.
Secondary: C10b vs C10, N8u-Lb vs N8u-V3, AUROC of S, L and Lb, and (with --hybrid) the Section 27 hybrid with
N8u-V3b as its fallback against the hybrid with N8u-V3.

    python experiments/3-translation/analysis/verify_cross_test.py --dir test4=GEN1/out/test4 ... --dir test4=SCORE/out/test4 \
        --cross CROSS/out/test4 --split test4 --samples 8 --hybrid --output OUT.json
Check on dev (Section 26's data, 4 samples): --dir dev=v6-dev-score-1/out/dev --cross vx-dev-1/out/clutrr-dev
    --split dev --samples 4
"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
import verify_cross as vx  # noqa: E402
from slm_decomposition import verify, xtasks  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

SIZES = ("0.8b", "4b")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def add_lb(problems, cross_roots):
    lp = {s: {} for s in SIZES}
    for r in cross_roots:
        for s in SIZES:
            for f in (Path(r) / "scores" / "logprob").glob(f"likelihood-*-{s}.json"):
                lp[s].update(read_json(f))
    missing = 0
    for p in problems:
        sentences = [s for s, _ in verify.clutrr_steps(p["row"])]
        for i, st in enumerate(p["steps"]):
            prompt = xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], sentences[i])
            for c in st["cands"]:
                x = [lp[s].get(verify.key(s, prompt, c["text"])) for s in SIZES]
                missing += sum(v is None for v in x)
                c["Lb"] = math.sqrt(math.exp(x[0]) * math.exp(x[1])) if None not in x else 0.0
    return missing


def with_lb(problems, fn):
    """Run fn with every candidate's L replaced by Lb (V3b), then restore L."""
    for p in problems:
        for st in p["steps"]:
            for c in st["cands"]:
                c["L_own"], c["L"] = c["L"], c["Lb"]
    try:
        return fn()
    finally:
        for p in problems:
            for st in p["steps"]:
                for c in st["cands"]:
                    c["L"] = c.pop("L_own")


def rank_only(problems, split, pool, key):
    solve = vc.solver(split)
    out = []
    for p in problems:
        texts = []
        for st in p["steps"]:
            cands = [c for c in st["cands"] if c["src"] in pool]
            passing = [c for c in cands if not c["flags"]] or cands
            texts.append(max(passing, key=lambda c: (c[key], c["src"] == "g", c["size"] == "0.8b"))["text"])
        got, _ = solve(texts, p["row"]["question"])
        out.append(got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder of the generation/scoring runs")
    parser.add_argument("--cross", action="append", required=True, help="folder of the cross-scoring run (repeatable)")
    parser.add_argument("--split", default="test4")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--hybrid", action="store_true", help="also the Section 27 hybrid with each fallback")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = [Path(p) for s, p in (x.split("=", 1) for x in args.dir) if s == args.split]
    pool = ["g"] + [f"s{i}" for i in range(1, args.samples + 1)]
    name = f"N{args.samples}u"
    problems = vc.load(roots, args.split)
    absent = [s for s in pool if not any(c["src"] == s for st in problems[0]["steps"] for c in st["cands"])]
    if absent:
        raise SystemExit(f"No candidates from {absent}")
    missing = add_lb(problems, args.cross)
    v0 = vc.read_v0(roots)
    pools = {"C10": ["g"], name: pool}
    v3 = vc.evaluate(problems, args.split, v0, pools, {})
    v3b = with_lb(problems, lambda: vc.evaluate(problems, args.split, v0, pools, {}))
    series = {f"{name}-V3": v3[name]["correct"], f"{name}-V3b": v3b[name]["correct"],
              f"{name}-L": rank_only(problems, args.split, pool, "L"), f"{name}-Lb": rank_only(problems, args.split, pool, "Lb"),
              "C10": v3["C10"]["correct"], "C10b": v3b["C10"]["correct"]}
    t1 = va.mcnemar(series[f"{name}-V3b"], series[f"{name}-V3"])
    t2 = va.mcnemar(series[f"{name}-Lb"], series[f"{name}-L"])
    p1, p2 = holm([t1["p"], t2["p"]])
    cands = [c for p in problems for st in p["steps"] for c in st["cands"] if c["src"] in pool]
    report = {"split": args.split, "stories": len(problems), "missing_cross_likelihoods": missing,
              "accuracy": {k: sum(v) / len(v) for k, v in series.items()},
              "tests": {f"HX1: {name}-V3b vs {name}-V3": dict(t1, p_holm=p1, holds=p1 < 0.05 and t1["first_only"] > t1["second_only"]),
                        f"HX2: {name}-Lb vs {name}-L": dict(t2, p_holm=p2, holds=p2 < 0.05 and t2["first_only"] > t2["second_only"])},
              "secondary": {"C10b vs C10": va.mcnemar(series["C10b"], series["C10"]),
                            f"{name}-Lb vs {name}-V3": va.mcnemar(series[f"{name}-Lb"], series[f"{name}-V3"])},
              "auroc": {s: vx.auc([c[s] for c in cands if c["right"]], [c[s] for c in cands if not c["right"]])
                        for s in ("S", "L", "Lb")}}
    if args.hybrid:
        import verify_hybrid as vh
        from slm_decomposition import rulebased as rb
        vh.check_frozen()
        genders = rb.gazetteer()
        hyb, hybb = [], []
        for i, p in enumerate(problems):
            got, _ = xtasks.clutrr_solve(rb.clutrr_story(p["row"], genders), p["row"]["question"])
            ok = got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))
            hyb.append(ok if got is not None else series[f"{name}-V3"][i])
            hybb.append(ok if got is not None else series[f"{name}-V3b"][i])
        report["accuracy"].update({"hybrid (fallback V3)": sum(hyb) / len(hyb), "hybrid (fallback V3b)": sum(hybb) / len(hybb)})
        report["secondary"]["hybrid V3b vs hybrid V3"] = va.mcnemar(hybb, hyb)
    print(f"==== {args.split}: {len(problems)} stories, pool {name}, missing cross likelihoods {missing}")
    print("  accuracy: " + "  ".join(f"{k} {v * 100:.1f}" for k, v in report["accuracy"].items()))
    for k, t in report["tests"].items():
        print(f"  {k}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}, Holm {t['p_holm']:.3g}, holds: {t['holds']}")
    for k, t in report["secondary"].items():
        print(f"  {k}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    print("  AUROC: " + "  ".join(f"{k} {v:.3f}" for k, v in report["auroc"].items()))
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
