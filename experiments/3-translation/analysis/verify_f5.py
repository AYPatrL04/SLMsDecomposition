"""Plan Section 36 analysis (F5, pre-registered): the full-schedule CLUTRR 4B on fresh stories (test5).

Two pairs of seed-17 translators: the X2-2 0.8B with the new 4B (Section 29, update 660) and with the earlier 4B (X2-2,
update 100); the 0.8B's candidates are the same files in both. Per pair, candidates, flags, S, K and L are read as in
verify_candidates.py (--new / --old: generation and scoring folders), and Lb = sqrt(L_0.8B x L_4B) from the pair's
cross-scoring folders (--new-cross / --old-cross), as in verify_cross_test.py. Rankings reuse r0_ledger.py's arms:
N8u = V3 (S x K x L, all flags) over greedy + samples 1-8 of both translators on every step; C10 = V3 on the greedy
pair; V3b = S x K x Lb; "Lb, flags" and "L, flags" rank by one probability after all flags (Section 28's HX2);
"general only" and "general only, Lb" keep only the parse check (Section 35's ledger arms). The hybrid answers with the
frozen rules when they give an answer, else with the pair's N8u (Section 27); the frozen hashes are checked first.

Tests (stories; McNemar, two-sided; Holm over HF1-HF3): HF1 N8u new > N8u earlier (primary); HF2 hybrid new > hybrid
earlier; HF3 hybrid new > N8u new. Secondary: 4B alone and C10, new vs earlier; HX1 and HX2 with the new pair; HY3
(the rules' precision when answering, Wilson 95%, floor 98%); fallback share; accuracy by k; AUROC of S, L and Lb.
Risk-coverage per pair (AURC; coverage and accuracy at the dev 70%-coverage and 95%-accuracy thresholds of that pair).

    python experiments/3-translation/analysis/verify_f5.py --split test5 \
        --new F5/f5-test5-08-1/out/test5 --new F5/f5-test5-new-g1-1/out/test5 ... --new F5/f5-test5-score-new-1/out/test5 \
        --new-cross F5/f5-test5-score-new-1/out/test5 \
        --old F5/f5-test5-08-1/out/test5 --old F5/f5-test5-old-g1-1/out/test5 ... --old-cross F5/f5-test5-score-old-1/out/test5 \
        --new-dev ... --new-dev-cross ... --old-dev ... --old-dev-cross ... --output OUT.json
Check on test4 before test5 is read: both pairs = the earlier pair's test4 runs (v8-test4-*, vx-test4-1); it must give
N8u 87.6%, hybrid 94.4%, V3b 88.0% and HF1 0 vs 0.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_ledger as r0  # noqa: E402
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
import verify_cross as vx  # noqa: E402
import verify_cross_test as vt  # noqa: E402
import verify_hybrid as vh  # noqa: E402
from slm_decomposition import rulebased as rb, xtasks  # noqa: E402

r0.LB_ARMS.update({"Lb, flags": (("Lb",), True), "L, flags": (("L",), True)})
ARMS = [("N8u", "samples", "V3"), ("N8u-V3b", "samples", "V3 with Lb"), ("C10", "pair", "V3"),
        ("Lb, flags", "samples", "Lb, flags"), ("L, flags", "samples", "L, flags"),
        ("general only", "samples", "general only"), ("general only, Lb", "samples", "general only, Lb")]
STOP = ["N8u", "N8u-V3b", "general only", "general only, Lb"]


def pair(split, roots, cross):
    problems, pools = r0.prepare("clutrr", split, [Path(r) for r in roots], 8)
    absent = [s for s in pools["samples"] if not any(c["src"] == s for st in problems[0]["steps"] for c in st["cands"])]
    if absent:
        raise SystemExit(f"{split}: no candidates from {absent}")
    vt.add_lb(problems, [Path(r) for r in cross])
    missing = sum(c["Lb"] == 0.0 for p in problems for st in p["steps"] for c in st["cands"] if c["src"] in pools["samples"])
    out = {"problems": problems, "missing_cross": missing, "arms": {}}
    for name, pool, arm in ARMS:
        c, k, _ = r0.units("clutrr", split, problems, pool, pools[pool], arm)
        out["arms"][name] = (c, k)
    solve = vc.solver(split)
    alone = []
    for p in problems:
        texts = [next(c for c in st["cands"] if c["src"] == "g" and c["size"] == "4b")["text"] for st in p["steps"]]
        got, _ = solve(texts, p["row"]["question"])
        alone.append(got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"])))
    out["4B alone"] = np.array(alone, float)
    cands = [c for p in problems for st in p["steps"] for c in st["cands"] if c["src"] in pools["samples"]]
    out["auroc"] = {s: vx.auc([c[s] for c in cands if c["right"]], [c[s] for c in cands if not c["right"]]) for s in ("S", "L", "Lb")}
    return out


def risk(test, dev):
    rows = {}
    for name in STOP:
        (tc, tk), (dc, dk) = test["arms"][name], dev["arms"][name]
        t70, t95 = r0.threshold_coverage(dk), r0.threshold_accuracy(dc, dk)
        rows[name] = {"accuracy": float(tc.mean()), "aurc": r0.aurc(tc, tk), "at70": r0.at(tc, tk, t70),
                      "at95": r0.at(tc, tk, t95), "dev_accuracy": float(dc.mean())}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("new", "new-cross", "old", "old-cross", "new-dev", "new-dev-cross", "old-dev", "old-dev-cross"):
        parser.add_argument(f"--{name}", action="append", default=[], help="folder (repeatable)")
    parser.add_argument("--split", default="test5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vh.check_frozen()
    new, old = pair(args.split, args.new, args.new_cross), pair(args.split, args.old, args.old_cross)
    ids = [p["id"] for p in new["problems"]]
    if ids != [p["id"] for p in old["problems"]]:
        raise SystemExit("the two pairs do not cover the same stories in the same order")
    genders = rb.gazetteer()
    rules, answered = [], []
    for p in new["problems"]:
        got, _ = xtasks.clutrr_solve(rb.clutrr_story(p["row"], genders), p["row"]["question"])
        rules.append(got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"])))
        answered.append(got is not None)
    rules, answered = np.array(rules, float), np.array(answered, bool)
    n8_new, n8_old = new["arms"]["N8u"][0], old["arms"]["N8u"][0]
    hyb_new, hyb_old = np.where(answered, rules, n8_new), np.where(answered, rules, n8_old)
    mc = lambda a, b: va.mcnemar([bool(x) for x in a], [bool(x) for x in b])  # noqa: E731
    t = {"HF1: N8u new vs N8u earlier": mc(n8_new, n8_old), "HF2: hybrid new vs hybrid earlier": mc(hyb_new, hyb_old),
         "HF3: hybrid new vs N8u new": mc(hyb_new, n8_new)}
    for (name, d), ph in zip(t.items(), vh.holm([d["p"] for d in t.values()])):
        d.update(p_holm=ph, holds=ph < 0.05 and d["first_only"] > d["second_only"])
    k_ans, n_ans = int(rules[answered].sum()), int(answered.sum())
    ci = vh.wilson(k_ans, n_ans)
    acc = {"hybrid new": hyb_new.mean(), "hybrid earlier": hyb_old.mean(), "rules alone": rules.mean()}
    for label, pr in (("new", new), ("earlier", old)):
        acc[f"4B alone {label}"] = pr["4B alone"].mean()
        for name, (c, _) in pr["arms"].items():
            acc[f"{name} {label}"] = c.mean()
    ks = [p["ref"]["k"] for p in new["problems"]]
    report = {
        "split": args.split, "stories": len(ids), "missing_cross": {"new": new["missing_cross"], "earlier": old["missing_cross"]},
        "accuracy": {k: float(v) for k, v in acc.items()}, "tests": t,
        "secondary": {"4B alone new vs earlier": mc(new["4B alone"], old["4B alone"]),
                      "C10 new vs earlier": mc(new["arms"]["C10"][0], old["arms"]["C10"][0]),
                      "HX1 new pair: N8u-V3b vs N8u": mc(new["arms"]["N8u-V3b"][0], n8_new),
                      "HX2 new pair: Lb vs L (flags)": mc(new["arms"]["Lb, flags"][0], new["arms"]["L, flags"][0]),
                      "HY3: rules' accuracy when answering": {"answered": n_ans, "right": k_ans, "accuracy": k_ans / max(n_ans, 1),
                                                              "wilson95": ci, "holds": ci[0] >= 0.98},
                      "fallback_story_share": float(1 - answered.mean())},
        "by_k": {f"k={k}": {name: float(np.mean([x for x, kk in zip(v, ks) if kk == k]))
                            for name, v in (("hybrid new", hyb_new), ("hybrid earlier", hyb_old), ("N8u new", n8_new),
                                            ("N8u earlier", n8_old), ("rules", rules))} for k in sorted(set(ks))},
        "auroc": {"new": new["auroc"], "earlier": old["auroc"]}}
    if args.new_dev and args.old_dev:
        report["risk_coverage"] = {"new": risk(new, pair("dev", args.new_dev, args.new_dev_cross)),
                                   "earlier": risk(old, pair("dev", args.old_dev, args.old_dev_cross))}
    show(report)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"Wrote {args.output}")


def show(r):
    print(f"==== {r['split']}: {r['stories']} stories; pool candidates without a cross score: {r['missing_cross']}")
    print("  accuracy: " + "  ".join(f"{k} {v * 100:.1f}" for k, v in r["accuracy"].items()))
    for name, t in r["tests"].items():
        print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}, Holm {t['p_holm']:.3g}, holds: {t['holds']}")
    for name, t in r["secondary"].items():
        if isinstance(t, dict) and "first_only" in t:
            print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
        elif isinstance(t, dict):
            print(f"  {name}: {t['right']}/{t['answered']} = {t['accuracy'] * 100:.1f}%, Wilson95 "
                  f"[{t['wilson95'][0] * 100:.1f}, {t['wilson95'][1] * 100:.1f}], holds: {t['holds']}")
        else:
            print(f"  {name}: {t * 100:.1f}%")
    print("  AUROC: " + "; ".join(f"{p}: " + " ".join(f"{k} {v:.3f}" for k, v in a.items()) for p, a in r["auroc"].items()))
    for label, rows in r.get("risk_coverage", {}).items():
        for name, x in rows.items():
            f = lambda d: "none" if d["accuracy"] is None else f"{d['coverage'] * 100:.0f}%/{d['accuracy'] * 100:.1f}"  # noqa: E731
            print(f"  stop[{label:7s} {name:16s}] acc {x['accuracy'] * 100:.1f}  AURC {x['aurc']:.3f}  @70 {f(x['at70'])}  @95 {f(x['at95'])}")


if __name__ == "__main__":
    main()
