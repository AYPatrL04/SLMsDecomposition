"""Plan Section 32.3 (R0, exploratory): the risk-coverage ledger on existing runs.

For each test set, the same candidates and solvers as the earlier analyses (verify_candidates.py for CLUTRR,
verify_pw.py for ProofWriter), ranked by six variants of the step score (arms). Each arm drops one signal of V3, or keeps
only the General ones (plan Section 32.2):
  V3             S x K x L, all code flags                     (General + External model + Task code)
  -task flags    S x K x L, only the parse check              (drops Task code)
  -S             K x L, all flags                             (K still uses V0 to find supported lines)
  -K             S x L, all flags
  -L             S x K, all flags                             (no translator signal)
  general only   L, only the parse check                      (General signals only)
Pools: the greedy pair (agreeing pairs keep the 0.8B text, as C10) and the dev-chosen sample pool on every step
(CLUTRR test3 and test: N8u; release-gen: N16u; ProofWriter: N4u). A story's (theory's) confidence is its lowest chosen
step score under the same arm. Thresholds are chosen on that server's dev set and applied unchanged:
  @70%   the dev threshold for 70% coverage: test coverage and accuracy of the answered units
  @95%   the lowest dev threshold whose answered dev accuracy is >= 95%: test coverage and accuracy
  AURC   area under the risk-coverage curve on test (lower is better)
Differences against V3 (full accuracy; accuracy answered @70%, each arm at its own threshold) get 95% intervals from a
bootstrap over stories (ProofWriter: theories), 10,000 replicates. Every set was used before, so this is exploratory.

With --cross (plan Section 35, VXE), CLUTRR sets that have both-translator scores (CROSS below) get two more arms, with
Lb = sqrt(L_0.8B x L_4B) read as in verify_cross_test.py (dev thresholds use dev's cross scores):
  general only, Lb   Lb, only the parse check                (General signals only, both translators)
  V3 with Lb         S x K x Lb, all flags                    (V3b, Section 28)
and the AUROC of S, L and Lb over the sample pool's candidates. CLUTRR test4 (Sections 27-28) is a set here only with
--cross; it is the check: its V3 and V3 with Lb rows must equal Section 28's N8u-V3 (87.6%) and N8u-V3b (88.0%).

    python experiments/3-translation/analysis/r0_ledger.py --output experiments/3-translation/results/r0_ledger.json   (paths: see SETS below)
    python experiments/3-translation/analysis/r0_ledger.py --cross --sets "CLUTRR test4" ... --output experiments/3-translation/results/r0_ledger_cross.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_candidates as vc  # noqa: E402
import verify_cross as vx  # noqa: E402
import verify_cross_test as vt  # noqa: E402
import verify_pw as vp  # noqa: E402
from slm_decomposition import verify, xtasks  # noqa: E402

RUNS = vc.va.ROOT / "runs"
EXP, PER = RUNS / "v100", RUNS / "a6000"
CL_DEV = [EXP / "v4-dev-1/out/dev", EXP / "v6-dev-g1-1/out/dev", EXP / "v6-dev-g2-1/out/dev", EXP / "v6-dev-score-1/out/dev"]
SETS = [  # name, task, split, test roots, dev roots, sample pool size
    ("CLUTRR test3", "clutrr", "test3", [EXP / f"v6-test3-g{i}-1/out/test3" for i in range(1, 7)] + [EXP / "v6-test3-score-1/out/test3"], CL_DEV, 8),
    ("CLUTRR test", "clutrr", "test", [EXP / "v4-test-1/out/test"] + [EXP / f"v6-test-g{i}-1/out/test" for i in range(1, 4)] + [EXP / "v6-test-score-1/out/test"], CL_DEV, 8),
    ("CLUTRR release-gen (A6000 server)", "clutrr", "release-gen", [PER / "v4-release-1/out/release-gen", PER / "v6-release-1/out/release-gen"],
     [PER / "v4-release-1/out/dev", PER / "v6-release-1/out/dev"], 16),
    ("CLUTRR test4", "clutrr", "test4", [EXP / f"v8-test4-g{i}-1/out/test4" for i in range(1, 4)] + [EXP / "v8-test4-score-1/out/test4"], CL_DEV, 8),
    ("ProofWriter test", "pw", "test", [EXP / "p1-translate-1/out/test", EXP / "p1-score-1/out/test"],
     [EXP / "p1-translate-1/out/dev", EXP / "p1-score-1/out/dev"], 4),
]
ARMS = {  # name: (signals multiplied, keep task flags)
    "V3": ("SKL", True), "-task flags": ("SKL", False), "-S": ("KL", True), "-K": ("SL", True), "-L": ("SK", True),
    "general only": ("L", False),
}
LB_ARMS = {"general only, Lb": (("Lb",), False), "V3 with Lb": (("S", "K", "Lb"), True)}
# Both-translator scores per split (Sections 28 and 35); all on the V100 cluster, as are these sets' candidates.
CROSS = {"dev": [EXP / "vxe-dev-1/out/dev"], "test3": [EXP / "vxe-test3-1/out/test3"], "test": [EXP / "vxe-test-1/out/test"],
         "test4": [EXP / "vx-test4-1/out/test4"]}
NEEDS = {"V3": "NLI + log-prob passes, task code", "-task flags": "NLI + log-prob passes", "-S": "NLI + log-prob passes, task code",
         "-K": "NLI + log-prob passes, task code", "-L": "NLI pass, task code", "general only": "log-prob pass only",
         "general only, Lb": "log-prob passes by both translators", "V3 with Lb": "NLI + both log-prob passes, task code"}


def prepare(task, split, roots, samples):
    """Problems with each candidate's K computed once per pool."""
    if task == "clutrr":
        problems, v0, comp = vc.load(roots, split), vc.read_v0(roots), verify.completeness
    else:
        problems, v0, comp = vp.load(roots, split), vc.read_v0(roots), verify.pw_completeness
    pools = {"pair": ["g"], "samples": ["g"] + [f"s{i}" for i in range(1, samples + 1)]}
    for p in problems:
        for st in p["steps"]:
            for name, srcs in pools.items():
                pool = [c for c in st["cands"] if c["src"] in srcs]
                texts = [c["text"] for c in pool]
                for c in pool:
                    c.setdefault("K", {})[name] = comp(c["text"], texts, st["premise"], v0)
    return problems, pools


def choose(step, pool_name, srcs, arm):
    signals, task_flags = {**ARMS, **LB_ARMS}[arm]

    def score(c):
        x = 1.0
        for s in signals:
            x *= c["K"][pool_name] if s == "K" else c[s]
        return x
    if pool_name == "pair" and step["agree"]:
        return step["g08"], score(step["g08"])
    pool = [c for c in step["cands"] if c["src"] in srcs]
    passing = [c for c in pool if not (c["flags"] if task_flags else "format" in c["flags"])] or pool
    best = max(passing, key=lambda c: (score(c), c["src"] == "g", c["size"] == "0.8b"))
    return best, score(best)


def units(task, split, problems, pool_name, srcs, arm):
    """Per unit (story, or ProofWriter question): correct, confidence, group (story or theory)."""
    solve = vc.solver(split) if task == "clutrr" else None
    correct, conf, group = [], [], []
    for gi, p in enumerate(problems):
        chosen = [choose(st, pool_name, srcs, arm) for st in p["steps"]]
        texts, c = [x["text"] for x, _ in chosen], min((s for _, s in chosen), default=1.0)
        if task == "clutrr":
            got, _ = solve(texts, p["row"]["question"])
            marks = [got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))]
        else:
            marks = vp.answers(p, texts)
        correct += marks
        conf += [c] * len(marks)
        group += [gi] * len(marks)
    return np.array(correct, float), np.array(conf), np.array(group)


def threshold_coverage(conf, coverage=0.7):
    s = np.sort(conf)[::-1]
    return s[max(0, int(round(coverage * len(s))) - 1)]


def threshold_accuracy(correct, conf, target=0.95):
    order = np.argsort(-conf, kind="stable")
    c, k = correct[order], conf[order]
    cum = np.cumsum(c) / np.arange(1, len(c) + 1)
    best = None
    for i in range(len(c)):
        if (i + 1 == len(c) or k[i + 1] < k[i]) and cum[i] >= target:
            best = k[i]
    return best


def aurc(correct, conf):
    order = np.argsort(-conf, kind="stable")
    risk = 1 - np.cumsum(correct[order]) / np.arange(1, len(correct) + 1)
    return float(risk.mean())


def at(correct, conf, t):
    if t is None:
        return {"coverage": 0.0, "accuracy": None}
    m = conf >= t
    return {"coverage": float(m.mean()), "accuracy": float(correct[m].mean()) if m.any() else None}


def bootstrap(group, series, reps=10000, seed=0):
    """95% intervals of (arm - V3) for full accuracy and accuracy answered @70%, resampling groups."""
    rng = np.random.default_rng(seed)
    n = group.max() + 1
    w = rng.multinomial(n, np.full(n, 1 / n), size=reps)[:, group]  # weight of each unit per replicate
    base_c, base_m = series["V3"]
    out = {}
    for arm, (c, m) in series.items():
        if arm == "V3":
            continue
        full = (w @ c - w @ base_c) / w.sum(1)
        ans = (w @ (c * m)) / np.maximum(w @ m, 1) - (w @ (base_c * base_m)) / np.maximum(w @ base_m, 1)
        out[arm] = {"full": [float(np.percentile(full, 2.5)), float(np.percentile(full, 97.5))],
                    "answered_70": [float(np.percentile(ans, 2.5)), float(np.percentile(ans, 97.5))]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sets", nargs="*", help="only these set names (default: all)")
    parser.add_argument("--cross", action="store_true", help="add the Lb arms where both-translator scores exist (Section 35)")
    args = parser.parse_args()
    report = {}
    for name, task, split, test_roots, dev_roots, samples in SETS:
        if args.sets and name not in args.sets or split == "test4" and not args.cross:
            continue
        dev, pools = prepare(task, "dev", dev_roots, samples)
        test, _ = prepare(task, split, test_roots, samples)
        arms = list(ARMS)
        report[name] = {}
        if args.cross and task == "clutrr" and split in CROSS:
            vt.add_lb(dev, CROSS["dev"])
            vt.add_lb(test, CROSS[split])  # candidates outside the pools (samples 9-16) have no cross scores
            missing = sum(c["Lb"] == 0.0 for probs in (dev, test) for p in probs for st in p["steps"] for c in st["cands"]
                          if c["src"] in pools["samples"])
            arms += list(LB_ARMS)
            cands = [c for p in test for st in p["steps"] for c in st["cands"] if c["src"] in pools["samples"]]
            report[name]["auroc"] = {k: vx.auc([c[k] for c in cands if c["right"]], [c[k] for c in cands if not c["right"]])
                                     for k in ("S", "L", "Lb")}
            report[name]["missing_cross_likelihoods"] = missing
            print(f"\n==== {name}: missing cross likelihoods {missing}; AUROC "
                  + "  ".join(f"{k} {v:.3f}" for k, v in report[name]["auroc"].items()))
        for pool_name, srcs in pools.items():
            label = "greedy pair" if pool_name == "pair" else f"{'N' if task == 'clutrr' else 'N'}{samples}u"
            rows, series, group = {}, {}, None
            for arm in arms:
                dc, dk, _ = units(task, "dev", dev, pool_name, srcs, arm)
                tc, tk, group = units(task, split, test, pool_name, srcs, arm)
                t70, t95 = threshold_coverage(dk), threshold_accuracy(dc, dk)
                a70, a95 = at(tc, tk, t70), at(tc, tk, t95)
                rows[arm] = {"needs": NEEDS[arm], "accuracy": float(tc.mean()), "at70": a70, "at95": a95,
                             "aurc": aurc(tc, tk), "dev_accuracy": float(dc.mean())}
                series[arm] = (tc, (tk >= t70).astype(float))
            ci = bootstrap(group, series)
            for arm in ci:
                rows[arm]["vs_V3_ci95"] = ci[arm]
            report[name][label] = rows
            print(f"\n==== {name}, {label}  (units: {len(group)}; groups: {group.max() + 1})")
            print(f"  {'arm':<16} {'full':>6} {'@70% cov/acc':>15} {'@95% cov/acc':>15} {'AURC':>6}   "
                  f"{'vs V3 full [CI]':>20} {'vs V3 @70 [CI]':>20}")
            for arm, r in rows.items():
                f70 = f"{r['at70']['coverage'] * 100:.0f}%/{r['at70']['accuracy'] * 100:.1f}"
                f95 = (f"{r['at95']['coverage'] * 100:.0f}%/{r['at95']['accuracy'] * 100:.1f}"
                       if r["at95"]["accuracy"] is not None else "none")
                ci = r.get("vs_V3_ci95")
                d_full = f"{(r['accuracy'] - rows['V3']['accuracy']) * 100:+.1f} [{ci['full'][0] * 100:+.1f},{ci['full'][1] * 100:+.1f}]" if ci else ""
                d70 = (f"{(r['at70']['accuracy'] - rows['V3']['at70']['accuracy']) * 100:+.1f} "
                       f"[{ci['answered_70'][0] * 100:+.1f},{ci['answered_70'][1] * 100:+.1f}]") if ci else ""
                print(f"  {arm:<16} {r['accuracy'] * 100:>6.1f} {f70:>15} {f95:>15} {r['aurc']:>6.3f}   {d_full:>20} {d70:>20}")
        args.output.write_text(json.dumps(report, indent=1))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
