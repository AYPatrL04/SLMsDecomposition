"""Plan Section 27 analysis (HY): rules first, neural fallback (N8u), on fresh CLUTRR stories (test4).

The rules (src/slm_decomposition/rulebased.py) translate every story; when the solver answers from their lines, that
is the hybrid's answer, otherwise N8u's (V3 over greedy + 8 seeded samples per X2-2 translator, every sentence).
The rule and solver code must match the SHA-256 hashes frozen in Section 27, or the script stops.

Tests (stories; McNemar, two-sided; Holm over HY1 and HY2): HY1 hybrid > N8u (primary); HY2 hybrid > rules alone;
HY3 the rules' accuracy on the stories they answer, Wilson 95% interval, holds if the lower bound >= 98%.
Secondary: hybrid with N4, N8u vs N4, fallback shares (stories, sentences), accuracy by k.

    python experiments/3-translation/analysis/verify_hybrid.py --dir test4=GEN1/out/test4 ... --dir test4=SCORE/out/test4 \
        --split test4 --output OUT.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
import verify_scaling as vs  # noqa: E402
from slm_decomposition import rulebased as rb, xtasks  # noqa: E402

FROZEN = {"src/slm_decomposition/rulebased.py": "400f830443e9a48b9fc928a34b204b7a58ec93405c862f5edac480be2c1ef2bf",
          "src/slm_decomposition/xtasks.py": "97a53c68aee2390be75b640c6d46309e692b9eb0e1630df2feadcd6f203680ae",
          "src/slm_decomposition/clutrr.py": "c360cc7b3c5b390dff98d8ddd0033791f349382fe21d86812e054acd685fcd91"}
NEEDED = ["g"] + [f"s{i}" for i in range(1, 9)]


def check_frozen():
    changed = [f for f, h in FROZEN.items() if hashlib.sha256((va.ROOT / f).read_bytes()).hexdigest() != h]
    if changed:
        raise SystemExit(f"Frozen code changed since plan Section 27: {changed}")


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder (repeatable)")
    parser.add_argument("--split", default="test4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_frozen()
    roots = [Path(p) for s, p in (x.split("=", 1) for x in args.dir) if s == args.split]
    problems = vc.load(roots, args.split)
    missing = [s for s in NEEDED if not any(c["src"] == s for st in problems[0]["steps"] for c in st["cands"])]
    if missing:
        raise SystemExit(f"No candidates from {missing}")
    v0 = vc.read_v0(roots)
    res = vc.evaluate(problems, args.split, v0, {k: vs.POOLS[k] for k in ("C10", "N4", "N8u")}, {})
    genders = rb.gazetteer()
    rules, answered, hyb8, hyb4, ks, steps_all, steps_fallback = [], [], [], [], [], 0, 0
    for i, p in enumerate(problems):
        got, _ = xtasks.clutrr_solve(rb.clutrr_story(p["row"], genders), p["row"]["question"])
        ok = got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))
        rules.append(ok)
        answered.append(got is not None)
        hyb8.append(ok if got is not None else res["N8u"]["correct"][i])
        hyb4.append(ok if got is not None else res["N4"]["correct"][i])
        ks.append(p["ref"]["k"])
        steps_all += len(p["steps"])
        steps_fallback += len(p["steps"]) * (got is None)
    n = len(problems)
    acc = {"hybrid (rules, then N8u)": sum(hyb8) / n, "hybrid with N4": sum(hyb4) / n, "rules alone": sum(rules) / n,
           **{c: res[c]["accuracy"] for c in ("N8u", "N4", "C10")}}
    t1 = va.mcnemar(hyb8, res["N8u"]["correct"])
    t2 = va.mcnemar(hyb8, rules)
    p1, p2 = holm([t1["p"], t2["p"]])
    n_ans = sum(answered)
    k_ans = sum(r for r, a in zip(rules, answered) if a)
    ci = wilson(k_ans, n_ans)
    report = {
        "split": args.split, "stories": n, "accuracy": acc,
        "tests": {"HY1: hybrid vs N8u": dict(t1, p_holm=p1, holds=p1 < 0.05 and t1["first_only"] > t1["second_only"]),
                  "HY2: hybrid vs rules alone": dict(t2, p_holm=p2, holds=p2 < 0.05 and t2["first_only"] > t2["second_only"]),
                  "HY3: rules' accuracy when answering": {"answered": n_ans, "right": k_ans, "accuracy": k_ans / max(n_ans, 1),
                                                          "wilson95": ci, "holds": ci[0] >= 0.98}},
        "secondary": {"hybrid with N4 vs N4": va.mcnemar(hyb4, res["N4"]["correct"]),
                      "N8u vs N4": va.mcnemar(res["N8u"]["correct"], res["N4"]["correct"]),
                      "fallback_story_share": 1 - n_ans / n, "fallback_sentence_share": steps_fallback / steps_all},
        "by_k": {f"k={k}": {name: sum(x for x, kk in zip(v, ks) if kk == k) / ks.count(k)
                            for name, v in (("hybrid", hyb8), ("N8u", res["N8u"]["correct"]), ("rules", rules))}
                 for k in sorted(set(ks))}}
    print(f"==== {args.split}: {n} stories")
    print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in acc.items()))
    for name, t in report["tests"].items():
        if "first_only" in t:
            print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}, Holm {t['p_holm']:.3g}, holds: {t['holds']}")
        else:
            print(f"  {name}: {t['right']}/{t['answered']} = {t['accuracy'] * 100:.1f}%, Wilson95 "
                  f"[{t['wilson95'][0] * 100:.1f}, {t['wilson95'][1] * 100:.1f}], holds: {t['holds']}")
    s = report["secondary"]
    print(f"  fallback: {s['fallback_story_share'] * 100:.1f}% of stories, {s['fallback_sentence_share'] * 100:.1f}% of sentences")
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
