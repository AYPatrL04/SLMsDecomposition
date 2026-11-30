"""Why N4 loses to C10 on ProofWriter (Section 22 follow-up, exploratory, not pre-registered).

For every test step where N4 and C10 choose different translations, compare the two choices: which is right
(lines equal to gold), the source of N4's choice, and its S, K, L against C10's choice; classify N4's wrong
choices by how they differ from gold (extra lines, missing lines, both) and whether the extra lines restate
gold lines of earlier sentences (which the V0 premise includes). Also recompute N4 with K over the greedy pair
only (K2) and with K dropped, to see which part of the score drives the loss.

    python experiments/3-translation/analysis/diagnose_pw_n4.py --dir test=runs/v100/p1-translate-1/out/test \
        --dir test=runs/v100/p1-score-1/out/test --output experiments/3-translation/results/diagnose_pw_n4.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_pw as vp  # noqa: E402
from slm_decomposition import proofwriter as pw, verify  # noqa: E402


def lines(text):
    return set(pw.statements(text) or [])


def gold_lines(gold):
    return set(pw.statements("\n".join(gold) or "None"))


def variant(step, v0, k_pool):
    """N4's choice with K computed over `k_pool` ('pool', 'pair' or None for no K)."""
    if not step["open"]:
        return step["g08"]
    pool = step["cands"]
    passing = [c for c in pool if not c["flags"]] or pool
    pair = [step["g08"]["text"], step["g4"]["text"]]
    texts = [c["text"] for c in pool] if k_pool == "pool" else pair

    def score(c):
        k = verify.pw_completeness(c["text"], texts, step["premise"], v0) if k_pool else 1.0
        return c["S"] * k * c["L"]
    return max(passing, key=lambda c: (score(c), c["src"] == "g", c["size"] == "0.8b"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = [Path(x.split("=", 1)[1]) for x in args.dir]
    problems = vp.load(roots, "test")
    v0 = vp.vc.read_v0(roots)
    rows = []
    for p in problems:
        golds = p["ref"]["gold"]
        for i, st in enumerate(p["steps"]):
            n4, _ = vp.pick(st, "N4", v0)
            c10, _ = vp.pick(st, "C10", v0)
            if n4["text"] == c10["text"]:
                continue
            pool = [c["text"] for c in st["cands"]]
            pair = [st["g08"]["text"], st["g4"]["text"]]
            g = gold_lines(golds[i])
            earlier = set().union(*[gold_lines(x) for x in golds[max(0, i - pw.CONTEXT):i]]) if i else set()
            mine = lines(n4["text"])
            extra, missing = mine - g, g - mine
            rows.append({
                "theory": p["id"], "step": i, "n4_right": n4["right"], "c10_right": c10["right"],
                "n4_src": f"{n4['size']}/{n4['src']}", "c10_src": f"{c10['size']}/{c10['src']}",
                "n4": {"S": n4["S"], "K_pool": verify.pw_completeness(n4["text"], pool, st["premise"], v0),
                       "K_pair": verify.pw_completeness(n4["text"], pair, st["premise"], v0), "L": n4["L"]},
                "c10": {"S": c10["S"], "K_pool": verify.pw_completeness(c10["text"], pool, st["premise"], v0),
                        "K_pair": verify.pw_completeness(c10["text"], pair, st["premise"], v0), "L": c10["L"]},
                "kind": ("extra+missing" if extra and missing else "extra" if extra else "missing" if missing else "right"),
                "extra_restates_earlier": bool(extra) and extra <= earlier,
                "sentence": p["row"]["sentences"][i], "gold": golds[i], "n4_text": n4["text"], "c10_text": c10["text"]})
    worse = [r for r in rows if r["c10_right"] and not r["n4_right"]]
    better = [r for r in rows if r["n4_right"] and not r["c10_right"]]
    summary = {"steps_where_choice_differs": len(rows), "n4_wrong_c10_right": len(worse), "n4_right_c10_wrong": len(better),
               "worse_by_source": Counter(r["n4_src"] for r in worse), "worse_by_kind": Counter(r["kind"] for r in worse),
               "worse_extra_restates_earlier": sum(r["extra_restates_earlier"] for r in worse),
               "worse_c10_K_pool_below_1": sum(r["c10"]["K_pool"] < 1 for r in worse),
               "worse_c10_K_pair_below_1": sum(r["c10"]["K_pair"] < 1 for r in worse),
               "worse_n4_L_below_c10_L": sum(r["n4"]["L"] < r["c10"]["L"] for r in worse)}
    # counterfactual variants of N4 (exploratory): question accuracy on test
    acc = {}
    for name, k in (("N4 (as run: K over pool)", "pool"), ("N4, K over greedy pair", "pair"), ("N4, no K", None)):
        marks = []
        for p in problems:
            marks += vp.answers(p, [variant(st, v0, k)["text"] for st in p["steps"]])
        acc[name] = sum(marks) / len(marks)
    res = vp.evaluate(problems, v0)
    acc["C10"], acc["C4"] = res["C10"]["accuracy"], res["C4"]["accuracy"]
    summary["accuracy"] = acc
    print(json.dumps(summary, indent=1, default=float))
    for r in worse[:12]:
        print(f"\n[{r['n4_src']} vs {r['c10_src']}] {r['kind']}{' (restates earlier)' if r['extra_restates_earlier'] else ''}"
              f"  N4 S{r['n4']['S']:.2f} K{r['n4']['K_pool']:.2f} L{r['n4']['L']:.2f} | C10 S{r['c10']['S']:.2f} "
              f"Kpool{r['c10']['K_pool']:.2f} Kpair{r['c10']['K_pair']:.2f} L{r['c10']['L']:.2f}")
        print(f"  sentence: {r['sentence']}\n  gold: {r['gold']}\n  N4:  {r['n4_text']!r}\n  C10: {r['c10_text']!r}")
    args.output.write_text(json.dumps({"summary": summary, "steps": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
