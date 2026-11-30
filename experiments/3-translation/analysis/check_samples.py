"""Plan Section 25 (exploratory): should samples be added? A dev check of V3's score against translator probability.

On dev open steps whose pool (greedy + 4 samples per translator) holds at least one right and one wrong candidate:
the share of steps where the top candidate by V3's score (S x K x L) is right, against the share where the top
candidate by L alone is right. Both rank only candidates that pass the code flags (all candidates if none passes).
Rule: add samples only if V3's share is at least L's. The greedy pair is shown for comparison.

    python experiments/3-translation/analysis/check_samples.py --task clutrr --dir RUN/out/dev ... \
        --task proofwriter --dir P1/out/dev --dir SCORE/out/dev --output OUT.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_candidates as vc  # noqa: E402
import verify_pw as vp  # noqa: E402
from slm_decomposition import verify  # noqa: E402

POOLS = {"greedy pair": {"g"}, "greedy + 4 samples each": {"g", "s1", "s2", "s3", "s4"}}


def check(task, roots):
    if task == "clutrr":
        problems, completeness = vc.load(roots, "dev"), verify.completeness
    else:
        problems, completeness = vp.load(roots, "dev"), verify.pw_completeness
    v0 = vc.read_v0(roots)
    out = {}
    for name, sources in POOLS.items():
        n, by_v3, by_l = 0, 0, 0
        for p in problems:
            for st in p["steps"]:
                if not st["open"]:
                    continue
                pool = [c for c in st["cands"] if c["src"] in sources]
                if not any(c["right"] for c in pool) or all(c["right"] for c in pool):
                    continue
                texts = [c["text"] for c in pool]
                passing = [c for c in pool if not c["flags"]] or pool
                n += 1
                by_v3 += max(passing, key=lambda c: c["S"] * completeness(c["text"], texts, st["premise"], v0) * c["L"])["right"]
                by_l += max(passing, key=lambda c: c["L"])["right"]
        out[name] = {"steps": n, "top_by_V3_right": by_v3 / n, "top_by_L_right": by_l / n}
    pool = out["greedy + 4 samples each"]
    out["advice"] = "add samples" if pool["top_by_V3_right"] >= pool["top_by_L_right"] else "do not add samples"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", action="append", required=True, choices=("clutrr", "proofwriter"))
    parser.add_argument("--dir", action="append", required=True, help="dev folder(s) of the task named before it")
    parser.add_argument("--output", type=Path, required=True)
    args, _ = parser.parse_known_args()
    # pair each --dir with the --task most recently named before it on the command line
    roots, task = {}, None
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--task":
            task = argv[i + 1]
        elif a == "--dir":
            roots.setdefault(task, []).append(Path(argv[i + 1]))
    report = {t: check(t, rs) for t, rs in roots.items()}
    for t, r in report.items():
        print(f"\n{t}:")
        for name in POOLS:
            x = r[name]
            print(f"  {name}: {x['steps']} mixed open steps; top by V3 right {x['top_by_V3_right']:.0%}, "
                  f"top by L right {x['top_by_L_right']:.0%}")
        print(f"  advice: {r['advice']}")
    args.output.write_text(json.dumps(report, indent=1))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
