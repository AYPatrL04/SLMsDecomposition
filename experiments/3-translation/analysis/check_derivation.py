"""Plan Section 32.4 (R1, exploratory part): can the pipeline point at its own error?

For each CLUTRR story, the condition's chosen translation of every sentence and its step score (V3, as in
verify_candidates.py). The story's confidence is the lowest step score; the *flagged* sentence is the one with that
score (all sentences for now: the answer's path needs the solver change of Section 32.4). Readouts:
  traceable      wrong answers with at least one wrong chosen sentence (the rest are solver or label issues)
  blame top-1/2  wrong answers whose flagged sentence (or one of the two lowest) is a wrong translation, against the
                 chance that a random sentence of the story is wrong
  one-fix        wrong answers that become right when only the flagged sentence is replaced by its gold translation
  stopping       the dev threshold for 70% coverage applied to the split: coverage, accuracy answered, and the
                 one-fix rate among the stories it stops on
Every set read here was already used by its own tests, so this is exploratory.

    python experiments/3-translation/analysis/check_derivation.py --dir dev=RUNS/v4-dev-1/out/dev --dir dev=RUNS/v6-dev-g1-1/out/dev \
        --dir dev=RUNS/v6-dev-g2-1/out/dev --dir dev=RUNS/v6-dev-score-1/out/dev \
        --dir test3=RUNS/v6-test3-g1-1/out/test3 ... --dir test3=RUNS/v6-test3-score-1/out/test3 \
        --split test3 --conditions C10 N4 N8u --output experiments/3-translation/results/check_derivation_test3.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_candidates as vc  # noqa: E402
import verify_scaling as vsc  # noqa: E402
from slm_decomposition import xtasks  # noqa: E402


def stories(problems, split, cond, v0):
    solve = vc.solver(split)

    def right(texts, p):
        got, _ = solve(texts, p["row"]["question"])
        return got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))
    out = []
    for p in problems:
        _, gold = xtasks.clutrr_gold(p["row"]["document"], p["ref"])
        chosen = [vc.pick(st, cond, v0, vsc.POOLS) for st in p["steps"]]
        texts, ok, score = [c["text"] for c, _ in chosen], [c["right"] for c, _ in chosen], [s for _, s in chosen]
        order = sorted(range(len(score)), key=lambda j: score[j])
        fixed = list(texts)
        fixed[order[0]] = "\n".join(gold[order[0]]) or "None"
        out.append({"correct": right(texts, p), "conf": score[order[0]], "wrong_steps": sum(not x for x in ok),
                    "top1": not ok[order[0]], "top2": any(not ok[j] for j in order[:2]),
                    "chance": sum(not x for x in ok) / len(ok), "steps": len(ok), "one_fix": right(fixed, p)})
    return out


def threshold(rows, coverage=0.7):
    confs = sorted((r["conf"] for r in rows), reverse=True)
    return confs[max(0, int(round(coverage * len(confs))) - 1)]


def summary(rows, t):
    wrong = [r for r in rows if not r["correct"]]
    traced = [r for r in wrong if r["wrong_steps"]]
    stopped = [r for r in rows if r["conf"] < t]
    answered = [r for r in rows if r["conf"] >= t]
    stopped_wrong = [r for r in stopped if not r["correct"]]
    n = len(traced) or 1
    return {"stories": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows), "wrong": len(wrong),
            "traceable": len(traced), "exactly_one_wrong_sentence": sum(r["wrong_steps"] == 1 for r in traced),
            "mean_sentences_in_wrong": sum(r["steps"] for r in traced) / n,
            "blame_top1": sum(r["top1"] for r in traced) / n, "blame_top2": sum(r["top2"] for r in traced) / n,
            "blame_chance": sum(r["chance"] for r in traced) / n,
            "one_fix": sum(r["one_fix"] for r in wrong) / (len(wrong) or 1), "one_fix_count": sum(r["one_fix"] for r in wrong),
            "dev_threshold_70": t, "coverage": len(answered) / len(rows),
            "accuracy_answered": sum(r["correct"] for r in answered) / (len(answered) or 1),
            "stopped": len(stopped), "stopped_wrong": len(stopped_wrong),
            "stopped_wrong_one_fix": sum(r["one_fix"] for r in stopped_wrong),
            "wrong_answered": len(wrong) - len(stopped_wrong)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder (repeatable)")
    parser.add_argument("--dev", default="dev")
    parser.add_argument("--split", default="test3")
    parser.add_argument("--conditions", nargs="+", default=["C10", "N4", "N8u"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {}
    for s, p in (x.split("=", 1) for x in args.dir):
        roots.setdefault(s, []).append(Path(p))
    data = {s: (vc.load(r, s), vc.read_v0(r)) for s, r in roots.items()}
    report = {}
    for cond in args.conditions:
        t = threshold(stories(*data[args.dev][:1], args.dev, cond, data[args.dev][1]))
        r = report[cond] = summary(stories(data[args.split][0], args.split, cond, data[args.split][1]), t)
        print(f"\n==== {args.split} {cond}: accuracy {r['accuracy'] * 100:.1f}%; {r['wrong']} wrong, {r['traceable']} traceable "
              f"to a wrong sentence ({r['exactly_one_wrong_sentence']} with exactly one; {r['mean_sentences_in_wrong']:.1f} sentences on average)")
        print(f"  flagged sentence is wrong: top-1 {r['blame_top1'] * 100:.0f}%, top-2 {r['blame_top2'] * 100:.0f}%, "
              f"chance {r['blame_chance'] * 100:.0f}%")
        print(f"  fixing only the flagged sentence: {r['one_fix_count']}/{r['wrong']} wrong answers become right "
              f"({r['one_fix'] * 100:.0f}%)")
        print(f"  dev 70% threshold: answers {r['coverage'] * 100:.1f}% at {r['accuracy_answered'] * 100:.1f}%; stops on "
              f"{r['stopped']} ({r['stopped_wrong']} of them wrong, {r['stopped_wrong_one_fix']} fixed by one sentence); "
              f"{r['wrong_answered']} wrong answers pass the threshold")
    args.output.write_text(json.dumps({"split": args.split, "conditions": report}, indent=1))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
