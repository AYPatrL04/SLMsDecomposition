"""Plan Section 33 analysis (PW2, exploratory): the ProofWriter pipeline with the longer-trained 4B, plus both-translator
probability.

Candidates, flags, S, K, L, the open-step gate and the solver are those of verify_pw.py (Section 22). Lb = sqrt(L_0.8B x
L_4B) per candidate, both terms read from the same log-probability files (`verify units --cross` scored every candidate
under both translators). Conditions:
- Section 22's: C0, G4, C4, C10, N4, N4u; oracles O2, O4.
- C4b: the greedy pair, the higher Lb on disagreeing steps (code flags first). C10b: V3b = S*K*Lb on the pair.
- N4u-Lb: greedy + 4 samples of both, every step, the highest Lb (flags first; ties to greedy, then 0.8B).
- N4u-V3b: the same pool ranked by S*K*Lb.
A theory's confidence is its lowest chosen step score (C4: L; C4b and N4u-Lb: Lb; V3 conditions: S*K*L; V3b: S*K*Lb).
For risk-coverage, "G4-L" is G4 with its own L as confidence.

Readouts: question and theory accuracy for every condition; McNemar against G4 for C4, C10, C4b, C10b, N4u-Lb and
N4u-V3b; AURC and coverage/accuracy at dev-chosen thresholds; AUROC of S, L and Lb on all candidates; the dev choice
(highest dev accuracy among non-oracle conditions; ties to the cheaper in COST order), reported before test.

    python experiments/3-translation/analysis/verify_pw2.py --dir dev=PW2DEV/out/dev --dir test=PW2TEST/out/test --output OUT.json
Check on Section 22's dev data (with Section 26's cross scores; dev only):
    --dir dev=p1-translate-1/out/dev --dir dev=p1-score-1/out/dev --dir dev=vx-dev-1/out/pw-dev --splits dev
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
import verify_pw as vp  # noqa: E402
from slm_decomposition import proofwriter as pw, verify  # noqa: E402

SIZES = ("0.8b", "4b")
# Cheapest first: one translator; the pair by probability; the pair with V0; the pool by probability; the pool with V0.
COST = ["C0", "G4", "C4", "C4b", "C10", "C10b", "N4", "N4u-Lb", "N4u", "N4u-V3b"]
VS_G4 = ["C4", "C10", "C4b", "C10b", "N4u-Lb", "N4u-V3b"]
STOP = ["G4-L", "C4", "C10", "C4b", "N4u-Lb"]


def add_lb(problems, roots):
    lp = {s: vx.read_scores(roots, "logprob", f"likelihood-*-{s}.json") for s in SIZES}
    missing = 0
    for p in problems:
        for st, prompt in zip(p["steps"], pw.prompts(p["row"])):
            for c in st["cands"]:
                x = [lp[s].get(verify.key(s, prompt, c["text"])) for s in SIZES]
                missing += sum(v is None for v in x)
                c["Lb"] = math.sqrt(math.exp(x[0]) * math.exp(x[1])) if None not in x else 0.0
    return missing


def swapped(problems, fn):
    """Run fn with each candidate's L replaced by Lb, then restore L."""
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


def rank_only(problems, key):
    """Greedy + 4 samples of both, every step, highest `key` after code flags (ties to greedy, then 0.8B)."""
    correct, conf, theory = [], [], []
    for p in problems:
        chosen = []
        for st in p["steps"]:
            passing = [c for c in st["cands"] if not c["flags"]] or st["cands"]
            chosen.append(max(passing, key=lambda c: (c[key], c["src"] == "g", c["size"] == "0.8b")))
        marks = vp.answers(p, [c["text"] for c in chosen])
        correct += marks
        conf += [min((c[key] for c in chosen), default=1.0)] * len(marks)
        theory.append(all(marks))
    return {"correct": correct, "conf": conf, "theory": theory, "accuracy": sum(correct) / len(correct)}


def g4_by_l(problems):
    correct, conf, theory = [], [], []
    for p in problems:
        marks = vp.answers(p, [st["g4"]["text"] for st in p["steps"]])
        correct += marks
        conf += [min((st["g4"]["L"] for st in p["steps"]), default=1.0)] * len(marks)
        theory.append(all(marks))
    return {"correct": correct, "conf": conf, "theory": theory, "accuracy": sum(correct) / len(correct)}


def analyse(roots, split):
    problems = vp.load(roots, split)
    missing = add_lb(problems, roots)
    v0 = vc.read_v0(roots)
    res = vp.evaluate(problems, v0)
    b = swapped(problems, lambda: vp.evaluate(problems, v0))
    res["C4b"], res["C10b"], res["N4u-V3b"] = b["C4"], b["C10"], b["N4u"]
    res["N4u-Lb"] = rank_only(problems, "Lb")
    res["N4u-L"] = rank_only(problems, "L")
    res["G4-L"] = g4_by_l(problems)
    steps = [st for p in problems for st in p["steps"]]
    cands = [c for st in steps for c in st["cands"]]
    stats = {"theories": len(problems), "questions": len(res["C10"]["correct"]), "steps": len(steps),
             "open_steps": sum(st["open"] for st in steps), "missing_likelihoods": missing,
             "steps_right": {s: sum(st[k]["right"] for st in steps) / len(steps) for s, k in (("0.8b", "g08"), ("4b", "g4"))},
             "disagreeing_steps": sum(not st["agree"] for st in steps)}
    auroc = {s: vx.auc([c[s] for c in cands if c["right"]], [c[s] for c in cands if not c["right"]]) for s in ("S", "L", "Lb")}
    return res, stats, auroc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder (repeatable per split)")
    parser.add_argument("--splits", default="dev,test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {}
    for split, path in (x.split("=", 1) for x in args.dir):
        roots.setdefault(split, []).append(Path(path))
    report, thresholds = {}, {}
    for split in args.splits.split(","):
        res, stats, auroc = analyse(roots[split], split)
        named = [c for c in res if c != "G4-L"]
        r = {"stats": stats,
             "accuracy": {c: res[c]["accuracy"] for c in named},
             "theory_accuracy": {c: sum(res[c]["theory"]) / len(res[c]["theory"]) for c in named},
             "auroc": auroc}
        if split == "dev":
            best = max(COST, key=lambda c: (round(res[c]["accuracy"], 12), -COST.index(c)))
            r["choice"] = best
            thresholds = {c: {str(cov): va.threshold_for(res[c]["conf"], cov) for cov in va.COVERAGES} for c in STOP}
        r["tests_vs_G4"] = {c: va.mcnemar(res[c]["correct"], res["G4"]["correct"]) for c in VS_G4}
        r["tests_vs_G4_theories"] = {c: va.mcnemar(res[c]["theory"], res["G4"]["theory"]) for c in VS_G4}
        r["early_stopping"] = {}
        for c in STOP:
            r["early_stopping"][c] = {"aurc": va.aurc(res[c]["conf"], res[c]["correct"]),
                                      "targets": {k: va.selective(res[c]["conf"], res[c]["correct"], t)
                                                  for k, t in thresholds[c].items()}}
        report[split] = r
        show(split, r)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def show(split, r):
    print(f"\n==== {split}: {r['stats']}")
    if "choice" in r:
        print(f"  dev choice (highest dev accuracy, ties to cheaper): {r['choice']}")
    print("  accuracy (questions): " + "  ".join(f"{c} {v * 100:.2f}" for c, v in r["accuracy"].items()))
    print("  all questions of a theory right: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["theory_accuracy"].items()))
    for name, t in r["tests_vs_G4"].items():
        th = r["tests_vs_G4_theories"][name]
        print(f"  {name} vs G4: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}"
              f"   (theories {th['first_only']} vs {th['second_only']}, p={th['p']:.3g})")
    for c, e in r["early_stopping"].items():
        tg = "  ".join(f"{cov}: {d['answered'] * 100:.0f}%/{va._pct(d['accuracy_answered'])}" for cov, d in e["targets"].items())
        print(f"  stop[{c:6s}] AURC {e['aurc']:.4f}  {tg}")
    print("  AUROC right vs wrong candidates: " + "  ".join(f"{k} {v:.3f}" for k, v in r["auroc"].items()))


if __name__ == "__main__":
    main()
