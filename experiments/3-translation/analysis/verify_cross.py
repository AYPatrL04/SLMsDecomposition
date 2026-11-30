"""Plan Section 26 (exploratory, dev only): cross-scoring by the other translator, and a 0.8B verifier trained on
ProofWriter's own rule pairs.

Per candidate translation of a step:
- L: mean-token probability under the translator that wrote it (as in V3); Lx: under the other translator;
  Lb = sqrt(L_0.8B x L_4B), both translators' view.
- S, K: V0 (DeBERTa) as in V3. Sp, Kp: the same with the ProofWriter verifier's scores (ProofWriter only).
Rankers: L, Lb, V3 = S*K*L, V3b = S*K*Lb, and for ProofWriter Vp = Sp*Kp*L, Vpb = Sp*Kp*Lb, Sp*Kp.
Readouts on dev, per task: (1) on open steps whose pool holds a right and a wrong candidate, the share where the
top candidate is right (greedy pair; greedy + 4 samples each); (2) answer accuracy when the ranker chooses on the
pair (disagreeing steps), on the pool at open steps, and on the pool at every step; (3) AUROC of each score for
right vs wrong candidates; (4) for the ProofWriter verifier, AUROC and accuracy on held-out dev pairs (gold vs edits).
The open-step gate stays V3's (V0-based), so only the choice changes. Code flags remove candidates first, as in V3.

    python experiments/3-translation/analysis/verify_cross.py --clutrr DEV_DIR ... --proofwriter DEV_DIR ... --pairs SCORES.json \
        --output OUT.json
"""
import argparse
import bisect
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_candidates as vc  # noqa: E402
import verify_pw as vp  # noqa: E402
from slm_decomposition import proofwriter as pw, verify, xtasks  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

SIZES = ("0.8b", "4b")
POOL = {"g", "s1", "s2", "s3", "s4"}


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    neg = sorted(neg)
    return sum(bisect.bisect_left(neg, x) + 0.5 * (bisect.bisect_right(neg, x) - bisect.bisect_left(neg, x))
               for x in pos) / (len(pos) * len(neg))


def read_scores(roots, folder, pattern):
    out = {}
    for r in roots:
        for f in (r / "scores" / folder).glob(pattern):
            if f.name.startswith("receipt"):
                continue
            out.update(read_json(f))
    return out


def prompts_of(task, row):
    if task == "proofwriter":
        return pw.prompts(row)
    sentences = [s for s, _ in verify.clutrr_steps(row)]
    return [xtasks.clutrr_prompt(sentences[max(0, i - verify.CONTEXT):i], s) for i, s in enumerate(sentences)]


def S_of(task, text, premise, scores):
    statements = pw.statements(text) if task == "proofwriter" else verify.clutrr_statements(text)
    if statements is None:
        return 0.0
    if not statements:
        return 1.0
    found = [scores.get(verify.key(premise, st)) for st in statements]
    return min(found) if all(x is not None for x in found) else 0.0


def prepare(task, roots):
    problems = vp.load(roots, "dev") if task == "proofwriter" else vc.load(roots, "dev")
    lp = {s: read_scores(roots, "logprob", f"likelihood-*-{s}.json") for s in SIZES}
    vpw = read_scores(roots, "vpw", "units-*.json") if task == "proofwriter" else {}
    missing = 0
    for p in problems:
        for i, (st, prompt) in enumerate(zip(p["steps"], prompts_of(task, p["row"]))):
            for c in st["cands"]:
                c["Lsize"] = {}
                for s in SIZES:
                    x = lp[s].get(verify.key(s, prompt, c["text"]))
                    missing += x is None
                    c["Lsize"][s] = math.exp(x) if x is not None else 0.0
                c["Lb"] = math.sqrt(c["Lsize"]["0.8b"] * c["Lsize"]["4b"])
                if vpw:
                    c["Sp"] = S_of(task, c["text"], st["premise"], vpw)
    return problems, vc.read_v0(roots), vpw, missing


def rankers(task, vpw):
    comp = verify.pw_completeness if task == "proofwriter" else verify.completeness
    out = {"L": lambda c, st, texts, v0: c["L"],
           "Lb": lambda c, st, texts, v0: c["Lb"],
           "V3 (S*K*L)": lambda c, st, texts, v0: c["S"] * comp(c["text"], texts, st["premise"], v0) * c["L"],
           "V3b (S*K*Lb)": lambda c, st, texts, v0: c["S"] * comp(c["text"], texts, st["premise"], v0) * c["Lb"]}
    if vpw:
        out["Vp (Sp*Kp*L)"] = lambda c, st, texts, v0: c["Sp"] * comp(c["text"], texts, st["premise"], vpw) * c["L"]
        out["Vpb (Sp*Kp*Lb)"] = lambda c, st, texts, v0: c["Sp"] * comp(c["text"], texts, st["premise"], vpw) * c["Lb"]
        out["Sp*Kp"] = lambda c, st, texts, v0: c["Sp"] * comp(c["text"], texts, st["premise"], vpw)
    return out


def choose(st, sources, rank, v0, mode):
    if mode == "pair" and st["agree"] or mode == "pool, open steps" and not st["open"]:
        return st["g08"]
    pool = [c for c in st["cands"] if c["src"] in sources]
    texts = [c["text"] for c in pool]
    passing = [c for c in pool if not c["flags"]] or pool
    return max(passing, key=lambda c: (rank(c, st, texts, v0), c["src"] == "g", c["size"] == "0.8b"))


def correct(task, p, texts, solve):
    if task == "proofwriter":
        return vp.answers(p, texts)
    got, _ = solve(texts, p["row"]["question"])
    return [got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))]


def analyse(task, roots):
    problems, v0, vpw, missing = prepare(task, roots)
    solve = vc.solver("dev") if task == "clutrr" else None
    out = {"missing_likelihoods": missing, "top_right": {}, "accuracy": {}, "auroc": {}}
    for name, rank in rankers(task, vpw).items():
        tops = {}
        for label, sources in (("greedy pair", {"g"}), ("greedy + 4 samples each", POOL)):
            n = hit = 0
            for p in problems:
                for st in p["steps"]:
                    pool = [c for c in st["cands"] if c["src"] in sources]
                    if not st["open"] or all(c["right"] for c in pool) or not any(c["right"] for c in pool):
                        continue
                    texts = [c["text"] for c in pool]
                    passing = [c for c in pool if not c["flags"]] or pool
                    n += 1
                    hit += max(passing, key=lambda c: rank(c, st, texts, v0))["right"]
            tops[label] = {"steps": n, "right": hit / n}
        out["top_right"][name] = tops
        acc = {}
        for mode, sources in (("pair", {"g"}), ("pool, open steps", POOL), ("pool, every step", POOL)):
            marks = []
            for p in problems:
                marks += correct(task, p, [choose(st, sources, rank, v0, mode)["text"] for st in p["steps"]], solve)
            acc[mode] = sum(marks) / len(marks)
        out["accuracy"][name] = acc
    cands = [c for p in problems for st in p["steps"] for c in st["cands"]]
    for score in ("S", "L", "Lb") + (("Sp",) if vpw else ()):
        out["auroc"][score] = auc([c[score] for c in cands if c["right"]], [c[score] for c in cands if not c["right"]])
    marks = []
    for p in problems:
        marks += correct(task, p, [st["g08"]["text"] for st in p["steps"]], solve)
    out["accuracy_0.8b_alone"] = sum(marks) / len(marks)
    return out


def pairs_check(scores_path):
    rows = {r["id"]: r for r in read_json(Path("data/verify/pw-dev.json.gz"))}
    scores = read_json(scores_path)
    pos = [scores[k] for k, r in rows.items() if r["label"]]
    neg = [scores[k] for k, r in rows.items() if not r["label"]]
    by_kind = {}
    for k, r in rows.items():
        by_kind.setdefault(r["source"], []).append((scores[k] >= 0.5) == r["label"])
    return {"auroc": auc(pos, neg), "accuracy_at_0.5": sum((scores[k] >= 0.5) == r["label"] for k, r in rows.items()) / len(rows),
            "accuracy_by_kind": {k: sum(v) / len(v) for k, v in sorted(by_kind.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clutrr", action="append", type=Path, default=[], help="CLUTRR dev folder (repeatable)")
    parser.add_argument("--proofwriter", action="append", type=Path, default=[], help="ProofWriter dev folder (repeatable)")
    parser.add_argument("--pairs", action="append", default=[], help="name=ProofWriter verifier scores on data/verify/pw-dev.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for task, roots in (("clutrr", args.clutrr), ("proofwriter", args.proofwriter)):
        if roots:
            report[task] = analyse(task, roots)
    if args.pairs:
        report["proofwriter_verifier_dev_pairs"] = {n: pairs_check(Path(f)) for n, f in (x.split("=", 1) for x in args.pairs)}
    for task in ("clutrr", "proofwriter"):
        if task not in report:
            continue
        r = report[task]
        print(f"\n==== {task} dev (0.8B alone {r['accuracy_0.8b_alone'] * 100:.1f}%; missing likelihoods {r['missing_likelihoods']})")
        print(f"  {'ranker':16s} {'top right: pair':>16s} {'pool':>6s} | {'accuracy: pair':>15s} {'pool open':>10s} {'pool all':>9s}")
        for name in r["accuracy"]:
            t, a = r["top_right"][name], r["accuracy"][name]
            print(f"  {name:16s} {t['greedy pair']['right'] * 100:15.0f}% {t['greedy + 4 samples each']['right'] * 100:5.0f}% | "
                  f"{a['pair'] * 100:14.1f}% {a['pool, open steps'] * 100:9.1f}% {a['pool, every step'] * 100:8.1f}%")
        print("  AUROC right vs wrong candidates: " + "  ".join(f"{k} {v:.3f}" for k, v in r["auroc"].items()))
    if "proofwriter_verifier_dev_pairs" in report:
        print("\nProofWriter verifier on dev pairs:", json.dumps(report["proofwriter_verifier_dev_pairs"], indent=1))
    args.output.write_text(json.dumps(report, indent=1))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
