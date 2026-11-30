"""Numbers for the comparison report (November 28, 2026): all-deterministic rules, the best neural-symbolic
pipelines, a trained-parts-only pipeline, and the rules-then-neural hybrid, on CLUTRR test3 and ProofWriter test.

Exploratory: the rule translators (src/slm_decomposition/rulebased.py) and the hybrid were built after the neural
test results were known. Rules were written from training stories only and frozen before any test split was run.

- CLUTRR test3 (needs the V6 test3 runs: greedy + 16 samples per translator, V0 and log-probability scores):
  0.8B alone, 4B alone, C4, C10 (V3 on the greedy pair), N4, N8u, N16u (V3 over sample pools), "trained parts
  only" (code flags, then the translators' own probability L over greedy + 8 samples on every step, no external
  model), rules, and rules-then-N8u (the rules' answer when the solver can answer from their lines, else N8u).
- ProofWriter test (needs p1-translate-1, p1-score-1, p1-baseline-1): rules, translators alone, C4, C10, N4,
  frozen 4B step by step and direct. Per question, broken down by proof depth.

    python experiments/3-translation/analysis/report_numbers.py --clutrr RUN/out/test3 ... --proofwriter P1/out/test \
        --proofwriter SCORE/out/test --pw-baseline cot=BASE/out/baseline-4b/cot-1 ... --output OUT.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_candidates as vc  # noqa: E402
import verify_pw as vp  # noqa: E402
import verify_scaling as vs  # noqa: E402
from slm_decomposition import proofwriter as pw, rulebased as rb, xtasks  # noqa: E402

S8 = {"g"} | {f"s{i}" for i in range(1, 9)}


def clutrr(roots):
    problems = vc.load(roots, "test3")
    v0 = vc.read_v0(roots)
    res = vc.evaluate(problems, "test3", v0, {k: vs.POOLS[k] for k in ("C4", "C10", "N4", "N8u", "N16u")}, {})
    solve = vc.solver("test3")
    genders = rb.gazetteer()

    def ok(p, texts):
        got, _ = solve(texts, p["row"]["question"])
        return got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))
    series, ks, fallback_steps, all_steps, fallback = defaultdict(list), [], 0, 0, 0
    for i, p in enumerate(problems):
        ks.append(p["ref"]["k"])
        series["0.8B translator alone"].append(ok(p, [st["g08"]["text"] for st in p["steps"]]))
        series["4B translator alone"].append(ok(p, [next(c for c in st["cands"] if c["src"] == "g" and c["size"] == "4b")["text"]
                                                   for st in p["steps"]]))
        for c in ("C4", "C10", "N4", "N8u", "N16u"):
            series[c].append(res[c]["correct"][i])
        texts = []
        for st in p["steps"]:
            pool = [c for c in st["cands"] if c["src"] in S8]
            passing = [c for c in pool if not c["flags"]] or pool
            texts.append(max(passing, key=lambda c: (c["L"], c["src"] == "g", c["size"] == "0.8b"))["text"])
        series["Trained parts only (L, 8 samples)"].append(ok(p, texts))
        got, _ = xtasks.clutrr_solve(rb.clutrr_story(p["row"], genders), p["row"]["question"])
        r_ok = got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))
        series["Rules (no ML)"].append(r_ok)
        series["Rules, then N8u fallback"].append(r_ok if got is not None else res["N8u"]["correct"][i])
        all_steps += len(p["steps"])
        fallback += got is None
        fallback_steps += len(p["steps"]) * (got is None)
    K = sorted(set(ks))
    answered = [a for a, p in zip(series["Rules (no ML)"], problems)]
    return {"k": K, "n_per_k": [ks.count(k) for k in K],
            "series": {n: {"all": sum(v) / len(v), "by_k": [sum(x for x, kk in zip(v, ks) if kk == k) / ks.count(k) for k in K]}
                       for n, v in series.items()},
            "rules_answer_share": 1 - fallback / len(problems),
            "rules_accuracy_when_answering": sum(answered) / (len(problems) - fallback),
            "fallback_step_share": fallback_steps / all_steps, "mean_sentences_per_story": all_steps / len(problems)}


def proofwriter(roots, baselines):
    problems = vp.load(roots, "test")
    res = vp.evaluate(problems, vc.read_v0(roots))
    depth = [p["ref"]["depth"][q["id"]] for p in problems for q in p["row"]["questions"]]
    rules = []
    for p in problems:
        got, _ = pw.solve(rb.pw_theory(p["row"]), p["row"]["questions"])
        rules += [got[q["id"]] == p["ref"]["answers"][q["id"]] for q in p["row"]["questions"]]
    series = {"Rules (no ML)": rules, "0.8B translator alone": res["C0"]["correct"], "4B translator alone": res["G4"]["correct"],
              "C4": res["C4"]["correct"], "C10": res["C10"]["correct"], "N4": res["N4"]["correct"]}
    names = {"cot": "Frozen 4B step by step", "direct": "Frozen 4B direct"}
    for name, paths in baselines.items():
        series[names.get(name, name)] = vp.baseline(paths, problems)
    D = sorted(set(depth))
    return {"depth": D, "n_per_depth": [depth.count(d) for d in D],
            "series": {n: {"all": sum(v) / len(v), "by_depth": [sum(x for x, dd in zip(v, depth) if dd == d) / depth.count(d) for d in D]}
                       for n, v in series.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clutrr", action="append", type=Path, default=[], help="CLUTRR test3 folder (repeatable)")
    parser.add_argument("--proofwriter", action="append", type=Path, default=[], help="ProofWriter test folder (repeatable)")
    parser.add_argument("--pw-baseline", action="append", default=[], help="name=scored baseline folder (one per shard)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = {}
    if args.clutrr:
        out["clutrr_test3"] = clutrr(args.clutrr)
    if args.proofwriter:
        bases = {}
        for name, path in (x.split("=", 1) for x in args.pw_baseline):
            bases.setdefault(name, []).append(path)
        out["proofwriter_test"] = proofwriter(args.proofwriter, bases)
    for task, r in out.items():
        print(task, {n: round(s["all"] * 100, 1) for n, s in r["series"].items()})
    if "clutrr_test3" in out:
        c = out["clutrr_test3"]
        print(f"rules answer {c['rules_answer_share'] * 100:.1f}% of stories, {c['rules_accuracy_when_answering'] * 100:.1f}% right "
              f"when they answer; fallback covers {c['fallback_step_share'] * 100:.1f}% of sentences")
    args.output.write_text(json.dumps(out, indent=1))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
