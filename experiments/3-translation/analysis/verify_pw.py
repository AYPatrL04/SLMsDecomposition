"""Plan Section 22 analysis (ProofWriter NatLang, P1): the CLUTRR recipe on a second task, V3 and V4 unchanged.

One study = one server (V100 cluster). Candidates: each translator's greedy text and 4 seeded samples (run p1-translate-1);
V0 and translator log-probabilities from the scoring run (p1-score-1); frozen 4B baselines (direct, CoT) per question.
Step score S x K x L as in V3, with ProofWriter's code flags (verify.pw_flags) and K over canonical lines
(verify.pw_completeness). Answers are per question; a theory's confidence is its lowest chosen step score.

Conditions: C0 (0.8B greedy alone), G4 (4B greedy alone), C4 (pair, higher L), C10 (V3 on the pair), N4 (V4: greedy +
4 samples per translator on open steps), N4u (every step); oracles O2 (pair) and O4 (N4's pool).
Tests on test (frozen before any ProofWriter translation exists): H1-P C10 > C4; H4-P N4 > C10; secondary: C10 and N4
vs the frozen 4B CoT and direct baselines, C0 vs G4, N4u vs N4; early stopping (AURC, dev-chosen thresholds, CI95 of
C10 and N4 vs C4 at 70%). McNemar on questions; the theory-level (all questions right) McNemar is reported beside it.

    python experiments/3-translation/analysis/verify_pw.py --dir dev=P1/out/dev --dir dev=SCORE/out/dev --dir test=P1/out/test \
        --dir test=SCORE/out/test --baseline cot=BASE/out/test/cot-1 ... --output OUT.json
"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
from slm_decomposition import proofwriter as pw, verify  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

SIZES = ("0.8b", "4b")
SOURCES = {"g": "greedy", "s1": "sample1", "s2": "sample2", "s3": "sample3", "s4": "sample4"}
POOLS = {"C0": ["g"], "G4": ["g"], "C4": ["g"], "C10": ["g"], "N4": list(SOURCES), "N4u": list(SOURCES)}
ORACLES = {"O2": ["g"], "O4": list(SOURCES)}
STOP = ["C4", "C10", "N4"]


def load(roots, split):
    roots = vc.roots_of(roots)
    rows = read_json(va.ROOT / f"data/proofwriter/{split}.inputs.json.gz")
    refs = read_json(va.ROOT / f"data/proofwriter/{split}.references.json.gz")
    outs = {}
    for src, folder in SOURCES.items():
        for size in SIZES:
            f = next((r / folder / size / "outputs.json" for r in roots if (r / folder / size / "outputs.json").exists()), None)
            if f:
                outs[(src, size)] = {o["id"]: o["texts"] for o in read_json(f)}
    v0, lp = vc.read_v0(roots), {}
    for size in SIZES:
        for r in roots:
            for f in (r / "scores" / "logprob").glob(f"likelihood-*-{size}.json"):
                lp.setdefault(size, {}).update(read_json(f))
    problems = []
    for row in rows:
        ref = refs[row["id"]]
        steps = []
        for i, ((sentence, premise), p, gold) in enumerate(zip(verify.pw_steps(row), pw.prompts(row), ref["gold"])):
            cands = []
            for (src, size), table in outs.items():
                text = table[row["id"]][i]
                statements = pw.statements(text)
                if statements is None:
                    S = 0.0
                elif not statements:
                    S = 1.0
                else:
                    found = [v0.get(verify.key(premise, st)) for st in statements]
                    S = min(found) if all(x is not None for x in found) else 0.0
                x = lp.get(size, {}).get(verify.key(size, p, text))
                cands.append({"src": src, "size": size, "text": text, "flags": verify.pw_flags(text, sentence, premise),
                              "S": S, "L": math.exp(x) if x is not None else 0.0, "right": pw.lines_correct(text, gold)})
            g08 = next(c for c in cands if c["src"] == "g" and c["size"] == "0.8b")
            g4 = next(c for c in cands if c["src"] == "g" and c["size"] == "4b")
            read08, read4 = pw.read_lines(g08["text"]), pw.read_lines(g4["text"])
            agree = read08 is not None and read08 == read4
            K_pair = verify.pw_completeness(g08["text"], [g08["text"], g4["text"]], premise, v0)
            open_ = (not agree) or bool(g08["flags"]) or g08["S"] < verify.SUPPORTED or K_pair < 1.0
            steps.append({"premise": premise, "cands": cands, "agree": agree, "open": open_, "g08": g08, "g4": g4})
        problems.append({"id": row["id"], "row": row, "ref": ref, "steps": steps})
    return problems


def pick(step, cond, v0):
    pool = [c for c in step["cands"] if c["src"] in POOLS[cond]]
    texts = [c["text"] for c in pool]

    def score(c):
        return c["S"] * verify.pw_completeness(c["text"], texts, step["premise"], v0) * c["L"]
    if cond in ("C0", "G4"):
        c = step["g08"] if cond == "C0" else step["g4"]
        return c, score(c)
    if cond in ("C4", "C10"):
        if step["agree"]:
            return step["g08"], score(step["g08"]) if cond == "C10" else step["g08"]["L"]
        passing = [c for c in pool if not c["flags"]] or pool
        if cond == "C4":
            c = max(passing, key=lambda c: (c["L"], c["size"] == "0.8b"))
            return c, c["L"]
        best = max(passing, key=lambda c: (score(c), c["size"] == "0.8b"))
        return best, score(best)
    if cond == "N4" and not step["open"]:
        return step["g08"], score(step["g08"])
    passing = [c for c in pool if not c["flags"]] or pool
    best = max(passing, key=lambda c: (score(c), c["src"] == "g", c["size"] == "0.8b"))
    return best, score(best)


def answers(problem, texts):
    got, _ = pw.solve(texts, problem["row"]["questions"])
    return [got[q["id"]] == problem["ref"]["answers"][q["id"]] for q in problem["row"]["questions"]]


def evaluate(problems, v0):
    out = {}
    for cond in POOLS:
        correct, conf, theory = [], [], []
        for p in problems:
            chosen = [pick(st, cond, v0) for st in p["steps"]]
            marks = answers(p, [c["text"] for c, _ in chosen])
            correct += marks
            conf += [min((s for _, s in chosen), default=1.0)] * len(marks)
            theory.append(all(marks))
        out[cond] = {"correct": correct, "conf": conf, "theory": theory, "accuracy": sum(correct) / len(correct)}
    for name, sources in ORACLES.items():
        correct, theory = [], []
        for p in problems:
            texts = []
            for st in p["steps"]:
                right = [c for c in st["cands"] if c["src"] in sources and c["right"]]
                texts.append((right[0] if right else st["g08"])["text"])
            marks = answers(p, texts)
            correct += marks
            theory.append(all(marks))
        out[name] = {"correct": correct, "theory": theory, "accuracy": sum(correct) / len(correct)}
    return out


def baseline(paths, problems):
    """Per-question correctness of a frozen baseline (shards merged), in the analysis order."""
    got = {}
    for path in paths:
        got.update({i["id"]: i["correct"] for i in read_json(Path(path) / "scores.json")["items"]})
    return [got[f"{p['id']}/{q['id']}"] for p in problems for q in p["row"]["questions"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder (repeatable per split)")
    parser.add_argument("--baseline", action="append", default=[], help="name=scored run folder (one per shard)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {}
    for split, path in (x.split("=", 1) for x in args.dir):
        roots.setdefault(split, []).append(Path(path))
    bases = {}
    for name, path in (x.split("=", 1) for x in args.baseline):
        bases.setdefault(name, []).append(path)
    report, thresholds = {}, {}
    for split in ("dev", "test"):
        problems = load(roots[split], split)
        v0 = vc.read_v0(roots[split])
        res = evaluate(problems, v0)
        steps = [st for p in problems for st in p["steps"]]
        r = {"stats": {"theories": len(problems), "questions": len(res["C10"]["correct"]), "steps": len(steps),
                       "open_steps": sum(st["open"] for st in steps),
                       "steps_right": {s: sum(st[k]["right"] for st in steps) / len(steps) for s, k in (("0.8b", "g08"), ("4b", "g4"))}},
             "accuracy": {c: d["accuracy"] for c, d in res.items()},
             "theory_accuracy": {c: sum(d["theory"]) / len(d["theory"]) for c, d in res.items()}}
        if split == "dev":
            thresholds = {c: {str(cov): va.threshold_for(res[c]["conf"], cov) for cov in va.COVERAGES} for c in STOP}
        else:
            t = {"H1-P: C10 vs C4": va.mcnemar(res["C10"]["correct"], res["C4"]["correct"]),
                 "H4-P: N4 vs C10": va.mcnemar(res["N4"]["correct"], res["C10"]["correct"]),
                 "C0 vs G4": va.mcnemar(res["C0"]["correct"], res["G4"]["correct"]),
                 "N4u vs N4 (gate)": va.mcnemar(res["N4u"]["correct"], res["N4"]["correct"]),
                 "theory level: C10 vs C4": va.mcnemar(res["C10"]["theory"], res["C4"]["theory"]),
                 "theory level: N4 vs C10": va.mcnemar(res["N4"]["theory"], res["C10"]["theory"])}
            for name, paths in bases.items():
                b = baseline(paths, problems)
                r["accuracy"][f"frozen 4B {name}"] = sum(b) / len(b)
                for c in ("C10", "N4"):
                    t[f"{c} vs frozen 4B {name}"] = va.mcnemar(res[c]["correct"], b)
            r["tests"] = t
        r["early_stopping"] = {}
        for c in STOP:
            e = {"aurc": va.aurc(res[c]["conf"], res[c]["correct"]),
                 "targets": {cov: va.selective(res[c]["conf"], res[c]["correct"], thresholds[c][cov]) for cov in thresholds[c]}}
            if split != "dev" and c != "C4":
                e["ci95_vs_C4_at_0.7"] = va.bootstrap_diff(res[c]["conf"], res[c]["correct"], res["C4"]["conf"],
                                                            res["C4"]["correct"], thresholds[c]["0.7"], thresholds["C4"]["0.7"])
            r["early_stopping"][c] = e
        report[split] = r
        show(split, r)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def show(split, r):
    print(f"\n==== {split}: {r['stats']}")
    print("  accuracy (questions): " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
    print("  all questions of a theory right: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["theory_accuracy"].items()))
    for name, t in r.get("tests", {}).items():
        print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    for c, e in r["early_stopping"].items():
        tg = "  ".join(f"{cov}: {d['answered'] * 100:.0f}%/{va._pct(d['accuracy_answered'])}" for cov, d in e["targets"].items())
        ci = e.get("ci95_vs_C4_at_0.7")
        print(f"  stop[{c:4s}] AURC {e['aurc']:.3f}  {tg}" + (f"  CI95 vs C4 @0.7 {[round(x * 100, 1) for x in ci]}" if ci else ""))


if __name__ == "__main__":
    main()
