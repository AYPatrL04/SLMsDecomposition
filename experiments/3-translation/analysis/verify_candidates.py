"""Plan Sections 18-19 analysis (CLUTRR): V3 choosing among more candidates, and among feedback re-translations.

Layout of one study (one server; never mixed): STUDY/<split>/{greedy,sample1..sample4,feedback}/<size>/outputs.json,
STUDY/<split>/scores/{v0,logprob}/ (all candidates). Step score = S x K x L as in V3 (verify_v3.py), with K computed
over the candidates of the pool in use.

Conditions (left-to-right solver as in Section 16; CLUTRR's release uses the any-order solver with its full rules):
  C4, C10        the two greedy candidates (V3 replicated on this server's hardware)
  N1, N2, N4     greedy + 1, 2, 4 samples of each translator; pool used only on *open* steps
  N4u            N4's pool on every step (no gate)
  R1             greedy + feedback re-translations (open steps only, by construction)
  R2             greedy + sample 1 + feedback
  O2, O4, OR2    oracles of the greedy pair, of N4's pool and of R2's pool
A step is open when the greedy pair disagree or the text V3 keeps (0.8B's) has a problem: a code flag, S < 0.5 or
K < 1 (candidates.problems). Closed steps keep the 0.8B greedy text in every condition.

    python experiments/3-translation/analysis/verify_candidates.py --dir dev=runs/v100/v4-dev-1/out/dev \
        --dir test2=runs/v100/v4-test2-1/out/test2 --dev dev --splits test2 --output OUT.json
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
from slm_decomposition import candidates as cand, verify, xtasks  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

SIZES = ("0.8b", "4b")
POOLS = {"C4": ["g"], "C10": ["g"], "N1": ["g", "s1"], "N2": ["g", "s1", "s2"], "N4": ["g", "s1", "s2", "s3", "s4"],
         "N4u": ["g", "s1", "s2", "s3", "s4"], "R1": ["g", "fb"], "R2": ["g", "s1", "fb"]}
ORACLES = {"O2": ["g"], "O4": ["g", "s1", "s2", "s3", "s4"], "OR2": ["g", "s1", "fb"]}
SOURCES = {"g": "greedy", **{f"s{k}": f"sample{k}" for k in range(1, 17)}, "fb": "feedback"}
STOP = ["C4", "C10", "N4", "R1", "R2"]


def solver(split):
    if split.startswith("release"):
        return lambda texts, q: xtasks.clutrr_solve_any_order(texts, q, xtasks.RELEASE_RULES)
    return xtasks.clutrr_solve


def roots_of(root):
    """One study's folders for a split: a folder, or several (runs of the same study on one server)."""
    return [Path(r) for r in root] if isinstance(root, (list, tuple)) else [Path(root)]


def read_v0(root):
    v0 = {}
    for r in roots_of(root):
        for f in (r / "scores" / "v0").glob("units-*.json"):
            v0.update(read_json(f))
    return v0


def load(root, split):
    roots = roots_of(root)
    rows = read_json(va.ROOT / f"data/clutrr/{split}.inputs.json.gz")
    refs = read_json(va.ROOT / f"data/clutrr/{split}.references.json.gz")
    outs = {}
    for src, folder in SOURCES.items():
        for size in SIZES:
            f = next((r / folder / size / "outputs.json" for r in roots if (r / folder / size / "outputs.json").exists()), None)
            if f:
                outs[(src, size)] = {o["id"]: o["texts"] for o in read_json(f)}
    v0, lp = read_v0(roots), {}
    for size in SIZES:
        for r in roots:
            for f in (r / "scores" / "logprob").glob(f"likelihood-*-{size}.json"):
                lp.setdefault(size, {}).update(read_json(f))
    problems = []
    for row in rows:
        ref = refs[row["id"]]
        _, gold = xtasks.clutrr_gold(row["document"], ref)
        world = [line for lines in gold for line in lines]
        pieces = verify.clutrr_steps(row)
        sentences = [s for s, _ in pieces]
        greedy = {s: outs[("g", s)][row["id"]] for s in SIZES}
        steps = []
        for i, ((sentence, premise), g) in enumerate(zip(pieces, gold)):
            prompt = xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], sentence)
            cands = []
            for (src, size), table in outs.items():
                texts = table.get(row["id"])
                if texts is None or texts[i] is None:
                    continue
                text = texts[i]
                story_texts = list(greedy[size])
                story_texts[i] = text
                flags = verify.clutrr_flags(text, sentence, premise, ref["people"])
                if i in verify.clutrr_story_flags(story_texts):
                    flags.append("story")
                statements = verify.clutrr_statements(text)
                if statements is None:
                    S = 0.0
                elif not statements:
                    S = 1.0
                else:
                    found = [v0.get(verify.key(premise, st)) for st in statements]
                    S = min(found) if all(x is not None for x in found) else 0.0
                x = lp.get(size, {}).get(verify.key(size, prompt, text))
                cands.append({"src": src, "size": size, "text": text, "flags": flags, "S": S,
                              "L": math.exp(x) if x is not None else 0.0,
                              "right": xtasks.relations_correct(text, g, world)})
            g08 = next(c for c in cands if c["src"] == "g" and c["size"] == "0.8b")
            g4 = next(c for c in cands if c["src"] == "g" and c["size"] == "4b")
            agree = cand.equivalent(g08["text"], g4["text"])
            K_pair = verify.completeness(g08["text"], [g08["text"], g4["text"]], premise, v0)
            open_ = (not agree) or bool(g08["flags"]) or g08["S"] < verify.SUPPORTED or K_pair < 1.0
            steps.append({"premise": premise, "cands": cands, "agree": agree, "open": open_, "g08": g08})
        problems.append({"id": row["id"], "row": row, "ref": ref, "steps": steps})
    return problems


def pool_of(step, sources):
    return [c for c in step["cands"] if c["src"] in sources]


def pick(step, cond, v0, pools=POOLS):
    """(chosen candidate, its step score) for one step. A condition ending in 'u' uses its pool on every step."""
    g08 = step["g08"]
    pool = pool_of(step, pools[cond])
    texts = [c["text"] for c in pool]

    def score(c):
        K = verify.completeness(c["text"], texts, step["premise"], v0)
        return c["S"] * K * c["L"]
    if cond in ("C4", "C10"):
        if step["agree"]:
            return g08, score(g08) if cond == "C10" else g08["L"]
        passing = [c for c in pool if not c["flags"]] or pool
        if cond == "C4":
            c = max(passing, key=lambda c: (c["L"], c["size"] == "0.8b"))
            return c, c["L"]
        best = max(passing, key=lambda c: (score(c), c["size"] == "0.8b"))
        return best, score(best)
    if not cond.endswith("u") and not step["open"]:
        return g08, score(g08)
    passing = [c for c in pool if not c["flags"]] or pool
    best = max(passing, key=lambda c: (score(c), c["src"] == "g", c["size"] == "0.8b"))
    return best, score(best)


def evaluate(problems, split, v0, pools=POOLS, oracles=ORACLES):
    solve = solver(split)
    out = {}
    for cond in pools:
        correct, conf = [], []
        for p in problems:
            chosen = [pick(st, cond, v0, pools) for st in p["steps"]]
            got, _ = solve([c["text"] for c, _ in chosen], p["row"]["question"])
            correct.append(got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"])))
            conf.append(min((s for _, s in chosen), default=1.0))
        out[cond] = {"correct": correct, "conf": conf, "accuracy": sum(correct) / len(correct)}
    for name, sources in oracles.items():
        correct = []
        for p in problems:
            texts = []
            for st in p["steps"]:
                right = [c for c in pool_of(st, sources) if c["right"]]
                texts.append((right[0] if right else st["g08"])["text"])
            got, _ = solve(texts, p["row"]["question"])
            correct.append(got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"])))
        out[name] = {"correct": correct, "accuracy": sum(correct) / len(correct)}
    return out


def stats(problems):
    steps = [st for p in problems for st in p["steps"]]
    opened = [st for st in steps if st["open"]]
    fb = sum(1 for st in steps for c in st["cands"] if c["src"] == "fb")
    return {"stories": len(problems), "steps": len(steps), "open_steps": len(opened), "feedback_candidates": fb,
            "both_greedy_wrong": sum(1 for st in steps if not any(c["right"] for c in st["cands"] if c["src"] == "g"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, help="Folder holding one subfolder per split")
    parser.add_argument("--dir", action="append", default=[],
                        help="split=folder, for splits in separate runs (repeat a split for a study spread over several runs)")
    parser.add_argument("--dev", default="dev")
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    roots = {}
    for split, path in (x.split("=", 1) for x in args.dir):
        roots.setdefault(split, []).append(Path(path))
    report = {}
    thresholds = {}
    for split in [args.dev] + args.splits:
        root = roots.get(split) or args.study / split
        problems = load(root, split)
        v0 = read_v0(root)
        res = evaluate(problems, split, v0)
        r = {"stats": stats(problems), "accuracy": {c: d["accuracy"] for c, d in res.items()}}
        if split == args.dev:
            thresholds = {c: {str(cov): va.threshold_for(res[c]["conf"], cov) for cov in va.COVERAGES} for c in STOP}
        else:
            r["tests"] = {
                "H4: N4 vs C10": va.mcnemar(res["N4"]["correct"], res["C10"]["correct"]),
                "H5: R1 vs N1 (feedback vs resampling, matched)": va.mcnemar(res["R1"]["correct"], res["N1"]["correct"]),
                "R2 vs N4": va.mcnemar(res["R2"]["correct"], res["N4"]["correct"]),
                "N4u vs N4 (gate)": va.mcnemar(res["N4u"]["correct"], res["N4"]["correct"]),
                "H1 replicated: C10 vs C4": va.mcnemar(res["C10"]["correct"], res["C4"]["correct"])}
        r["early_stopping"] = {}
        for c in STOP:
            e = {"aurc": va.aurc(res[c]["conf"], res[c]["correct"]),
                 "targets": {cov: va.selective(res[c]["conf"], res[c]["correct"], thresholds[c][cov]) for cov in thresholds[c]}}
            if split != args.dev and c != "C10":
                e["ci95_vs_C10_at_0.7"] = va.bootstrap_diff(res[c]["conf"], res[c]["correct"], res["C10"]["conf"],
                                                             res["C10"]["correct"], thresholds[c]["0.7"], thresholds["C10"]["0.7"])
            r["early_stopping"][c] = e
        report[split] = r
        show(split, r)
    out = args.output or va.ROOT / "experiments/verify_candidates.json"
    out.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {out}")


def show(split, r):
    print(f"\n==== {split}: {r['stats']}")
    print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
    for name, t in r.get("tests", {}).items():
        print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    for c, e in r["early_stopping"].items():
        tg = "  ".join(f"{cov}: {d['answered'] * 100:.0f}%/{va._pct(d['accuracy_answered'])}" for cov, d in e["targets"].items())
        ci = e.get("ci95_vs_C10_at_0.7")
        print(f"  stop[{c:4s}] AURC {e['aurc']:.3f}  {tg}" + (f"  CI95 vs C10 @0.7 {[round(x * 100, 1) for x in ci]}" if ci else ""))


if __name__ == "__main__":
    main()
