"""Plan Section 38 (MA, pre-registered): MedCalc reliability with the X2-2 translators, Stage A.

Per item, one step per parameter of its calculator. Candidates per step: greedy and seeded samples 1-N of both
translators (0.8B final, 4B update 250). Per candidate:
- right: the value equals the gold value (`xtasks.same_value`; gold None when the gold calculation uses no value);
- flags: `verify.medcalc_flags` (unparseable, not one of the parameter's options, wrong shape): the parameter's
  declared output format, counted as General (plan Section 37, decision 32.9.2);
- S: V0 (public DeBERTa NLI, 400-token windows) on "the note supports <parameter> = <value>" (external model);
- L: exp(mean token log-probability) under the translator that wrote it; Lb = sqrt(L_0.8B x L_4B) (both
  translators, cross-scored); vote: the share of the pool's candidates with the same value (ties broken by Lb).
Choice per step: drop flagged candidates (unless all are flagged), take the highest ranker score; ties go to greedy,
then to the 0.8B. Item confidence = the lowest chosen score over its steps. The answer is right when the reference
calculator's output on the chosen values falls in the gold range (`xtasks.in_range`).

Arms: 0.8B alone and 4B alone (greedy), C4 (greedy pair, L; Section 15's best) and C9 (greedy pair, S*L; Section
16), the pool with each ranker (L, Lb, S*L, S*Lb, vote), MA* = the pool ranker with the best dev accuracy, General
only = the best dev pool ranker without S, and the pool oracle (a right candidate wherever one exists).

Tests on test (Section 38): HM1 MA* vs C4 accuracy (McNemar, two-sided); HM2 MA*'s AURC below C4's (bootstrap over
items, 10,000 replicates, one-sided). Holm over HM1-HM2. Descriptive: risk-coverage at dev thresholds (70% coverage,
95% accuracy), AUROC per signal, ECE, R1 readouts (pointing, one-fix), by category.

    python experiments/3-translation/analysis/verify_ma.py --dir dev=runs/a6000/ma-dev-1/out/dev \
        --dir test=runs/a6000/ma-test-1/out/test --samples 8 --output experiments/3-translation/results/verify_ma_test.json
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_ledger as r0  # noqa: E402
from slm_decomposition import verify, xtasks  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SIZES = ("0.8b", "4b")
REPS, LOWER = 10000, 2.5
RANKERS = ("L", "Lb", "S*L", "S*Lb", "vote")  # order = tie order for the dev choice
GENERAL = ("L", "Lb", "vote")
_NAMES = None


def names():
    global _NAMES
    if _NAMES is None:
        _NAMES = xtasks.training_parameters()
    return _NAMES


def find(roots, rel):
    for r in roots:
        if (r / rel).exists():
            return r / rel
    return None


def read_scores(roots, sub, pattern):
    out = {}
    for r in roots:
        for f in sorted((r / "scores" / sub).glob(pattern)):
            if not f.name.startswith("receipt"):
                out.update(read_json(f))
    return out


def load(split, roots, samples):
    rows = read_json(ROOT / f"data/medcalc/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/medcalc/{split}.references.json.gz")
    folders = ["greedy"] + [f"sample{k}" for k in range(1, samples + 1)]
    outs = {}
    for f in folders:
        for s in SIZES:
            path = find(roots, f"{f}/{s}/outputs.json")
            if path is None:
                raise SystemExit(f"{split}: no {f}/{s}/outputs.json under {[str(r) for r in roots]}")
            outs[(f, s)] = {o["id"]: o for o in read_json(path)}
    v0 = read_scores(roots, "v0", f"units-medcalc-{split}.json")
    lp = {s: read_scores(roots, "logprob", f"likelihood-medcalc-{split}-{s}.json") for s in SIZES}
    missing = {"S": 0, "L": 0, "Lx": 0}
    problems = []
    for row in rows:
        ref = refs[row["id"]]
        steps = []
        for j, name in enumerate(names()[row["calculator_id"]]):
            gold = ref["entities"].get(name)
            prompt = xtasks.medcalc_prompt(row, name)
            cands = []
            for f in folders:
                for s in SIZES:
                    text = outs[(f, s)][row["id"]]["texts"][j]
                    ok, value = xtasks.read_value(text)
                    c = {"src": "g" if f == "greedy" else f"s{f[6:]}", "size": s, "text": text, "ok": ok, "value": value,
                         "right": bool(ok and xtasks.same_value(value, gold)), "flags": verify.medcalc_flags(row, name, text)}
                    if ok:
                        x = v0.get(verify.key(row["note"], verify.medcalc_statement(name, value)))
                        missing["S"] += x is None
                        c["S"] = x if x is not None else 0.0
                    else:
                        c["S"] = 0.0
                    c["Ls"] = {}
                    for t in SIZES:
                        x = lp[t].get(verify.key(t, prompt, text))
                        missing["L" if t == s else "Lx"] += x is None
                        c["Ls"][t] = math.exp(x) if x is not None else 0.0
                    c["L"] = c["Ls"][s]
                    c["Lb"] = math.sqrt(c["Ls"]["0.8b"] * c["Ls"]["4b"])
                    cands.append(c)
            steps.append({"name": name, "gold": gold, "cands": cands})
        problems.append({"id": row["id"], "row": row, "ref": ref, "steps": steps, "category": ref.get("category")})
    return problems, missing


def pool_of(step, pool):
    if pool == "pair":
        return [c for c in step["cands"] if c["src"] == "g"]
    if pool in SIZES:
        return [c for c in step["cands"] if c["src"] == "g" and c["size"] == pool]
    return step["cands"]


def score(c, ranker, cands):
    if ranker == "vote":
        return sum(1 for d in cands if d["ok"] and c["ok"] and xtasks.same_value(d["value"], c["value"])) / len(cands)
    S, L, Lb = c["S"], c["L"], c["Lb"]
    return {"L": L, "Lb": Lb, "S*L": S * L, "S*Lb": S * Lb}[ranker]


def choose(step, pool, ranker):
    cands = pool_of(step, pool)
    passing = [c for c in cands if not c["flags"]] or cands
    scored = [(score(c, ranker, cands), c["Lb"] if ranker == "vote" else 0.0, c["src"] == "g", c["size"] == "0.8b", c)
              for c in passing]
    best = max(scored, key=lambda x: x[:4])
    return best[4], best[0]


def solve(p, texts):
    got, status = xtasks.medcalc_solve(p["row"], names()[p["row"]["calculator_id"]], texts)
    got = list(got) if isinstance(got, tuple) else got
    try:
        return got is not None and xtasks.in_range(got, p["ref"]), status
    except (TypeError, ValueError):
        return False, status


def run(problems, pool, ranker):
    rows = []
    for p in problems:
        chosen = [choose(st, pool, ranker) for st in p["steps"]]
        right, status = solve(p, [c["text"] for c, _ in chosen])
        rows.append({"correct": right, "status": status, "conf": min((s for _, s in chosen), default=1.0),
                     "scores": [s for _, s in chosen], "ok": [c["right"] for c, _ in chosen],
                     "texts": [c["text"] for c, _ in chosen]})
    return rows


def oracle(problems, pool):
    out = []
    for p in problems:
        texts = []
        for st in p["steps"]:
            cands = pool_of(st, pool)
            texts.append(next((c["text"] for c in cands if c["right"]), cands[0]["text"]))
        out.append(solve(p, texts)[0])
    return np.array(out, float)


def arms(problems, samples):
    out = {"0.8B alone": run(problems, "0.8b", "L"), "4B alone": run(problems, "4b", "L"),
           "C4 (pair, L)": run(problems, "pair", "L"), "C9 (pair, S*L)": run(problems, "pair", "S*L")}
    if samples:
        for r in RANKERS:
            out[f"pool, {r}"] = run(problems, "pool", r)
    return out


def arrays(rows):
    return np.array([r["correct"] for r in rows], float), np.array([r["conf"] for r in rows], float)


def mcnemar(a, b):
    b1, c1 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = b1 + c1
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b1, c1) + 1)) / 2 ** n)
    return {"first_only": b1, "second_only": c1, "p": p}


def aurc_reps(correct, conf, idx):
    c, k = correct[idx], conf[idx]
    order = np.argsort(-k, axis=1, kind="stable")
    cs = np.take_along_axis(c, order, axis=1)
    risk = 1 - np.cumsum(cs, axis=1) / np.arange(1, c.shape[1] + 1)
    return risk.mean(axis=1)


def aurc_test(a, b, seed=0):
    """AURC(b) - AURC(a): positive when a is better. One-sided p = share of replicates <= 0."""
    (ac, ak), (bc, bk) = a, b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ac), size=(REPS, len(ac)))
    d = aurc_reps(bc, bk, idx) - aurc_reps(ac, ak, idx)
    return {"difference": r0.aurc(bc, bk) - r0.aurc(ac, ak), "lower_97_5": float(np.percentile(d, LOWER)),
            "p_one_sided": float((d <= 0).mean())}


def auroc(pos, neg):
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.sort(np.asarray(neg))
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def ece(correct, conf, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def readout(dev_rows, test_rows):
    dc, dk = arrays(dev_rows)
    tc, tk = arrays(test_rows)
    t70, t95 = r0.threshold_coverage(dk), r0.threshold_accuracy(dc, dk)
    return {"accuracy": float(tc.mean()), "aurc": r0.aurc(tc, tk), "at70": r0.at(tc, tk, t70), "at95": r0.at(tc, tk, t95),
            "t70": float(t70), "t95": None if t95 is None else float(t95), "ece": ece(tc, tk)}


def r1(problems, rows):
    """Wrong answers: does the lowest-scored step hold a wrong value (top-1, against chance), and does replacing
    that one value with the gold value make the answer right?"""
    top1, chance, fixed = [], [], []
    for p, r in zip(problems, rows):
        if r["correct"] or not r["scores"]:
            continue
        j = min(range(len(r["scores"])), key=lambda i: (r["scores"][i], i))
        top1.append(not r["ok"][j])
        chance.append(1 - sum(r["ok"]) / len(r["ok"]))
        texts = list(r["texts"])
        texts[j] = json.dumps(p["steps"][j]["gold"])
        fixed.append(solve(p, texts)[0])
    return {"wrong": len(top1), "top1": float(np.mean(top1)) if top1 else None,
            "chance": float(np.mean(chance)) if chance else None, "one_fix": float(np.mean(fixed)) if fixed else None,
            "any_wrong_step": float(np.mean([c > 0 for c in chance])) if chance else None}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def analyse(split_problems, samples, test_split):
    dev = split_problems["dev"]
    dev_arms = arms(dev, samples)
    out = {"samples": samples, "dev_accuracy": {k: float(arrays(v)[0].mean()) for k, v in dev_arms.items()}}
    if samples:
        best = max(RANKERS, key=lambda r: (out["dev_accuracy"][f"pool, {r}"], -RANKERS.index(r)))
        gen = max(GENERAL, key=lambda r: (out["dev_accuracy"][f"pool, {r}"], -GENERAL.index(r)))
        out["chosen_on_dev"] = {"MA*": best, "General only": gen}
        dev_arms["MA*"], dev_arms["General only"] = dev_arms[f"pool, {best}"], dev_arms[f"pool, {gen}"]
    out["dev_pool_oracle"] = float(oracle(dev, "pool" if samples else "pair").mean())
    if test_split is None:
        return out
    test = split_problems[test_split]
    test_arms = arms(test, samples)
    if samples:
        test_arms["MA*"], test_arms["General only"] = test_arms[f"pool, {best}"], test_arms[f"pool, {gen}"]
    out["split"] = test_split
    out["items"] = len(test)
    out["arms"] = {k: readout(dev_arms[k], v) for k, v in test_arms.items()}
    out["oracle"] = {"pair": float(oracle(test, "pair").mean())}
    if samples:
        out["oracle"]["pool"] = float(oracle(test, "pool").mean())
        a, c4 = arrays(test_arms["MA*"]), arrays(test_arms["C4 (pair, L)"])
        hm1 = mcnemar(a[0], c4[0])
        hm2 = aurc_test(a, c4)
        h = holm([hm1["p"], hm2["p_one_sided"]])
        hm1.update(p_holm=h[0], holds=bool(h[0] < 0.05 and hm1["first_only"] > hm1["second_only"]))
        hm2.update(p_holm=h[1], holds=bool(h[1] < 0.05 and hm2["lower_97_5"] > 0))
        out["tests"] = {"HM1: MA* vs C4, accuracy": hm1, "HM2: MA* vs C4, AURC": hm2}
        g = arrays(test_arms["General only"])
        out["secondary"] = {"General only vs C4, accuracy": mcnemar(g[0], c4[0]),
                            "MA* vs General only, accuracy": mcnemar(a[0], g[0]),
                            "MA* vs 4B alone, accuracy": mcnemar(a[0], arrays(test_arms["4B alone"])[0])}
        out["r1"] = {k: r1(test, test_arms[k]) for k in ("MA*", "General only", "C4 (pair, L)")}
        by = {}
        for p, r in zip(test, test_arms["MA*"]):
            by.setdefault(p["category"], []).append(r["correct"])
        by_c4 = {}
        for p, r in zip(test, test_arms["C4 (pair, L)"]):
            by_c4.setdefault(p["category"], []).append(r["correct"])
        out["by_category"] = {k: {"n": len(v), "MA*": float(np.mean(v)), "C4": float(np.mean(by_c4[k]))}
                              for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))}
        cands = [c for p in test for st in p["steps"] for c in st["cands"]]
        out["auroc"] = {s: auroc([c[s] for c in cands if c["right"]], [c[s] for c in cands if not c["right"]])
                        for s in ("S", "L", "Lb")}
        steps = [st for p in test for st in p["steps"]]
        out["steps"] = {"n": len(steps), "pair_has_right": float(np.mean([any(c["right"] for c in pool_of(st, "pair")) for st in steps])),
                        "pool_has_right": float(np.mean([any(c["right"] for c in st["cands"]) for st in steps]))}
    return out


def show(r):
    print(f"==== dev accuracy (samples {r['samples']}): " + "  ".join(f"{k} {v * 100:.1f}" for k, v in r["dev_accuracy"].items()))
    print(f"  dev pool oracle {r['dev_pool_oracle'] * 100:.1f}")
    if "chosen_on_dev" in r:
        print(f"  chosen on dev: {r['chosen_on_dev']}")
    if "arms" not in r:
        return
    print(f"==== {r['split']}: {r['items']} items; oracle {json.dumps(r['oracle'])}")
    for k, v in r["arms"].items():
        a70, a95 = v["at70"], v["at95"]
        f = lambda x: "-" if x is None else f"{x * 100:.1f}"  # noqa: E731
        print(f"  {k:18s} acc {v['accuracy'] * 100:5.1f}  AURC {v['aurc']:.3f}  @70 {f(a70['coverage'])}/{f(a70['accuracy'])}"
              f"  @95 {f(a95['coverage'])}/{f(a95['accuracy'])}  ECE {v['ece']:.3f}")
    for k, v in r.get("tests", {}).items():
        print(f"  {k}: {json.dumps(v)}")
    for k, v in r.get("secondary", {}).items():
        print(f"  {k}: {json.dumps(v)}")
    for k in ("r1", "auroc", "steps", "by_category"):
        if k in r:
            print(f"  {k}: {json.dumps(r[k])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", default=[], help="split=FOLDER holding <folder>/<size>/outputs.json and scores/")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--split", default="test", help="the split tested ('none' for dev only)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    roots = {}
    for d in args.dir:
        split, folder = d.split("=", 1)
        roots.setdefault(split, []).append(Path(folder))
    test_split = None if args.split == "none" else args.split
    split_problems, missing = {}, {}
    for split in ["dev"] + ([test_split] if test_split else []):
        split_problems[split], missing[split] = load(split, roots[split], args.samples)
    r = analyse(split_problems, args.samples, test_split)
    r["missing_scores"] = missing
    print(f"missing scores: {missing}")
    show(r)
    args.output.write_text(json.dumps(r, indent=1) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
