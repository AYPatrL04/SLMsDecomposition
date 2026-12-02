"""Plan Section 43: B1 on translated graphs, the pre-registered tests HB1-HB5 and the descriptive readouts.
Frozen by SHA-256 (recorded in Section 43) before any fresh-panel output is fetched.

Reads runs/v100/b1-translate-1, b1-review-1 and b1-solve-1, and the references in data/b1-fresh.

    python experiments/8-b1-translated/analysis/verify_b1.py --arm ARM --output experiments/8-b1-translated/results/verify_b1.json

ARM is the review arm adopted under Section 43's rule (base if none). Units are passages (768).
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/5-graph-construction/analysis"))
import graph_g0 as g0  # noqa: E402
import graph_g1 as g1  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402
from slm_decomposition.fuzzy import read_translation  # noqa: E402
from slm_decomposition.retranslate import candidate_key, load_scores  # noqa: E402

PANELS = ["D16-F1-test", "D16-F2-test", "D32-F1-test", "D32-F2-test"]  # --panels overrides, for testing only
SEED, B = 20261201, 10000
NI_MARGIN, POINT_BAR = -0.02, 0.25


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired 0/1 arrays."""
    x, y = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    n = x + y
    if n == 0:
        return {"a_only": x, "b_only": y, "p": 1.0}
    k = min(x, y)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": x, "b_only": y, "p": p}


def aurc(correct, conf):
    return float(g1.risk_curve(conf, 1 - np.asarray(correct, float)).mean())


def step_signals(result):
    if not result.get("chains"):
        return None
    ps = [n["P"] for c in result["chains"] for n in c["nodes"] if n.get("P") is not None]
    merge = result.get("merge") or {}
    if merge.get("P") is not None:
        ps.append(merge["P"])
    return {"P": min(ps) if ps else None, "final": merge.get("P")}


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(ps) - i) * ps[name]))
        out[name] = running
    return out


def load_solver(runs, solver, arm):
    rows = {}
    for p in PANELS:
        for r in read_json(runs / "b1-solve-1/out" / solver / arm / p / "outputs.json"):
            rows[r["id"]] = r["step1"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/v100")
    parser.add_argument("--data", type=Path, default=ROOT / "data/b1-fresh")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--panels", nargs="+", default=PANELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    PANELS[:] = args.panels
    rng = np.random.default_rng(SEED)
    review = args.runs / "b1-review-1/out"
    sent_scores = load_scores(review / "sentence-scores", ["a3-2b", "a3-4b"])
    refs, publics, chosen = {}, {}, {}
    for p in PANELS:
        refs.update(read_json(args.data / f"{p}.references.json.gz"))
        publics.update({x["id"]: dict(x, panel=p) for x in read_json(args.data / f"{p}.inputs.json.gz")})
        for arm in {args.arm, "base"}:
            for r in read_json(review / "arms" / arm / p / "outputs.json"):
                chosen[(arm, r["id"])] = r["T0"]
    ids = sorted(publics)
    solvers = {"0.8b-T": load_solver(args.runs, "0.8b-T", args.arm), "2b-F": load_solver(args.runs, "2b-F", args.arm),
               "4b-T": load_solver(args.runs, "4b-T", args.arm)}
    if args.arm != "base":
        solvers["0.8b-T base"] = load_solver(args.runs, "0.8b-T", "base")
    correct = {name: np.array([int(rows[i].get("answer") is not None and rows[i]["answer"] == refs[i]["answer"])
                               for i in ids]) for name, rows in solvers.items()}

    # P_other of each passage's weakest on-path sentence, and pointing labels, on the adopted arm's graphs
    p_other, point = [], []
    for i in ids:
        out = chosen[(args.arm, i)]
        per_sentence = [read_translation(t) for t in out["sentences"]]
        path = g1.on_path_sentences(per_sentence, out["question"]) or set()
        vals = {}
        for s in sorted(path):
            k = candidate_key(f"{i}#{s}", out["sentences"][s].strip())
            got = [sent_scores[lab].get(k) for lab in ("a3-2b", "a3-4b")]
            if None not in got:
                vals[s] = sum(got) / 2
        p_other.append(min(vals.values()) if vals else -1e12)
        g = g0.passage(publics[i], refs[i], out)
        wrong = {e["sentence"] for e in g["errors"] if e["on_path"]}
        point.append((vals, wrong & set(vals)))
    p_other = np.array(p_other)
    steps = [step_signals(solvers["0.8b-T"][i]) for i in ids]
    low = -1e12
    conf_main = np.array([(s["P"] if s and s["P"] is not None else low) + po for s, po in zip(steps, p_other)])
    conf_final = np.array([s["final"] if s and s["final"] is not None else low for s in steps])

    tests, result = {}, {"arm": args.arm, "n": len(ids)}
    a, f, b4 = correct["0.8b-T"], correct["2b-F"], correct["4b-T"]
    tests["HB1"] = dict(mcnemar(a, f), diff=float(a.mean() - f.mean()))
    idx = rng.integers(0, len(ids), size=(B, len(ids)))
    diffs = (a[idx].mean(1) - b4[idx].mean(1))
    tests["HB2"] = {"diff": float(a.mean() - b4.mean()), "lower_97_5": float(np.quantile(diffs, 0.025)),
                    "p": float(np.mean(diffs <= NI_MARGIN)), "margin": NI_MARGIN}
    d3 = np.array([aurc(a[j], conf_main[j]) - aurc(a[j], conf_final[j]) for j in idx])
    tests["HB3"] = {"aurc_main": aurc(a, conf_main), "aurc_final": aurc(a, conf_final),
                    "diff": float(aurc(a, conf_final) - aurc(a, conf_main)),
                    "upper_97_5": float(np.quantile(d3, 0.975)), "p": float(np.mean(d3 >= 0))}
    cases = [(vals, wrong) for (vals, wrong), ok in zip(point, a) if not ok and wrong]
    hits = np.array([float(min(v, key=v.get) in w) for v, w in cases])
    chance = np.array([len(w) / len(v) for v, w in cases])
    if len(cases):
        j = rng.integers(0, len(cases), size=(B, len(cases)))
        gap = hits[j].mean(1) - chance[j].mean(1)
        tests["HB4"] = {"n": len(cases), "hit": float(hits.mean()), "chance": float(chance.mean()),
                        "diff": float(hits.mean() - chance.mean()), "lower_97_5": float(np.quantile(gap, 0.025)),
                        "p": float(np.mean(gap < POINT_BAR)), "bar": POINT_BAR}
    if args.arm != "base":
        tests["HB5"] = dict(mcnemar(a, correct["0.8b-T base"]), diff=float(a.mean() - correct["0.8b-T base"].mean()))
    p_values = {k: v["p"] for k, v in tests.items() if "p" in v}
    adjusted = holm(p_values)
    for k, v in tests.items():
        if k in adjusted:
            v["p_holm"] = adjusted[k]
            v["holds"] = bool(adjusted[k] < 0.05 and v["diff"] > 0)  # HB2-HB4: p is one-sided, diff > 0 not needed
            if k in ("HB2", "HB4"):
                v["holds"] = bool(adjusted[k] < 0.05)
    result["tests"] = tests

    # descriptive
    code = {arm: np.array([int(chosen[(arm, i)]["answer"] == refs[i]["answer"]) for i in ids]) for arm in {args.arm, "base"}}
    result["accuracy"] = {k: float(v.mean()) for k, v in correct.items()}
    result["code_on_built_graph"] = {k: float(v.mean()) for k, v in code.items()}
    result["by_panel"] = {p: {k: float(np.mean([v[n] for n, i in enumerate(ids) if publics[i]["panel"] == p]))
                              for k, v in correct.items()} for p in PANELS}
    causes = Counter()
    for n, i in enumerate(ids):
        if not a[n]:
            causes["no_chain" if steps[n] is None else "code_wrong_too" if not code[args.arm][n] else "solver_error"] += 1
    result["wrong_by_cause"] = dict(causes)
    curve = g1.ranking(conf_main, 1 - a)
    result["coverage"] = {"P x P_other": curve, "final step": g1.ranking(conf_final, 1 - a)}
    for name in ("2b-F", "4b-T"):
        s2 = [step_signals(solvers[name][i]) for i in ids]
        c2 = np.array([(s["P"] if s and s["P"] is not None else low) + po for s, po in zip(s2, p_other)])
        result["coverage"][f"{name} P x P_other"] = g1.ranking(c2, 1 - correct[name])
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
