"""Plan Section 41, C1-dev readout: the step solver on graphs built by code from translated facts (exploratory,
development panels only; descriptive, no test or decision rule).

Reads every fetched C1 run (runs/a6000/c1-*, runs/v100/c1v-*), the gold answers (data/phase2), the translations and
code's answers on them (t1a-sweep-1), G0's graph labels (recomputed with graph_g0.passage) and, on the F1 and F2
panels, G1's scores (runs/v100/g1-*). For every run, solver arm (k), source and panel, and pooled over panels:
1. accuracy; the share code answers right on the same built graph (T0); the solver's own loss (code right, solver
   wrong) and gain (code wrong, solver right);
2. wrong answers split by cause: no chain built; wrong values on the path; wrong structure; off-path or exact graph
   (the solver's own error);
3. ranking (AURC, accuracy at 50% and 80% coverage, random = error rate) by the weakest step's P (nodes and merge),
   the code check C (any failing step ranked last, then P), the final step alone, the K1-K4 flags (flagged last,
   then P), and on F1/F2 the weakest on-path sentence's P_other and M_other, and P x P_other (sum of logs);
4. pointing among wrong answers on F1/F2 with a wrong on-path sentence: whether the weakest on-path sentence
   under P_other is a wrong one, against chance.

    python experiments/6-solve-built-graphs/analysis/verify_c1.py --output experiments/6-solve-built-graphs/results/verify_c1.json
"""
import argparse
from collections import Counter, defaultdict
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
from slm_decomposition.fuzzy import read_translation, segment  # noqa: E402

PANELS = [f"{d}-{t}-dev" for d in ("D8", "D16", "D32") for t in ("F0", "F1", "F2")]
SIZES = ("0.8b", "2b", "4b")
SIGNALS = ("P", "C", "final", "K", "P_other", "M_other", "PxP_other")


def translations(runs):
    out = {}
    for size in SIZES:
        for panel in PANELS:
            depth, tier, _ = panel.split("-")
            path = runs / size / f"{depth.lower()}-{tier.lower()}" / "outputs.json"
            out[(size, panel)] = {o["id"]: o["T0"] for o in read_json(path)}
    return out


def passage_info(data, trans, scores):
    """(source, panel) -> id -> {gold, code_right, kind, flagged, P_other, M_other, wrong_sentences, weakest}."""
    info = {}
    for panel in PANELS:
        refs = read_json(data / f"{panel}.references.json.gz")
        publics = read_json(data / f"{panel}.inputs.json.gz")
        info[("gold", panel)] = {p["id"]: {"gold": refs[p["id"]]["answer"], "code_right": True, "kind": "none",
                                           "flagged": False} for p in publics}
        for size in SIZES:
            rows = {}
            for p in publics:
                ref, out = refs[p["id"]], trans[(size, panel)][p["id"]]
                g = g0.passage(p, ref, out)
                row = {"gold": ref["answer"], "code_right": out.get("answer") == ref["answer"], "kind": g["kind"],
                       "flagged": g["flagged"]}
                if not panel.endswith("F0-dev") and scores is not None:
                    texts = segment(p["document"])
                    per_sentence = [read_translation(t) for t in out["sentences"]]
                    path = g1.on_path_sentences(per_sentence, out["question"])
                    sig = {}
                    for i in sorted(path or []):
                        s = g1.sentence_signals(size, p["id"], i, {z: trans[(z, panel)][p["id"]]["sentences"][i]
                                                                 for z in SIZES}, scores)
                        if isinstance(s, dict):
                            sig[i] = s
                    wrong = {e["sentence"] for e in g["errors"] if e["on_path"]}
                    if sig:
                        weakest = min(sig, key=lambda i: sig[i]["P_other"])
                        row.update(P_other=sig[weakest]["P_other"], M_other=min(s["M_other"] for s in sig.values()),
                                   weakest=weakest, on_path=sorted(sig), wrong_sentences=sorted(wrong))
                    del texts
                rows[p["id"]] = row
            info[(size, panel)] = rows
    return info


def step_signals(result):
    """P (weakest of nodes and merge), C (all steps pass), final (merge P) for one step-arm result."""
    if not result.get("chains"):
        return None
    ps, cs = [], []
    for chain in result["chains"]:
        for node in chain["nodes"]:
            if node.get("P") is not None:
                ps.append(node["P"])
            cs.append(node.get("C"))
    merge = result.get("merge") or {}
    if merge.get("P") is not None:
        ps.append(merge["P"])
    cs.append(merge.get("C"))
    return {"P": min(ps) if ps else None, "C": all(c == 1 for c in cs if c is not None) and None not in cs,
            "final": merge.get("P")}


def confidence(signal, s, row):
    """Higher = more confident; missing signals rank lowest."""
    low = -1e12
    if signal == "P":
        return s["P"] if s and s["P"] is not None else low
    if signal == "final":
        return s["final"] if s and s["final"] is not None else low
    if signal == "C":
        return (0 if s and s["C"] else -1e6) + (s["P"] if s and s["P"] is not None else low / 1e3)
    if signal == "K":
        return (-1e6 if row["flagged"] else 0) + (s["P"] if s and s["P"] is not None else low / 1e3)
    if signal in ("P_other", "M_other"):
        return row.get(signal, low)
    if signal == "PxP_other":
        if "P_other" not in row or not s or s["P"] is None:
            return low
        return s["P"] + row["P_other"]
    raise ValueError(signal)


def readout(items, with_graph):
    """items: list of (correct, signals, row)."""
    n = len(items)
    correct = np.array([c for c, _, _ in items], float)
    code = np.array([r["code_right"] for _, _, r in items], float)
    out = {"n": n, "accuracy": float(correct.mean()), "code_on_built_graph": float(code.mean()),
           "solver_own_loss": float(np.mean((code == 1) & (correct == 0))),
           "solver_gain": float(np.mean((code == 0) & (correct == 1))),
           "no_chain": float(np.mean([s is None for _, s, _ in items]))}
    causes = Counter()
    for c, s, r in items:
        if not c:
            causes["no_chain" if s is None else r["kind"] if r["kind"] in ("on_path_values", "on_path_structure")
                   else "solver_on_right_path"] += 1
    out["wrong_by_cause"] = dict(causes)
    error = 1 - correct
    if 0 < error.sum() < n:
        sigs = [x for x in SIGNALS if with_graph or x not in ("P_other", "M_other", "PxP_other")]
        out["ranking"] = {x: g1.ranking([confidence(x, s, r) for _, s, r in items], error) for x in sigs}
    if with_graph:
        hits, chance, m = 0, 0.0, 0
        for c, s, r in items:
            if c or not r.get("wrong_sentences") or "weakest" not in r:
                continue
            m += 1
            hits += r["weakest"] in r["wrong_sentences"]
            chance += len(set(r["wrong_sentences"]) & set(r["on_path"])) / len(r["on_path"])
        if m:
            out["pointing_P_other"] = {"n": m, "hit": hits / m, "chance": chance / m}
    return out


def run_folders(runs):
    for gpu in ("a6000", "v100"):
        for run in sorted((runs / gpu).glob("c1*-1")):
            if (run / "FETCHED.json").exists() or (run / "out").exists():
                yield f"{gpu}/{run.name}", run / "out"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/phase2")
    parser.add_argument("--translations", type=Path, default=ROOT / "runs/a6000/t1a-sweep-1/out")
    parser.add_argument("--scores", type=Path, default=ROOT / "runs/v100")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs", help="folder holding a6000/ and v100/ run folders")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    trans = translations(args.translations)
    scores = g1.load_scores(args.scores)
    info = passage_info(args.data, trans, scores if any(scores.values()) else None)
    result = {}
    for label, out in run_folders(args.runs):
        cells = defaultdict(list)
        for source_dir in sorted(p for p in out.iterdir() if p.is_dir() and p.name in ("gold",) + SIZES):
            for panel_dir in sorted(source_dir.iterdir()):
                if not (panel_dir / "outputs.json").exists():
                    continue
                source, panel = source_dir.name, panel_dir.name
                rows = read_json(panel_dir / "outputs.json")
                for arm in sorted(a for a in rows[0] if a.startswith("step")):
                    items = []
                    for row in rows:
                        r = info[(source, panel)][row["id"]]
                        res = row[arm]
                        items.append((int(res.get("answer") is not None and res["answer"] == r["gold"]),
                                      step_signals(res), r))
                    graph = source != "gold" and not panel.endswith("F0-dev")
                    result[f"{label} | {arm} | {source} | {panel}"] = readout(items, graph)
                    cells[(arm, source, "all")] += items
                    cells[(arm, source, "F1+F2" if graph or (source == "gold" and not panel.endswith("F0-dev"))
                           else "F0")] += items
        for (arm, source, scope), items in sorted(cells.items()):
            graph = source != "gold" and scope == "F1+F2"
            result[f"{label} | {arm} | {source} | {scope}"] = readout(items, graph)
    for key, value in result.items():
        if key.endswith(("| all", "| F1+F2")):
            rank = value.get("ranking", {})
            text = " ".join(f"{s} {rank[s]['aurc']:.3f}" for s in rank)
            print(f"{key}: n {value['n']} acc {value['accuracy']:.3f} code {value['code_on_built_graph']:.3f} "
                  f"own-loss {value['solver_own_loss']:.3f} | AURC {text} (random {1 - value['accuracy']:.3f})"
                  + (f" | pointing {value['pointing_P_other']['hit']:.2f} vs {value['pointing_P_other']['chance']:.2f}"
                     if "pointing_P_other" in value else ""))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
