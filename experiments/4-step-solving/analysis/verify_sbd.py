"""Plan Section 39, SBD: the exploratory difficulty probe (trained 0.8B, update 800, on harder ladder dev panels).

Readout per panel and k: question accuracy (overall and by answer sign), node and chain accuracy, where the first
wrong node falls, and AURC of path-min vs final-only confidence for each signal present. Where the same weights were
scored on the A6000 server (B0's stop screens), the share of identical answers is reported. SBD2 (solvers that make
errors, every signal) and SBD3 (the same probes with the trained 2B) are read the same way. Descriptive only.

    python experiments/4-step-solving/analysis/verify_sbd.py --runs runs/v100 --output experiments/4-step-solving/results/verify_sbd.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_sb as v  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

T, U = "runs/a6000/sb-b0-0.8b-T-2/out/0.8b-T/stop", "runs/a6000/sb-b0-0.8b-U-2/out/0.8b-U/stop"
T2 = "runs/a6000/sb-b0-2b-T-2/out/2b-T/stop"
# label -> (run, output folder, reference panel, A6000 outputs of the same weights or None)
PANELS = {
    "D16-dev": ("sbd-anchor-1", "D16-dev", "D16-dev", f"{T}/D16-dev-800/outputs.json"),
    "D16n-dev": ("sbd-anchor-1", "D16n-dev", "D16n-dev", None),
    "D32-dev": ("sbd-d32-1", "D32-dev", "D32-dev", None),
    "U16a-dev": ("sbd-unequal-1", "U16a-dev", "U16a-dev", None),
    "U16b-dev": ("sbd-unequal-1", "U16b-dev", "U16b-dev", None),
    "D32-dev-signals": ("sbd-signals-1", "D32-dev-signals", "D32-dev", None),
    # SBD2: solvers that make errors, every signal, D16-dev
    **{f"ck{c}-D16-dev-step{k}": (f"sbd2-ck{c}-1", f"D16-dev-step{k}", "D16-dev", f"{T}/D16-dev-{c}/outputs.json")
       for c in (100, 300) for k in (1, 2, 4)},
    "full-D16-dev-step1": ("sbd2-full-k1-1", "D16-dev-step1", "D16-dev", f"{U}/D16-dev-final/outputs.json"),
    **{f"full-D16-dev-step{k}": ("sbd2-full-k24-1", f"D16-dev-step{k}", "D16-dev", f"{U}/D16-dev-final/outputs.json") for k in (2, 4)},
    # SBD3: the trained 2B (update 900) on SBD's panels, and its earlier checkpoints with every signal
    "2b-D16-dev": ("sbd3-2b-anchor-1", "D16-dev", "D16-dev", f"{T2}/D16-dev-900/outputs.json"),
    "2b-D16n-dev": ("sbd3-2b-anchor-1", "D16n-dev", "D16n-dev", None),
    "2b-D32-dev": ("sbd3-2b-d32-1", "D32-dev", "D32-dev", None),
    "2b-U16a-dev": ("sbd3-2b-unequal-1", "U16a-dev", "U16a-dev", None),
    "2b-U16b-dev": ("sbd3-2b-unequal-1", "U16b-dev", "U16b-dev", None),
    "2b-D32-dev-signals": ("sbd3-2b-signals-1", "D32-dev-signals", "D32-dev", None),
    **{f"2b-ck100-D16-dev-step{k}": ("sbd3-2b-ck100-1", f"D16-dev-step{k}", "D16-dev", f"{T2}/D16-dev-100/outputs.json")
       for k in (1, 2, 4)},
    "2b-ck600-D16-dev-step4": ("sbd3-2b-ck600-1", "D16-dev-step4", "D16-dev", f"{T2}/D16-dev-600/outputs.json"),
}


def chain_right(result, ref):
    by = {c["name"].casefold(): c for c in ref["children"]}
    return [int(ch["endpoint"] == by[ch["target"].casefold()]["values"][-1]) for ch in result.get("chains") or []]


def readout(rows, refs, arm):
    correct = np.array([int(r[arm].get("answer") is not None and r[arm]["answer"] == refs[r["id"]]["answer"]) for r in rows])
    signs = [refs[r["id"]]["sign"] for r in rows]
    conf, nodes, chains = {}, [], []
    for r in rows:
        c, n, _ = v.score_step(r[arm], refs[r["id"]])
        for s, x in c.items():
            conf.setdefault(s, []).append(x)
        nodes.append(n)
        chains += chain_right(r[arm], refs[r["id"]])
    flat = [n for q in nodes for n in q]
    first = Counter()
    for q, ok in zip(nodes, correct):
        bad = [n for n in q if not n["local"]]
        if not ok and bad:
            first[f"{bad[0]['position'] + 1}/{bad[0]['count']}"] += 1
    out = {"n": len(rows), "accuracy": float(correct.mean()),
           "by_sign": {s: [int(sum(c for c, g in zip(correct, signs) if g == s)), signs.count(s)] for s in ("positive", "zero", "negative")},
           "answered": float(np.mean([r[arm].get("answer") is not None for r in rows])),
           "node_accuracy": float(np.mean([n["gold"] for n in flat])) if flat else None,
           "node_local_accuracy": float(np.mean([n["local"] for n in flat])) if flat else None,
           "chain_accuracy": float(np.mean(chains)) if chains else None,
           "first_wrong_node": dict(first), "aurc": {}}
    for s, values in conf.items():
        if None not in values:
            out["aurc"][s] = v.aurc(correct, np.array(values))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/v100"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {}
    for label, (run, folder, panel, a6000) in PANELS.items():
        path = args.runs / run / "out" / folder / "outputs.json"
        if not path.exists():
            print(f"{label}: missing ({path})")
            continue
        rows, refs = read_json(path), read_json(f"data/ladder/{panel}.references.json.gz")
        arms = [a for a in ("step1", "step2", "step4") if a in rows[0]]
        result[label] = {arm: readout(rows, refs, arm) for arm in arms}
        for arm, r in result[label].items():
            signs = " ".join(f"{s[:3]} {a}/{b}" for s, (a, b) in r["by_sign"].items())
            aurc = " ".join(f"{s} {x:.3f}" for s, x in sorted(r["aurc"].items()))
            print(f"{label:22s} {arm}: acc {r['accuracy'] * 100:5.1f}  ({signs})  nodes {r['node_accuracy'] * 100:5.1f}  "
                  f"chains {r['chain_accuracy'] * 100:5.1f}  AURC {aurc}")
        if a6000 and Path(a6000).exists():
            other = {r["id"]: r for r in read_json(a6000)}
            same = {arm: float(np.mean([r[arm].get("answer") == other[r["id"]][arm].get("answer") for r in rows])) for arm in arms}
            result[label]["same_answer_as_a6000"] = same
            print(f"{'':22s} same answer as the A6000 run: " + " ".join(f"{a} {x * 100:.1f}%" for a, x in same.items()))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
