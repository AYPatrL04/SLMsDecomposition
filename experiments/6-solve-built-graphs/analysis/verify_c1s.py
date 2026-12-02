"""Plan Section 45, C1S readout (exploratory): the trained 0.8B step solver with training seeds 17, 2 and 3 (update 800),
all run on one GPU type, on C1-dev's F1/F2 graphs from gold facts and from the 0.8B translator, and on the ladder's
D16-dev (structure supplied). Per seed and k: accuracy, the solver's own loss (code right on the same graph, solver
wrong), and agreement of answers between seeds.

    python experiments/6-solve-built-graphs/analysis/verify_c1s.py --output experiments/6-solve-built-graphs/results/verify_c1s.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition.common import read_json

ROOT = Path(__file__).resolve().parents[3]
PANELS = [f"{d}-{t}-dev" for d in ("D8", "D16", "D32") for t in ("F1", "F2")]
SEEDS = ("17", "2", "3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/v100/c1s-seeds-1/out")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gold, code = {}, {}
    for p in PANELS:
        refs = read_json(ROOT / "data/phase2" / f"{p}.references.json.gz")
        gold.update({k: v["answer"] for k, v in refs.items()})
        d, t, _ = p.split("-")
        code.update({o["id"]: o["T0"]["answer"] for o in
                     read_json(ROOT / "runs/a6000/t1a-sweep-1/out/0.8b" / f"{d.lower()}-{t.lower()}" / "outputs.json")})
    ladder = {k: v["answer"] for k, v in read_json(ROOT / "data/ladder/D16-dev.references.json.gz").items()}
    answers, result = {}, {}
    for s in SEEDS:
        for k in ("step1", "step2"):
            for source in ("gold", "0.8b"):
                rows = [r for p in PANELS for r in read_json(args.run / f"seed{s}-solve" / source / p / "outputs.json")]
                got = {r["id"]: r[k].get("answer") for r in rows}
                answers[(s, k, source)] = got
                right = np.array([got[i] == gold[i] for i in sorted(got)])
                code_right = np.array([True if source == "gold" else code[i] == gold[i] for i in sorted(got)])
                result[f"seed {s} {k} {source}"] = {"n": len(got), "accuracy": float(right.mean()),
                                                    "code": float(code_right.mean()),
                                                    "own_loss": float(np.mean(code_right & ~right))}
            rows = read_json(args.run / f"seed{s}-solve" / "ladder" / "D16-dev" / "outputs.json")
            result[f"seed {s} {k} ladder D16-dev"] = {"n": len(rows), "accuracy": float(np.mean(
                [r[k].get("answer") == ladder[r["id"]] for r in rows]))}
    for k in ("step1", "step2"):
        a = answers[("17", k, "0.8b")]
        result[f"agreement with seed 17, {k}, 0.8b translator"] = {
            s: float(np.mean([answers[(s, k, "0.8b")][i] == a[i] for i in a])) for s in ("2", "3")}
    for key, value in result.items():
        print(key, value)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
