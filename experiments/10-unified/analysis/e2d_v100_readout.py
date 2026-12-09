"""E2-d on the V100 (December 7, development only, CPU, saved outputs).

`e2d-v100-eval-1` scored E2-d's two selected translators (seeds 17 and 2), each with its own solver and the other seed
as cross-scoring peer, on the five development panels of the frozen 4B at 8,192 tokens (inputs checked identical to
the A6000 E2-d panels). It answers three questions before the E10 freeze:

  platform   does E2-d score the same on the V100 as on the A6000 (paired per question, per seed)?
  4B         E2-d against the frozen 4B CoT at 8,192 tokens, now on one GPU type (MathGAP is the claim at stake)
  scores     gate AUROC and AURC of the token-probability scores on the V100 (E10 thresholds come from these),
             against the first version's V100 run (ProofWriter with the all-theory rule)

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2d_v100_readout.py \
        --output experiments/10-unified/results/e2d_v100_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json

V100 = Path("runs/v100/e2d-v100-eval-1/out")
A6000 = {"seed17": Path("runs/a6000/e2-polarity-s17-1/out"), "seed2": Path("runs/a6000/e2-polarity-s2-1/out")}
U1 = Path("runs/v100/u1-v100-eval-1/out")
B2 = Path("runs/v100/e4-frozen-4b-cot8k-spliced")
TASKS = ("quantity", "kinship", "rules", "calculator", "hops")
SCORES = ("final", "own", "cross")


def paired(rows, other):
    delta = [int(r["right"]) - int(other[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = V100 / "panels"
    inputs, refs = panels / "inputs.json.gz", panels / "references.json.gz"
    for folder in (*A6000.values(), U1):
        if sha256(folder / "panels" / "inputs.json.gz") != sha256(inputs):
            raise ValueError(f"{folder}: different panels")
    load = lambda folder, all_theory=False: {r["id"]: r for r in metrics.load_run(folder, inputs, refs, all_theory)[1]}
    runs = {"V100 seed17": load(V100 / "full"), "V100 seed2": load(V100 / "full-s2"),
            "A6000 seed17": load(A6000["seed17"] / "final"), "A6000 seed2": load(A6000["seed2"] / "final"),
            "first version V100": load(U1 / "hybrid"), "4B CoT 8,192": load(B2)}
    gated = {"V100 seed17": load(V100 / "full", True), "V100 seed2": load(V100 / "full-s2", True),
             "first version V100": load(U1 / "hybrid", True)}
    answers = {k: {r["id"]: r["answer"] for r in read_json(f / "outputs.json")}
               for k, f in (("V100 seed17", V100 / "full"), ("V100 seed2", V100 / "full-s2"),
                            ("A6000 seed17", A6000["seed17"] / "final"), ("A6000 seed2", A6000["seed2"] / "final"))}
    report = {"tasks": {}}
    for task in TASKS:
        rows = {k: [r for r in v.values() if r["task"] == task] for k, v in runs.items()}
        ids = [r["id"] for r in rows["V100 seed17"]]
        out = {"n": len(ids),
               "accuracy": {k: float(np.mean([r["right"] for r in v])) for k, v in rows.items()},
               "seconds_per_question": {k: float(np.mean([r["cost"].get("batch_seconds_share", 0) for r in v]))
                                        for k, v in rows.items() if k.startswith(("V100", "first", "4B"))}}
        for seed in ("seed17", "seed2"):
            v, a = f"V100 {seed}", f"A6000 {seed}"
            out[f"{seed}: V100 minus A6000"] = dict(
                paired(rows[v], runs[a]),
                same_answer=float(np.mean([answers[v][i] == answers[a][i] for i in ids])))
            out[f"{seed}: V100 minus 4B"] = paired(rows[v], runs["4B CoT 8,192"])
            out[f"{seed}: V100 minus first version"] = paired(rows[v], runs["first version V100"])
        mean = [(int(runs["V100 seed17"][i]["right"]) + int(runs["V100 seed2"][i]["right"])) / 2
                - int(runs["4B CoT 8,192"][i]["right"]) for i in ids]
        out["two-seed mean minus 4B"] = {"difference": float(np.mean(mean)),
                                         "ci95": metrics.clustered_interval(rows["V100 seed17"], mean)}
        out["gate"] = {}
        for name, run in gated.items():
            sel = [r for r in run.values() if r["task"] == task]
            out["gate"][name] = {m: {"auroc": metrics.auroc([(metrics.score_of(r, m), r["right"]) for r in sel
                                                             if r["answered"] and metrics.score_of(r, m) is not None]),
                                     "aurc": metrics.aurc(sel, m)}
                                 for m in SCORES if m in sel[0]["scores"]}
        report["tasks"][task] = out
    write_json(args.output, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
