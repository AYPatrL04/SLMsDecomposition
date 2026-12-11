"""E8 read-out (development): Gemma 3 1B trained with the final version's recipe (selected checkpoint) through the
hybrid pipeline, against
  - the Qwen final version, seeds 17 and 2, on the same A6000 development panels (paired accuracy),
  - Gemma's whole-question controls (B3 direct answers and B3-CoT, MathGAP and MedCalc; paired accuracy),
plus each system's own-score ranking (AURC; formal tasks: the translator's own probability, MuSiQue: the final hop's
probability; whole-question controls: whole-output sequence probability, REPORT 11.37) and pointing of the weakest
element by own probability on every task (the final hop would always point at itself) against chance (all labelled elements, as in development and E10). ProofWriter ranks with the all-theory
rule (E10 protocol). One Gemma seed; no self-consistency or Learn-then-Test yet.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e8_gemma_readout.py \
        --gemma runs/a6000/e8-gemma-eval-a6000-1/out \
        --qwen runs/a6000/e2-polarity-s17-1/out/final runs/a6000/e2-polarity-s2-1/out/final \
        --controls runs/a6000 --output experiments/10-unified/results/e8_gemma_readout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json

TASKS = ("quantity", "kinship", "rules", "calculator", "hops")
CONTROLS = {("b3", "quantity"): "e8-gemma-b3-quantity-a6000-1", ("b3", "calculator"): "e8-gemma-b3-calculator-a6000-1",
            ("b3cot", "quantity"): "e8-gemma-b3cot-quantity-a6000-1",
            ("b3cot", "calculator"): "e8-gemma-b3cot-calculator-a6000-1"}


def paired(rows, first, second):
    delta = [np.mean([int(r[q["id"]]["right"]) for r in first]) - np.mean([int(r[q["id"]]["right"]) for r in second])
             for q in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta)}


def pointing(rows, method):
    """Weakest element (by `method`) is a wrong one, among wrong answers with a labelled wrong element on the scored
    path; chance = share of wrong labels among all labelled elements of the question."""
    kept, diff = [], []
    out = metrics.pointing(rows, method)
    for row in rows:
        if row["right"] or not any(not good for good in row["labels"].values()):
            continue
        pointer = row["scores"][method][1]
        if pointer not in row["labels"]:
            continue
        chance = sum(not v for v in row["labels"].values()) / len(row["labels"])
        kept.append(row)
        diff.append(float(not row["labels"][pointer]) - chance)
    out["hit_minus_chance_ci95"] = metrics.clustered_interval(kept, diff) if len(kept) > 1 else None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gemma", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, nargs=2, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = args.gemma / "panels"
    inputs, refs = panels / "inputs.json.gz", panels / "references.json.gz"
    selected = read_json(args.gemma / "selected.json")["selected"]
    load = lambda folder: {r["id"]: r for r in metrics.load_run(folder, inputs, refs, all_theory=True)[1]}
    gemma = load(args.gemma / selected)
    qwen = [load(f) for f in args.qwen]
    report = {"selected": selected, "tasks": {}, "controls": {}}
    for task in TASKS:
        rows = [r for r in gemma.values() if r["task"] == task]
        method = "final" if task == "hops" else "own"
        qrows = [[q[r["id"]] for r in rows] for q in qwen]
        report["tasks"][task] = {
            "n": len(rows), "ranking_score": method,
            "accuracy": {"gemma": float(np.mean([r["right"] for r in rows])),
                         "qwen_s17": float(np.mean([r["right"] for r in qrows[0]])),
                         "qwen_s2": float(np.mean([r["right"] for r in qrows[1]]))},
            "gemma_minus_qwen_s17": paired(rows, [gemma], [qwen[0]]),
            "gemma_minus_qwen_two_seed_mean": paired(rows, [gemma], qwen),
            "aurc": {"gemma": metrics.aurc(rows, method), "qwen_s17": metrics.aurc(qrows[0], method),
                     "qwen_s2": metrics.aurc(qrows[1], method)},
            "pointing": {"gemma": pointing(rows, "own"), "qwen_s17": pointing(qrows[0], "own"),
                         "qwen_s2": pointing(qrows[1], "own")},
            "errors": {"gemma": metrics.full_metrics(rows)["errors"]}}
    for (arm, task), run in CONTROLS.items():
        folder = args.controls / run / "out" / "eval"
        cpanel = args.controls / run / "out" / "panels" / "inputs.json.gz"
        if sha256(cpanel) != sha256(inputs):
            raise ValueError(f"{run} used a different panel")
        control = load(folder)
        rows = [r for r in gemma.values() if r["task"] == task]
        if sorted(control) != sorted(r["id"] for r in rows):
            raise ValueError(f"{run} covers different questions")
        crow = [control[r["id"]] for r in rows]
        report["controls"][f"{arm}_{task}"] = {
            "accuracy": float(np.mean([r["right"] for r in crow])),
            "pipeline_minus_control": paired(rows, [gemma], [control]),
            "aurc_sequence": metrics.aurc(crow, "sequence"), "aurc_final_line": metrics.aurc(crow, "final"),
            "errors": metrics.full_metrics(crow)["errors"],
            "output_tokens": float(np.mean([r["cost"].get("output_tokens", 0) for r in crow]))}
    write_json(args.output, report)
    pct = lambda d: (round(100 * d["difference"], 1), [round(100 * x, 1) for x in d["ci95"]])
    for task, r in report["tasks"].items():
        p = r["pointing"]
        print(task, {k: round(100 * v, 1) for k, v in r["accuracy"].items()}, "| G-Q17", pct(r["gemma_minus_qwen_s17"]),
              "| G-Qmean", pct(r["gemma_minus_qwen_two_seed_mean"]),
              "| AURC", {k: round(v, 3) for k, v in r["aurc"].items()},
              "| point", {k: (v["eligible"], v["hit"] and round(100 * v["hit"], 1), v["chance"] and round(100 * v["chance"], 1),
                              v["hit_minus_chance_ci95"] and [round(100 * x, 1) for x in v["hit_minus_chance_ci95"]])
                          for k, v in p.items()})
    for k, r in report["controls"].items():
        print(k, round(100 * r["accuracy"], 1), "pipeline-control", pct(r["pipeline_minus_control"]),
              "AURC seq", round(r["aurc_sequence"], 3), r["errors"], round(r["output_tokens"]))


if __name__ == "__main__":
    main()
