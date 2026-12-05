"""Read-out of three V100 runs fetched on December 4: the frozen 0.8B at 2,048 output tokens (E4 B1 on MathGAP and
ProofWriter), the V100 copy of E7's frozen controls, and B4's post-hoc gate over B3's formal answers.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e4_e7_review_readout.py \
        --review runs/local/results-review-20261204/v100 --u1 runs/v100/u1-v100-eval-1/out \
        --b1-512 runs/v100 --e7-local runs/local/mac-dev-20261203/e7-metal/out --e7-panels runs/local/future-e7/prepared/dev \
        --output experiments/10-unified/results/e4_e7_review_readout.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json

TASKS = ("quantity", "kinship", "rules", "calculator")


def paired(rows, base_by):
    delta = [int(r["right"]) - int(base_by[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def accuracy(rows):
    return {"n": len(rows), "accuracy": float(np.mean([r["right"] for r in rows])),
            "ci95": metrics.clustered_interval(rows, [float(r["right"]) for r in rows])}


def errors(folder, ids):
    raw = {r["id"]: r for r in read_json(folder / "outputs.json")}
    return dict(Counter(raw[i]["error"] for i in ids if raw[i].get("error")))


def frozen_2048(args, inputs, refs_path):
    _, u1 = metrics.load_run(args.u1 / "hybrid", inputs, refs_path)
    u1_by = {r["id"]: r for r in u1}
    out = {}
    for arm in ("direct", "cot"):
        new_dir = args.review / f"e4-frozen-08b-{arm}-3" / "out" / f"{arm}-0.8b"
        old_dir = args.b1_512 / f"e4-frozen-08b-{arm}-2" / "out" / f"{arm}-0.8b"
        _, new = metrics.load_run(new_dir, inputs, refs_path)
        _, old = metrics.load_run(old_dir, inputs, refs_path)
        old_by = {r["id"]: r for r in old}
        for task, rows in metrics.per_task(new).items():
            ids = [r["id"] for r in rows]
            cap = errors(new_dir, ids).get("generation_cap", 0)
            out[f"{arm}/{task}"] = {
                "tokens_2048": {**accuracy(rows), "errors": errors(new_dir, ids),
                                "ceiling_if_every_cut_off_answer_were_right": float(np.mean([r["right"] for r in rows])) + cap / len(rows)},
                "tokens_512": {**accuracy([old_by[i] for i in ids]), "errors": errors(old_dir, ids)},
                "2048_minus_512": paired(rows, old_by),
                "2048_minus_u1": paired(rows, u1_by),
                "u1_accuracy": float(np.mean([u1_by[i]["right"] for i in ids])),
            }
    return out


def e7(args):
    inputs, refs_path = args.e7_panels / "inputs.json.gz", args.e7_panels / "references.json.gz"
    refs = read_json(refs_path)
    runs, out = {}, {"by_arm": {}, "by_kind_v100": defaultdict(dict)}
    for arm in ("0.8b-direct", "0.8b-cot", "4b-cot"):
        v_dir, m_dir = args.review / "e7-frozen-dev-1" / "out" / arm, args.e7_local / arm
        _, v = metrics.load_run(v_dir, inputs, refs_path)
        _, m = metrics.load_run(m_dir, inputs, refs_path)
        runs[arm] = v
        m_by, v_raw = {r["id"]: r for r in m}, {r["id"]: r for r in read_json(v_dir / "outputs.json")}
        m_raw = {r["id"]: r for r in read_json(m_dir / "outputs.json")}
        same = sum(json.dumps(v_raw[i]["answer"]) == json.dumps(m_raw[i]["answer"]) for i in v_raw)
        out["by_arm"][arm] = {"v100": {**accuracy(v), "errors": errors(v_dir, [r["id"] for r in v])},
                              "local": {**accuracy(m), "errors": errors(m_dir, [r["id"] for r in m])},
                              "v100_minus_local": paired(v, m_by), "identical_answers": same}
        for kind in sorted({refs[r["id"]]["kind"] for r in v}):
            out["by_kind_v100"][kind][arm] = accuracy([r for r in v if refs[r["id"]]["kind"] == kind])["accuracy"]
    by = {arm: {r["id"]: r for r in rows} for arm, rows in runs.items()}
    out["v100_4b_minus_08b_cot"] = paired(runs["4b-cot"], by["0.8b-cot"])
    out["v100_cot_minus_direct_08b"] = paired(runs["0.8b-cot"], by["0.8b-direct"])
    return out


def b4(args, inputs, refs_path):
    out = {}
    for task in TASKS:
        folder = args.review / "e4-b4-b3-formal-1" / "out" / task
        _, items = metrics.load_run(folder, inputs, refs_path)
        _, test = metrics.dev_split(items)
        raw = read_json(folder / "outputs.json")
        entry = {"n": len(items), "assessment_n": len(test), "accuracy": float(np.mean([r["right"] for r in items])),
                 "claims_per_answer": float(np.mean([len(r.get("claim_graph", [])) for r in raw if r["answer"] is not None]))}
        for method, name in (("final", "b3_answer_probability"), ("cross", "b4_claim_gate")):
            scored = [(metrics.score_of(r, method), r["right"]) for r in test
                      if r["answered"] and metrics.score_of(r, method) is not None]
            entry[name] = {"aurc": metrics.aurc(test, method), "auroc": metrics.auroc(scored)}
        out[task] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("review", "u1", "b1-512", "e7-local", "e7-panels", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs_path = args.u1 / "panels" / "inputs.json.gz", args.u1 / "panels" / "references.json.gz"
    report = {"frozen_08b_2048": frozen_2048(args, inputs, refs_path), "e7_v100": e7(args),
              "b4_over_b3": b4(args, inputs, refs_path)}
    write_json(args.output, report)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
