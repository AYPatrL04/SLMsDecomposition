"""E7-B3 (2WikiMultiHopQA, dev): the matched whole-question 0.8B controls against the E7 pipeline.

B3 (answer only) and B3-CoT (gold hops, then the answer) were trained on the same 8,000 questions with the pipeline's
combined update budget (2,000), and evaluated on the same 500 dev questions and panels on the same GPU type
(`make_e7_whole.py`, spec `e7-b3-a6000-1`). The pipeline arms and frozen controls come from `e7-a6000-1`.

  Accuracy: exact match by question type; paired differences with group-bootstrap intervals.
  Ranking:  on U2's group-disjoint 60/40 split (assessment half), AURC of each arm's own score, and the paired
            group-bootstrap difference between the pipeline's scores and B3-CoT's final-token score (both answers
            and scores differ between arms, so this compares whole risk-coverage curves, not one score on one set).
            Also error among the most confident 50% and 80% of answers.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e7_b3_readout.py \
        --run runs/a6000/e7-a6000-1/out --seed2 runs/a6000/e7-a6000-seed2-1/out/tr-s2 \
        --b3 runs/a6000/e7-b3-a6000-1/out --output experiments/10-unified/results/e7_b3_a6000_readout.json
"""
import argparse
from collections import defaultdict
import importlib.util
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e1_verification_readout", HERE / "e1_verification_readout.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

KINDS = ("comparison", "bridge_comparison", "compositional", "inference")


def paired(rows, other_by):
    delta = [int(r["right"]) - int(other_by[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def selective_error(rows, method, coverage):
    scored = sorted(rows, key=lambda r: -(metrics.score_of(r, method) if r["answered"]
                                           and metrics.score_of(r, method) is not None else -1))
    kept = scored[:round(coverage * len(rows))]
    return float(np.mean([not r["right"] for r in kept]))


def cross_arm_aurc(first, first_method, second, second_method, replications=2000, seed=17):
    """AURC(first arm, its score) - AURC(second arm, its score) on the same questions, group bootstrap."""
    other = {r["id"]: r for r in second}
    groups = defaultdict(list)
    for r in first:
        groups[r["group"]].append((r, other[r["id"]]))
    keys, rng = list(groups), np.random.default_rng(seed)

    def diff(pairs):
        return metrics.aurc([a for a, _ in pairs], first_method) - metrics.aurc([b for _, b in pairs], second_method)

    point = diff([p for k in keys for p in groups[k]])
    draws = [diff([p for i in rng.integers(0, len(keys), len(keys)) for p in groups[keys[i]]])
             for _ in range(replications)]
    return {"difference": point, "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed2", type=Path, required=True)
    parser.add_argument("--b3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs, refs_path = args.run / "panels" / "inputs.json.gz", args.run / "panels" / "references.json.gz"
    for name in ("inputs.json.gz", "references.json.gz"):
        if (args.b3 / "panels" / name).read_bytes() != (args.run / "panels" / name).read_bytes():
            raise ValueError(f"B3 run used different {name}")
    refs = read_json(refs_path)
    kind = {i: refs[i]["kind"] for i in refs}
    arms = {"pipeline": args.run / "tr", "pipeline seed 2": args.seed2, "B3": args.b3 / "direct" / "eval",
            "B3-CoT": args.b3 / "cot" / "eval", "frozen 0.8B reasoning": args.run / "frozen" / "0.8b-cot",
            "frozen 4B reasoning": args.run / "frozen" / "4b-cot"}
    rows = {n: verification.add_scores(metrics.load_run(f, inputs, refs_path)[1]) for n, f in arms.items()}
    by_id = {n: {r["id"]: r for r in rs} for n, rs in rows.items()}
    report = {"accuracy": {}, "paired": {}, "ranking": {}}

    for name, rs in rows.items():
        entry = {"all": {"n": len(rs), "accuracy": float(np.mean([r["right"] for r in rs])),
                         "f1": float(np.mean([r["f1"] for r in rs])),
                         "ci95": metrics.clustered_interval(rs, [float(r["right"]) for r in rs])}}
        for k in KINDS:
            entry[k] = {"n": sum(kind[r["id"]] == k for r in rs),
                        "accuracy": float(np.mean([r["right"] for r in rs if kind[r["id"]] == k]))}
        report["accuracy"][name] = entry
    for first, second in [("B3-CoT", "pipeline"), ("B3-CoT", "pipeline seed 2"), ("B3", "pipeline"),
                          ("B3-CoT", "B3"), ("B3", "frozen 0.8B reasoning"), ("B3-CoT", "frozen 4B reasoning")]:
        key = f"{first} - {second}"
        report["paired"][key] = {"all": paired(rows[first], by_id[second]),
                                 **{k: paired([r for r in rows[first] if kind[r["id"]] == k], by_id[second])
                                    for k in KINDS}}
    for other in ("B3-CoT", "B3"):
        rs = rows["pipeline"]
        delta = [int(by_id[other][r["id"]]["right"]) - (int(r["right"]) + int(by_id["pipeline seed 2"][r["id"]]["right"])) / 2
                 for r in rs]
        report["paired"][f"{other} - two-seed pipeline mean"] = {
            "all": {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rs, delta)},
            **{k: {"difference": float(np.mean([d for r, d in zip(rs, delta) if kind[r["id"]] == k]))} for k in KINDS}}

    tests = {}
    for name, rs in rows.items():
        fit, test = metrics.dev_split(rs)
        tests[name] = test
        methods = [m for m in ("final", "combined", "cross", "cross_step") if m in test[0]["scores"]]
        report["ranking"][name] = {"assessment_n": len(test),
                                   "accuracy_assessment": float(np.mean([r["right"] for r in test])),
                                   **{m: {"aurc": metrics.aurc(test, m),
                                          "error_top_50": selective_error(test, m, 0.5),
                                          "error_top_80": selective_error(test, m, 0.8)} for m in methods}}
    report["ranking"]["cross_arm"] = {
        f"{a} {ma} - {b} {mb}": cross_arm_aurc(tests[a], ma, tests[b], mb)
        for a, ma, b, mb in [("pipeline", "final", "B3-CoT", "final"), ("pipeline", "combined", "B3-CoT", "final"),
                             ("pipeline seed 2", "final", "B3-CoT", "final"), ("pipeline", "final", "B3", "final")]}
    write_json(args.output, report)

    print("== accuracy (all | " + " | ".join(KINDS) + ")")
    for name, e in report["accuracy"].items():
        print(f"  {name:22s} {100 * e['all']['accuracy']:5.1f} (F1 {100 * e['all']['f1']:.1f}) | "
              + " | ".join(f"{100 * e[k]['accuracy']:5.1f}" for k in KINDS))
    for key, e in report["paired"].items():
        a = e["all"]
        print(f"  {key:36s} {100 * a['difference']:+5.1f} [{100 * a['ci95'][0]:+.1f}, {100 * a['ci95'][1]:+.1f}]"
              + (f" ({a['only_first_right']}/{a['only_second_right']})" if "only_first_right" in a else "") + " | "
              + " | ".join(f"{100 * e[k]['difference']:+5.1f}" for k in KINDS))
    print("== ranking, assessment half")
    for name, r in report["ranking"].items():
        if name == "cross_arm":
            continue
        print(f"  {name:22s} n {r['assessment_n']} acc {100 * r['accuracy_assessment']:.1f} | "
              + " | ".join(f"{m} AURC {v['aurc']:.3f} err@50 {100 * v['error_top_50']:.1f} err@80 {100 * v['error_top_80']:.1f}"
                           for m, v in r.items() if isinstance(v, dict)))
    for key, v in report["ranking"]["cross_arm"].items():
        print(f"  {key:40s} {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
