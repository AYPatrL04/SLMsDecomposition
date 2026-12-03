"""Summarize the paired MathGAP intervention or compare U2 scores against cross-scoring."""
import argparse
from pathlib import Path

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json


def load(root, arm):
    panel = root / "panels"
    return metrics.load_run(root / arm, panel / "inputs.json.gz", panel / "references.json.gz")


def accuracy(a, b):
    return {"candidate": metrics.full_metrics(a), "baseline": metrics.full_metrics(b),
            "paired": metrics.paired_report(a, b)}


def mathgap(root):
    base, capped = load(root, "capped")
    variant, uncapped = load(root, "uncapped")
    if base["ids"] != variant["ids"] or base["adapters"]["solver"] != variant["adapters"]["solver"]:
        raise ValueError("Comparison requires identical dev cases and solver weights")
    by_tier = {}
    for tier in ("F0", "F1", "F2"):
        match = f"-{tier}-dev"
        by_tier[tier] = accuracy([r for r in uncapped if r["id"].split("/", 2)[1].endswith(match)],
                                 [r for r in capped if r["id"].split("/", 2)[1].endswith(match)])
    baseline = metrics.per_task(capped)
    return {
        "mixture": read_json(root / "variant/mixture.json"),
        "capped_adapters": base["adapters"], "uncapped_adapters": variant["adapters"],
        "task_results": {task: accuracy(rows, baseline[task])
                         for task, rows in metrics.per_task(uncapped).items()},
        "mathgap_by_wording": by_tier,
    }


def boundary_against_cross(rows, method, boundary):
    matched = []
    for row in rows:
        for event in row["events"]:
            signal = event["signals"]
            label = row["labels"].get(event["id"])
            cross, verifier = signal.get("cross"), signal.get(method)
            if event["boundary"] == boundary and label is not None and cross is not None and verifier is not None:
                matched.append((cross, verifier, label))
    cross_auc = metrics.auroc([(cross, label) for cross, _, label in matched])
    verifier_auc = metrics.auroc([(verifier, label) for _, verifier, label in matched])
    return {
        "n_matched": len(matched), "n_errors": sum(not label for _, _, label in matched),
        "cross_auroc": cross_auc, "verifier_auroc": verifier_auc,
        "delta_auroc": None if cross_auc is None or verifier_auc is None else verifier_auc - cross_auc,
    }


def u2(root):
    report = {"primary_baseline": "cross", "arms": {}}
    methods = ("cross", "verifier", "verifier_real")
    cases = read_json(root / "panels/inputs.json.gz")
    formal = {"quantity", "kinship", "rules"}
    for arm in ("full", "formal-neural"):
        manifest, rows = load(root, arm)
        expected = {case["id"] for case in cases if arm == "full" or case["task"] in formal}
        if set(manifest["ids"]) != expected:
            raise ValueError(f"{arm} is missing development cases")
        if not set(methods) <= set(metrics.available_methods(manifest)):
            raise ValueError(f"{arm} is missing review scores")
        by_task = metrics.study(rows, methods, calibrate=True)
        report["arms"][arm] = {}
        for task, items in metrics.per_task(rows).items():
            _, assessment = metrics.dev_split(items)
            scores = by_task[task]["arms"]
            for method, entry in scores.items():
                entry["mean_scoring_cost"] = {
                    cost: sum(r["cost"].get(f"{method}_{cost}", 0) for r in assessment) / len(assessment)
                    for cost in ("scoring_calls", "scoring_tokens", "input_tokens", "batch_seconds_share")
                }
            cross = scores["cross"]
            comparisons = {}
            for method in methods[1:]:
                verifier = scores[method]
                comparisons[method] = {
                    **verifier, "delta_aurc": verifier["aurc"] - cross["aurc"],
                    "delta_coverage": {
                        risk: point["coverage"] - cross["operating_points"][risk]["coverage"]
                        for risk, point in verifier["operating_points"].items()
                    },
                    "matched_boundary": {boundary: boundary_against_cross(assessment, method, boundary)
                                         for boundary in ("translation", "step")},
                }
            report["arms"][arm][task] = {"cross": cross, **comparisons}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("mathgap", "u2"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, {"mathgap": mathgap, "u2": u2}[args.command](args.root))
