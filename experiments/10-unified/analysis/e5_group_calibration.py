"""Development-only E5 calibration on fixed U2 outputs, using Learn then Test.

A SHA-256-derived uniform draw chooses one question per calibration group. The
exact binomial test targets risk conditional on acceptance for a random group
and then a random question in that group, assuming independent, identically
sampled groups. Separate development groups propose cutoffs, calibrate and assess.
"""
import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import random

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json


ALPHA = 0.10
METHOD = "combined"
QUANTILES = (0, .2, .4, .6, .75, .85, .92, .97, .99)


def stable_key(label, value):
    return int.from_bytes(hashlib.sha256(f"e5-development-v1|{label}|{value}".encode()).digest(), "big")


def independent_groups(items, cases, refs):
    """Retain U2 groups; join MedCalc notes and MuSiQue shared hops/support."""
    parent = {r["group"]: r["group"] for r in items}

    def root(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    owner = {}
    for row in items:
        case, ref = cases[row["id"]], refs[row["id"]]
        if row["task"] == "calculator":
            note_id = ref["answer"].get("note_id")
            keys = [("note", note_id)] if note_id else []
        elif row["task"] == "hops":
            _, ids = row["id"].rsplit("__", 1)
            keys = [("hop", id_) for id_ in ids.split("_")]
            for hop in ref["answer"]["hops"]:
                paragraph = case["paragraphs"][hop["support"]]
                if paragraph["idx"] != hop["support"]:
                    raise ValueError(f"Wrong support index for {row['id']}")
                keys.append(("support", paragraph["title"], paragraph["paragraph_text"]))
        else:
            keys = []
        for key in keys:
            left, right = sorted((root(row["group"]), root(owner.setdefault(key, row["group"]))))
            parent[right] = left
    return [dict(row, group=root(row["group"])) for row in items]


def group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    return grouped


def split(rows):
    fit, assessment = metrics.dev_split(rows)
    groups = sorted(group_rows(fit), key=lambda k: stable_key("split", k))
    cut = len(groups) // 2
    if cut < 1:
        raise ValueError("Need at least two calibration groups")
    proposer_groups = set(groups[:cut])
    proposal = [r for r in fit if r["group"] in proposer_groups]
    calibration = [r for r in fit if r["group"] not in proposer_groups]
    return fit, proposal, calibration, assessment


def representatives(rows):
    return [random.Random(stable_key("representative", group)).choice(sorted(members, key=lambda r: r["id"]))
            for group, members in sorted(group_rows(rows).items())]


def candidate_thresholds(proposal):
    scores = [metrics.score_of(r, METHOD) for r in proposal if metrics.selected(r, METHOD, 0)]
    if not scores:
        return []
    cutoffs = set(np.quantile(scores, QUANTILES, method="inverted_cdf").tolist())
    cutoffs.update(t for risk in metrics.RISKS if (t := metrics.threshold(proposal, METHOD, risk)) is not None)
    return sorted(cutoffs)


def binomial_p(errors, accepted, limit):
    if not accepted or errors == accepted:
        return 1.0
    left, right = math.log(limit), math.log1p(-limit)
    return min(1.0, math.fsum(math.exp(math.lgamma(accepted + 1) - math.lgamma(i + 1)
                                      - math.lgamma(accepted - i + 1) + i * left + (accepted - i) * right)
                             for i in range(errors + 1)))


def apply_holm(tests):
    largest = 0.0
    for i, test in enumerate(sorted(tests, key=lambda t: t["p_value"])):
        largest = max(largest, min(1.0, (len(tests) - i) * test["p_value"]))
        test["p_holm"] = largest
        test["passes"] = largest <= ALPHA


def point(rows, cutoff):
    accepted = np.array([metrics.selected(r, METHOD, cutoff) for r in rows])
    group_coverage, group_errors = [], []
    for members in group_rows(rows).values():
        usable = [row for row in members if metrics.selected(row, METHOD, cutoff)]
        group_coverage.append(len(usable) / len(members))
        group_errors.append(sum(not r["right"] for r in usable) / len(members))
    total = sum(group_coverage)
    return {"cutoff": cutoff, "item_weighted": metrics.operating_point(rows, accepted),
            "group_weighted_coverage": total / len(group_coverage),
            "group_weighted_risk": sum(group_errors) / total if total else None}


def study(items):
    tests, tasks = [], {}
    for task, rows in metrics.per_task(items).items():
        fit, proposal, calibration, assessment = split(rows)
        draws = representatives(calibration)
        task_tests = []
        for cutoff in candidate_thresholds(proposal):
            accepted = [r for r in draws if metrics.selected(r, METHOD, cutoff)]
            errors = sum(not r["right"] for r in accepted)
            for risk in metrics.RISKS:
                task_tests.append({"cutoff": cutoff, "risk": risk, "calibration_accepted_groups": len(accepted),
                                   "calibration_error_groups": errors, "p_value": binomial_p(errors, len(accepted), risk)})
        tests.extend(task_tests)
        tasks[task] = (fit, proposal, calibration, assessment, draws, task_tests)
    apply_holm(tests)
    summary = {}
    for task, (fit, proposal, calibration, assessment, draws, task_tests) in tasks.items():
        operating_points = {}
        for risk in metrics.RISKS:
            qualified = [t["cutoff"] for t in task_tests if t["risk"] == risk and t["passes"]]
            operating_points[str(risk)] = {"ltt": point(assessment, min(qualified, default=None)),
                                           "empirical": point(assessment, metrics.threshold(fit, METHOD, risk))}
        summary[task] = {"splits": {name: sorted(group_rows(rows)) for name, rows in (("proposal", proposal),
                         ("calibration", calibration), ("assessment", assessment))},
                         "assessment_items": len(assessment), "sampled_ids": [r["id"] for r in draws],
                         "threshold_tests": task_tests, "operating_points": operating_points}
    return summary, len(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="The U2 out directory with panels/ and full/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", default="full", help="the evaluation folder under --source (default full)")
    parser.add_argument("--all-theory", action="store_true",
                        help="score ProofWriter's code-produced Unknown answers by the all-theory rule (E10 protocol)")
    parser.add_argument("--signal", default="combined", choices=("combined", "cross", "own", "final"),
                        help="the score whose threshold is certified (default combined; added December 7)")
    args = parser.parse_args()
    global METHOD
    METHOD = args.signal
    inputs, references, outputs = (args.source / p for p in ("panels/inputs.json.gz", "panels/references.json.gz",
                                                               f"{args.run}/outputs.json"))
    _, rows = metrics.load_run(args.source / args.run, inputs, references, all_theory=args.all_theory)
    groups = independent_groups(rows, {r["id"]: r for r in read_json(inputs)}, read_json(references))
    tasks, n_tests = study(groups)
    report = {"scope": "U2 development, exploratory", "alpha_family": ALPHA, "tests_in_family": n_tests,
              "signal": METHOD, "multiplicity": "Holm across all task, threshold and target tests",
              "risk_target": "uniform group, uniform question in group, conditional on acceptance",
              "source_sha256": {p.name: sha256(p) for p in (inputs, references, outputs)},
              "code_sha256": sha256(Path(__file__)), "run": args.run, "all_theory": args.all_theory, "tasks": tasks}
    write_json(args.output, report)
    for task, result in tasks.items():
        points = result["operating_points"]["0.2"]
        print(task, {m: round(p["item_weighted"]["coverage"], 4) for m,p in points.items()}, flush=True)


if __name__ == "__main__":
    main()
