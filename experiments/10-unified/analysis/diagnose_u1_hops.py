"""Trace MuSiQue misses using saved events and replay retrieval with gold bridges."""
import argparse
from collections import Counter
from pathlib import Path

from slm_decomposition import unified as ir, unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json


def same_template(prediction, gold):
    return (metrics.normalize(prediction) == metrics.normalize(gold)
            and ir.REF.findall(prediction) == ir.REF.findall(gold))


def gold_support(paragraphs, hop):
    (position,) = (i for i, paragraph in enumerate(paragraphs) if paragraph["idx"] == hop["support"])
    return position


def trace(case, ref, row):
    graph = row["graph"]
    if not graph or graph["error"] or row["error"] == "invalid_graph_shape":
        return "invalid_decomposition"
    questions = [line.split(": ", 1)[1] for line in ref["hop_questions"]]
    steps = {step["id"]: step for step in graph["steps"]}
    events = {event["id"]: event for event in row["events"] if event.get("op") == "read"}
    for i, (question, hop) in enumerate(zip(questions, ref["answer"]["hops"], strict=True), 1):
        step = steps.get(f"#{i}")
        event = events.get(f"step:#{i}")
        if not step or not same_template(step["question"], question):
            return "unaligned_template"
        if event is None:
            return "aligned_hop_not_run"
        if metrics.token_f1(event["value"] or "", hop["answer"]) < 0.8:
            support = gold_support(case["paragraphs"], hop)
            return "aligned_wrong_read_support_present" if support in event["retrieved"] else "aligned_wrong_read_support_absent"
    if graph["answer_step"] != f"#{len(questions)}":
        return "unaligned_final_hop"
    return "per_hop_f1_and_final_em_disagree"


def retrieval(case, ref, row, keep, stats):
    paragraphs = case["paragraphs"]
    gold_previous, actual_previous = {}, {}
    events = {event["id"]: event for event in row["events"] if event.get("op") == "read"}
    stats["gold_cases"] += 1
    all_gold_retrieved = True
    for i, (line, hop) in enumerate(zip(ref["hop_questions"], ref["answer"]["hops"], strict=True), 1):
        question = line.split(": ", 1)[1]
        support = gold_support(paragraphs, hop)
        stats["gold_hops"] += 1
        retrieved = ir.filter_paragraphs(paragraphs, ir.substitute(question, gold_previous), keep)
        gold_hit = support in retrieved
        stats["gold_support_retrieved"] += gold_hit
        all_gold_retrieved &= gold_hit
        gold_previous[i] = hop["answer"]
        event = events.get(f"step:#{i}")
        if event is None:
            continue
        if same_template(event["question"], question):
            stats["aligned_observed_hops"] += 1
            actual_hit = support in event["retrieved"]
            stats["aligned_observed_support_retrieved"] += actual_hit
            stats["aligned_observed_gold_bridge_support_retrieved"] += gold_hit
            parents = [int(parent[1:]) for parent in event["inputs"]]
            gold_parent_answers = all(
                metrics.token_f1(actual_previous.get(parent, ""), ref["answer"]["hops"][parent - 1]["answer"]) >= 0.8
                for parent in parents
            )
            if gold_parent_answers:
                status = "support_present" if actual_hit else "support_absent"
                stats[f"aligned_clean_bridge_{status}"] += 1
                stats[f"aligned_clean_bridge_{status}_right"] += (
                    metrics.token_f1(event["value"] or "", hop["answer"]) >= 0.8
                )
        actual_previous[i] = event["value"] or ""
    stats["gold_cases_all_support_retrieved"] += all_gold_retrieved


def diagnose(run, panels):
    manifest, _ = metrics.load_run(run, panels / "inputs.json.gz", panels / "references.json.gz")
    cases = {row["id"]: row for row in read_json(panels / "inputs.json.gz") if row["task"] == "hops"}
    refs = read_json(panels / "references.json.gz")
    rows = [row for row in read_json(run / "outputs.json") if row["task"] == "hops"]
    if set(cases) != {row["id"] for row in rows}:
        raise ValueError("MuSiQue attribution requires the complete panel")
    keep = manifest["keep"]
    first_failure, controls, by_case = Counter(), Counter(), []
    misses = 0
    for row in rows:
        id_ = row["id"]
        case, ref = cases[id_], refs[id_]
        if metrics.correct("hops", row["answer"], ref["answer"]):
            continue
        misses += 1
        category = trace(case, ref, row)
        first_failure[category] += 1
        retrieval(case, ref, row, keep, controls)
        by_case.append({"id": id_, "first_observed_issue": category})
    return {
        "n": len(rows), "misses": misses, "keep": keep, "adapters": manifest["adapters"],
        "outputs_sha256": sha256(run / "outputs.json"),
        "first_observed_issue": dict(first_failure),
        "retrieval_on_misses": dict(controls), "cases": by_case,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--panels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, diagnose(args.run, args.panels))
