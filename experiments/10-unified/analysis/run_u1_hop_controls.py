"""Measure decomposition, bridge propagation and evidence access on MuSiQue dev."""
import argparse
from collections import Counter
import os
from pathlib import Path
import time

from slm_decomposition import stepsolve, unified as ir, unified_eval as evaluation, unified_metrics as metrics
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger

from diagnose_u1_hops import gold_support


ARMS = {
    "gold-chain-top10": (10, False, False),
    "gold-chain-all": (20, False, False),
    "gold-bridges-top10": (10, True, False),
    "gold-bridges-with-support": (10, True, True),
}


def read_chain(case, ref, keep, gold_bridges, force_support):
    gold = {f"#{i}": hop for i, hop in enumerate(ref["answer"]["hops"], 1)}
    graph, _ = evaluation.parse_units(case, ["\n".join(ref["hop_questions"])], tagged=True)
    if graph.error or {step["id"] for step in graph.steps} != set(gold):
        raise ValueError(f"{case['id']}: annotated hops did not compile")
    paragraphs = case["paragraphs"]
    values, reads, generated = {}, [], []
    teacher = {key: hop["answer"] for key, hop in gold.items()}
    steps = graph.steps if gold_bridges else evaluation.active_steps(graph)
    for step in steps:
        key = step["id"]
        bridges = teacher if gold_bridges else values
        if any(bridges.get(parent) is None for parent in step["inputs"]):
            break
        prompt, cap, data = evaluation.child(case, graph, step, bridges, keep, neural=False)
        positions = data["keep_ids"]
        support = gold_support(paragraphs, gold[key])
        if force_support and support not in positions:
            positions = sorted(positions[:-1] + [support])
            question = ir.substitute(step["question"], {int(parent[1:]): bridges[parent] for parent in step["inputs"]})
            prompt = ir.child_prompt(None, [ir.paragraph_text(paragraphs[i]) for i in positions], question, ir.READ)
        (row,) = yield [evaluation.req("solver", prompt, cap)]
        generated.append(row)
        value = evaluation.child_value(step, row["text"], data)
        values[key] = value
        reads.append({"id": key, "value": value, "support_retrieved": support in positions,
                      "retrieved": positions, "f1": metrics.token_f1(value or "", gold[key]["answer"])})
    answer = values.get(graph.answer_step)
    expected = ref["answer"]
    return {"id": case["id"], "task": "hops", "group": ref["group"], "answer": answer,
            "right": metrics.exact_match(answer, expected),
            "f1": max(metrics.token_f1(answer or "", a) for a in [expected["answer"], *expected["aliases"]]),
            "error": "no_answer" if answer is None else None, "reads": reads, "cost": evaluation.resources(generated)}


def run(args):
    cases = read_json(args.inputs)
    refs = read_json(args.references)
    if not cases or len(cases) != len(refs) or {c["id"] for c in cases} != set(refs):
        raise ValueError("MuSiQue inputs and references do not match")
    if any(c["task"] != "hops" for c in cases):
        raise ValueError("Hop controls require a MuSiQue-only development panel")
    config = select_model(load_config(args.config), "0.8b")
    source = Path(__file__)
    protocol = {
        "inputs": sha256(args.inputs), "references": sha256(args.references), "solver": sha256(args.solver),
        "config": sha256(args.config), "batch_size": args.batch_size,
        "dtype_override": os.environ.get("SLM_DTYPE"), "arms": {name: list(settings) for name, settings in ARMS.items()},
        "code": {**evaluation.code_hashes(), "hop_controls": sha256(source),
                 "gold_support": sha256(source.with_name("diagnose_u1_hops.py"))},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / "protocol.json"
    if receipt.exists() and read_json(receipt) != protocol:
        raise ValueError("Existing control run has a different protocol")
    write_json(receipt, protocol)
    start = time.perf_counter()
    runner = evaluation.AdapterRunner(config, {"solver": args.solver}, args.batch_size)
    tasks = {(arm, case["id"]): read_chain(case, refs[case["id"]], *options)
             for arm, options in ARMS.items() for case in cases}
    outputs = stepsolve.drive(tasks, runner, Ledger(args.output / "generations.jsonl"))
    by_arm = {arm: [outputs[(arm, c["id"])] for c in cases] for arm in ARMS}
    summary = {}
    for arm, rows in by_arm.items():
        reads = [r for case in rows for r in case["reads"]]
        counts = Counter((r["support_retrieved"], r["f1"] >= 0.8) for r in reads)
        has_gold_bridges = ARMS[arm][1]
        summary[arm] = {
            "scope": "teacher_forced_final_hop" if has_gold_bridges else "chained_with_gold_decomposition",
            "answers": metrics.full_metrics(rows),
            "hops_attempted": len(reads),
            "hop_scores": {label: {"n": counts[(present, True)] + counts[(present, False)],
                                   "right": counts[(present, True)]}
                           for present, label in ((True, "support_present"), (False, "support_absent"))},
        }
    write_json(args.output / "outputs.json", by_arm)
    write_json(args.output / "comparison.json", {
        "arms": summary,
        "all_vs_top10_with_gold_decomposition": metrics.paired_report(
            by_arm["gold-chain-all"], by_arm["gold-chain-top10"]
        ),
        "gold_bridge_vs_generated_bridge_with_top10": metrics.paired_report(
            by_arm["gold-bridges-top10"], by_arm["gold-chain-top10"]
        ),
        "guaranteed_support_vs_top10_with_gold_bridges": metrics.paired_report(
            by_arm["gold-bridges-with-support"], by_arm["gold-bridges-top10"]
        ),
        "wall_seconds": time.perf_counter() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "references", "solver", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    parser.add_argument("--batch-size", type=int, default=8)
    run(parser.parse_args())
