# E8 overlay (December 10): experiments/10-unified/analysis/e3_uncertainty_pilot.py with --config and --model
# (default: the original Qwen config and 0.8b), so Gemma 3 1B's self-consistency and P(True) run with its own config,
# and the summary compares only the scores the run has (one Gemma seed: no cross score); nothing else changed. E8 runs stage it over the original, so E10's hashed copy stays unchanged.
"""Score standard uncertainty baselines on the saved U2 development predictions."""
import argparse
from collections import Counter
import math
from pathlib import Path
import time

from slm_decomposition import stepsolve, unified_eval as inference, unified_metrics as metrics
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger
from slm_decomposition.musique import context, normalize_answer


K = 8


def sample_case(case, index):
    pipe = inference.pipeline(case, "hybrid", {"reject_caps"}, 10)
    received = None
    while True:
        try:
            requests = pipe.send(received)
        except StopIteration as done:
            return done.value
        received = yield [dict(request, sample=index) for request in requests]


def p_true(case, answer):
    if answer is None:
        return {"score": None, "cost": {}}
    task = case["task"]
    if task == "hops":
        evidence = f"{context(case['paragraphs'])}\n\nQuestion: {case['units'][0]['source']}"
    else:
        texts = "\n".join(dict.fromkeys(unit["source"] for unit in case["units"] if unit["kind"] != "question"))
        question = case.get("question") or case["units"][-1]["source"]
        evidence = f"{texts}\n\nQuestion: {question}"
    (out,) = yield [inference.req("translator", inference.verifier_prompt("answer", evidence, str(answer)),
                                  0, ("Yes", "No"))]
    yes, no = out["choice_logprobs"]
    score = math.exp(yes - max(yes, no))
    return {"score": score / (score + math.exp(no - max(yes, no))),
            "cost": inference.resources([out])}


def matching(task, predicted, fixed):
    if predicted is None or fixed is None:
        return False
    if task in ("hops", "kinship"):
        return normalize_answer(str(predicted)) == normalize_answer(str(fixed))
    return predicted == fixed


def run(args):
    root = args.u2 / "panels"
    inputs, refs = root / "inputs.json.gz", root / "references.json.gz"
    blind = not refs.exists()  # E10 held-out panel: references stay on the Mac; write samples only (December 7)
    if blind:
        manifest = read_json(args.u2 / args.run / "manifest.json")
        if manifest["inputs"] != sha256(inputs):
            raise ValueError("inputs do not match the inference receipt")
        fixed = [{"id": r["id"], "task": r["task"], "scores": {}, "cost": r["cost"]}
                 for r in read_json(args.u2 / args.run / "outputs.json")]
    else:
        manifest, fixed = metrics.load_run(args.u2 / args.run, inputs, refs, all_theory=args.all_theory)
    weights = {"translator": args.translator, "solver": args.solver}
    if {key: sha256(path) for key, path in weights.items()} != {
        role: manifest["adapters"][role] for role in weights
    }:
        raise ValueError("E3 sampling weights differ from the U2 prediction generator")
    fixed = {row["id"]: row for row in fixed if row["task"] == args.task}
    answered_ids = {row["id"] for row in read_json(args.u2 / args.run / "outputs.json")}
    cases = [row for row in read_json(inputs) if row["task"] == args.task and row["id"] in answered_ids]
    cases = cases[args.shard::args.shards]
    if args.shards > 1:  # a shard (E10, December 7): blind panels only; samples are joined on the Mac
        if not blind:
            raise ValueError("--shards needs a blind panel")
        keep = {case["id"] for case in cases}
        fixed = {id_: row for id_, row in fixed.items() if id_ in keep}
    answers = {row["id"]: row["answer"] for row in read_json(args.u2 / args.run / "outputs.json") if row["task"] == args.task}
    config = args.config
    model = select_model(load_config(config), args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / "protocol.json"
    protocol = {"inputs": sha256(inputs), "references": None if blind else sha256(refs),
                "u2": sha256(args.u2 / args.run / "manifest.json"),
                "all_theory": args.all_theory,
                "task": args.task, "k": K, "config": sha256(config), "shard": [args.shard, args.shards],
                "code": {**inference.code_hashes(), "pilot": sha256(Path(__file__))}}
    if receipt.exists() and read_json(receipt) != protocol:
        raise ValueError("E3 pilot protocol changed")
    write_json(receipt, protocol)
    runner = (inference.MixedAdapterRunner if args.mixed_adapter_layouts else inference.AdapterRunner)(model, weights, 8)
    ledger = Ledger(args.output / "generations.jsonl")
    start = time.perf_counter()
    reviews = stepsolve.drive({case["id"]: p_true(case, answers[case["id"]]) for case in cases}, runner, ledger)
    draws = stepsolve.drive({(case["id"], k): sample_case(case, k) for k in range(K) for case in cases},
                            runner, ledger)
    sample_cost, review_cost, raw = Counter(), Counter(), []
    for id_, row in fixed.items():
        sampling = [draws[(id_, k)] for k in range(K)]
        agreement = sum(matching(args.task, sample["answer"], answers[id_]) for sample in sampling) / K
        row["scores"]["self_consistency"] = (agreement, None)
        row["scores"]["p_true"] = (reviews[id_]["score"], None)
        for sample in sampling:
            sample_cost.update(sample["cost"])
        review_cost.update(reviews[id_]["cost"])
        raw.append({"id": id_, "fixed_answer": answers[id_], "sample_answers": [x["answer"] for x in sampling],
                    "agreement": agreement, "p_true": reviews[id_]["score"]})
    write_json(args.output / "samples.json", raw)
    incremental = {method: {key: value / len(cases) for key, value in costs.items()}
                   for method, costs in (("self_consistency", sample_cost), ("p_true", review_cost))}
    if blind:
        write_json(args.output / "costs.json", {"incremental_cost_per_item": incremental,
                                                "evaluation_seconds": time.perf_counter() - start})
        return
    methods = tuple(m for m in ("final", "own", "cross", "combined", "self_consistency", "p_true")
                    if m in (*metrics.available_methods(manifest), "self_consistency", "p_true"))  # E8: no cross without a peer
    rows = list(fixed.values())
    _, assessment = metrics.dev_split(rows)
    write_json(args.output / "comparison.json", {
        "scores": metrics.study(rows, methods, calibrate=True),
        "answer_auroc": {method: metrics.auroc([
            (score, row["right"]) for row in assessment if (score := metrics.score_of(row, method)) is not None
        ]) for method in methods},
        "baseline_cross_cost_per_item": {
            field: sum(row["cost"].get(f"cross_{field}", 0) for row in rows) / len(rows)
            for field in ("scoring_calls", "scoring_tokens", "input_tokens", "batch_seconds_share")
        },
        "incremental_cost_per_item": {
            method: {key: value / len(cases) for key, value in costs.items()}
            for method, costs in (("self_consistency", sample_cost), ("p_true", review_cost))
        },
        "evaluation_seconds": time.perf_counter() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("u2", "translator", "solver", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--task", choices=sorted(inference.u.TASKS), required=True)
    parser.add_argument("--run", default="full", help="the evaluation folder under --u2 that made the fixed answers")
    parser.add_argument("--mixed-adapter-layouts", action="store_true",
                        help="translator and solver have different LoRA layouts (E2-d's rank-32 translator)")
    parser.add_argument("--all-theory", action="store_true",
                        help="score ProofWriter's code-produced Unknown answers by the all-theory rule (E10 protocol)")
    parser.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    parser.add_argument("--model", default="0.8b")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    run(parser.parse_args())
