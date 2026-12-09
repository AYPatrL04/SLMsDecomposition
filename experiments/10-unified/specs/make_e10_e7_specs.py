"""Run specs for E10's E7 addendum (2WikiMultiHopQA held out; user, December 8, 2026). V100, blind inputs only.

e10-e7-s17 / e10-e7-s2: the E7 pipeline answering with one seed's decomposer and reader, cross-scored by the other
seed's (as on development data), then 8-sample self-consistency on its fixed answers (the ranking test's comparator).
e10-e7-b3cot: the matched whole-question 0.8B (E7-B3-CoT recipe: the pipeline's 8,000 training questions with gold
hops written first, 2,000 updates, seed 17) trained on the V100 as E10_PREREGISTRATION.md asks, then run on the panel.

    python3 experiments/10-unified/specs/make_e10_e7_specs.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PURPOSE = ("E10 E7 addendum (docs/E10_PREREGISTRATION.md; freeze receipt experiments/10-unified/e10/freeze.json, "
           "amendment 4): held-out 2WikiMultiHopQA, 1,000 questions, blind. ")
CODE = {f"code/experiments/10-unified/analysis/{n}.py": f"experiments/10-unified/analysis/{n}.py"
        for n in ("e3_uncertainty_pilot", "e4_whole_sft", "e4_frozen_dev", "e4_formal", "make_u1")}
PANEL = {"out/panels/inputs.json.gz": "data/e10/e7/inputs.json.gz"}
ADAPTER = "runs/v100/e7-{role}-s{seed}-1/out/adapter/adapter.pt"


def pipeline(seed):
    peer = 2 if seed == 17 else 17
    weights = {f"out/weights/{name}.pt": ADAPTER.format(role=role, seed=s)
               for name, role, s in (("decomposer", "dec", seed), ("reader", "read", seed),
                                     ("peer-decomposer", "dec", peer), ("peer-reader", "read", peer))}
    return {
        "run_id": f"e10-e7-s{seed}", "stage": "E10", "image": "kernels", "expected_output_gb": 1.0,
        "purpose": PURPOSE + f"The E7 pipeline answering with seed {seed}'s decomposer and reader, cross-scored by "
                             f"seed {peer}'s, then 8-sample self-consistency on its fixed answers.",
        "inputs": {**PANEL, **CODE, **weights},
        "steps": [
            ["python", "-m", "slm_decomposition.unified_eval", "--reject-caps", "--inputs", "{out}/panels/inputs.json.gz",
             "--arm", "hybrid", "--tasks", "hops", "--output", "{out}/hybrid/hops",
             "--translator", "{out}/weights/decomposer.pt", "--solver", "{out}/weights/reader.pt",
             "--peer-translator", "{out}/weights/peer-decomposer.pt", "--peer-solver", "{out}/weights/peer-reader.pt"],
            ["python", "experiments/10-unified/analysis/e3_uncertainty_pilot.py", "--task", "hops", "--u2", "{out}",
             "--run", "hybrid/hops", "--translator", "{out}/weights/decomposer.pt", "--solver", "{out}/weights/reader.pt",
             "--output", "{out}/sc/hops"]]}


def b3cot():
    whole = "runs/local/future-e7/train-whole"
    return {
        "run_id": "e10-e7-b3cot", "stage": "E10", "image": "kernels", "expected_output_gb": 0.3,
        "purpose": PURPOSE + "The matched whole-question 0.8B with gold hops written first (E7-B3-CoT recipe, seed 17, "
                             "2,000 updates), trained on the V100, then 512-token answers; scored on its whole output.",
        "inputs": {**PANEL, **CODE, "out/train/manifest.json": f"{whole}/manifest.json",
                   "out/train/cot.json.gz": f"{whole}/cot.json.gz", "out/train/cot.yaml": f"{whole}/cot.yaml"},
        "steps": [
            ["python", "-m", "slm_decomposition.train", "--config", "{out}/train/cot.yaml", "--model", "0.8b",
             "--data", "{out}/train/cot.json.gz", "--output", "{out}/cot/adapter", "--seed", "17"],
            ["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", "hops", "--panels",
             "{out}/panels", "--config", "{out}/train/cot.yaml", "--adapter", "{out}/cot/adapter/adapter.pt",
             "--arm", "cot", "--max-tokens", "512", "--shard", "0", "--shards", "1", "--output", "{out}/cot/eval"]]}


if __name__ == "__main__":
    for spec in (pipeline(17), pipeline(2), b3cot()):
        (HERE / f"{spec['run_id']}.json").write_text(json.dumps(spec, indent=1) + "\n")
        print(spec["run_id"])
