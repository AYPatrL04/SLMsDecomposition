"""Write the B3-CoT run specs (FUTURE_EXPERIMENTS E4, "B3-CoT").

V100 cluster (the matched comparison with U1 and B3, which ran there): one training run per task, then three
evaluation shards per task as separate small runs that start after their training job; the shards are merged
locally with `e4_whole_sft.py merge`. A6000 GPU 1 (early read, December 5 until about 7 am): one run that trains
and scores each task in turn, fastest first, against the A6000 U1, B3 and E2-d results.

    python experiments/10-unified/specs/make_b3cot_specs.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPECS = ROOT / "experiments" / "10-unified" / "specs"
DATA = "runs/local/future-e4-cot"
TASKS = ("kinship", "calculator", "rules", "quantity")  # fastest first
UPDATES = {"quantity": 1966, "kinship": 1285, "rules": 1985, "calculator": 654}
CAP = {"quantity": 4096, "kinship": 2048, "rules": 2048, "calculator": 3645}  # MathGAP dev chains run to 32 steps
SHARDS = 3
SEGMENTED = {"quantity": 983}  # trained as two V100 jobs of about 2 h (one 4 h job was scheduled a day later)
CODE = {f"code/experiments/10-unified/analysis/{n}": f"experiments/10-unified/analysis/{n}"
        for n in ("e4_whole_sft.py", "e4_frozen_dev.py", "make_u1.py")}
PURPOSE = ("B3-CoT: the 0.8B fine-tuned on gold step-by-step reasoning before the answer, with B3's source parents and "
           "update budget (FUTURE_EXPERIMENTS E4).")


def train_step(task, out):
    return ["python", "-m", "slm_decomposition.train", "--config", f"{out}/train/{task}.yaml", "--model", "0.8b",
            "--data", f"{out}/train/{task}.json.gz", "--output", f"{out}/adapter", "--save-at", str(UPDATES[task] // 2)]


def eval_step(task, train, panels, output, shard=0, shards=1):
    return ["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", task, "--panels", panels,
            "--config", f"{train}/train/{task}.yaml", "--adapter", f"{train}/adapter/adapter.pt", "--arm", "cot",
            "--max-tokens", str(CAP[task]), "--shard", str(shard), "--shards", str(shards), "--output", output]


def data_inputs(task):
    return {f"out/train/{task}.json.gz": f"{DATA}/{task}.json.gz", f"out/train/{task}.yaml": f"{DATA}/{task}.yaml",
            "out/train/manifest.json": f"{DATA}/manifest.json"}


def main():
    written = []
    for task in TASKS:
        run = f"e4-b3cot-{task}-s17-1"
        if task in SEGMENTED:
            first, run = f"e4-b3cot-{task}-s17-seg1", f"e4-b3cot-{task}-s17-seg2"
            middle = SEGMENTED[task]
            written.append((first, {
                "run_id": first, "stage": "E4", "image": "base", "expected_output_gb": 0.3,
                "purpose": f"{PURPOSE} Training for {task}, first segment: updates 1-{middle} of {UPDATES[task]}, "
                           f"saving the training state for {run}.",
                "inputs": data_inputs(task),
                "steps": [train_step(task, "{out}") + ["--segment-end", str(middle)]]}))
            source = f"{{runs}}/{first}/out"
            written.append((run, {
                "run_id": run, "stage": "E4", "image": "base", "expected_output_gb": 0.3,
                "purpose": f"{PURPOSE} Training for {task}, second segment: updates {middle + 1}-{UPDATES[task]}, "
                           f"resumed from {first}; scored by e4-b3cot-{task}-eval-1..{SHARDS}.",
                "inputs": data_inputs(task),
                "steps": [train_step(task, "{out}") + ["--resume-state", f"{source}/adapter/train-state.pt"]]}))
        else:
            written.append((run, {
                "run_id": run, "stage": "E4", "image": "base", "expected_output_gb": 0.3,
                "purpose": f"{PURPOSE} Training for {task} ({UPDATES[task]} updates, checkpoint at the midpoint); "
                           f"scored by e4-b3cot-{task}-eval-1..{SHARDS}.",
                "inputs": data_inputs(task), "steps": [train_step(task, "{out}")]}))
        for k in range(SHARDS):
            name = f"e4-b3cot-{task}-eval-{k + 1}"
            written.append((name, {
                "run_id": name, "stage": "E4", "image": "base", "expected_output_gb": 0.05,
                "purpose": f"{PURPOSE} Scores shard {k} of {SHARDS} of the {task} V100 dev panel with the adapter from {run}.",
                "inputs": CODE,
                "steps": [eval_step(task, f"{{runs}}/{run}/out", "{runs}/u1-v100-eval-1/out/panels",
                                    f"{{out}}/eval/part-{k}", k, SHARDS)]}))
    inputs = dict(CODE, **{"out/panels/inputs.json.gz": "runs/a6000/e2-capacity-eval-1/out/panels/inputs.json.gz",
                           "out/panels/references.json.gz": "runs/a6000/e2-capacity-eval-1/out/panels/references.json.gz"})
    steps = []
    for task in TASKS:
        inputs.update({k.replace("out/train/", f"out/{task}/train/"): v for k, v in data_inputs(task).items()})
        steps += [train_step(task, f"{{out}}/{task}"),
                  eval_step(task, f"{{out}}/{task}", "{out}/panels", f"{{out}}/{task}/eval")]
    written.append(("e4-b3cot-a6000-1", {
        "run_id": "e4-b3cot-a6000-1", "stage": "E4", "image": "kernels", "expected_output_gb": 1.2,
        "purpose": f"{PURPOSE} Early read on A6000 GPU 1: train and score each task in turn (CLUTRR, MedCalc, "
                   "ProofWriter, MathGAP) on the A6000 dev panels, for comparison with the A6000 U1, B3 and E2-d results.",
        "inputs": inputs, "steps": steps}))
    for name, spec in written:
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print("\n".join(name for name, _ in written))


if __name__ == "__main__":
    main()
