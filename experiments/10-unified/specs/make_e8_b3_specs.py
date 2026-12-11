"""E8 run specs: Gemma 3 1B whole-question fine-tunes, direct (B3) and reasoning first (B3-CoT), MathGAP and MedCalc.

The Qwen B3 and B3-CoT recipes unchanged except the base model: the same training questions and targets
(runs/v100/e4-b3-*-s17-1/out/train, runs/local/future-e4-cot), rank-16 LoRA on attention, the same planned updates
(1,966 MathGAP, 654 MedCalc), sequence limits, seed 17 and output caps (direct: e4_whole_sft CAPS; reasoning first:
4,096 MathGAP, 3,645 MedCalc), the final adapter scored on the development panels (the Qwen runs' panel, inputs
SHA-256 99bea1b3...). Every example fits its sequence limit under Gemma's tokenizer (checked December 8: longest
3,758 tokens, reasoning-first MedCalc, limit 8,192). Training runs in resumable segments short enough for 1-hour
A40 jobs. Code: the E8 loader overlay (model.py) and an overlay of e4_whole_sft.py that also accepts --model gemma1b.

    python3 experiments/10-unified/specs/make_e8_b3_specs.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E8 = "experiments/10-unified/e8"
DATA = {("direct", "quantity"): "runs/v100/e4-b3-quantity-s17-1/out/train/quantity.json.gz",
        ("direct", "calculator"): "runs/v100/e4-b3-calculator-s17-1/out/train/calculator.json.gz",
        ("cot", "quantity"): "runs/local/future-e4-cot/quantity.json.gz",
        ("cot", "calculator"): "runs/local/future-e4-cot/calculator.json.gz"}
UPDATES = {"quantity": 1966, "calculator": 654}
SEGMENT = {"quantity": 400, "calculator": 200}
COT_CAP = {"quantity": 4096, "calculator": 3645}
MIDPOINT = {("cot", "quantity"): 983, ("cot", "calculator"): 327}  # the Qwen B3-CoT runs' saved midpoints


def spec(arm, task):
    run = f"e8-gemma-b3{'cot' if arm == 'cot' else ''}-{task}-a40-1"
    train = ["python", "-m", "slm_decomposition.train", "--config", f"{{out}}/train/{task}.yaml", "--model", "gemma1b",
             "--data", f"{{out}}/train/{task}.json.gz", "--seed", "17"]
    ends = list(range(SEGMENT[task], UPDATES[task], SEGMENT[task]))
    steps, previous = [], None
    for k, end in enumerate(ends + [None], 1):
        out = "{out}/adapter" if end is None else f"{{out}}/seg-{k:02d}"
        step = train + ["--output", out]
        if end is not None:
            step += ["--segment-end", str(end)]
        if previous:
            step += ["--resume-state", f"{previous}/train-state.pt"]
        mid = MIDPOINT.get((arm, task))
        if mid and (previous is None or int(previous.rsplit("-", 1)[1]) * SEGMENT[task] < mid) and (end is None or mid < end):
            step += ["--save-at", str(mid)]
        steps.append(step)
        previous = out
    evaluation = ["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", task, "--panels",
                  "{out}/panels", "--config", f"{{out}}/train/{task}.yaml", "--adapter", "{out}/adapter/adapter.pt",
                  "--model", "gemma1b", "--arm", arm, "--output", "{out}/eval"]
    if arm == "cot":
        evaluation += ["--max-tokens", str(COT_CAP[task])]
    steps.append(evaluation)
    return {
        "run_id": run, "stage": "E8", "image": "kernels", "expected_output_gb": 0.3,
        "purpose": (f"E8, Gemma 3 1B {'B3-CoT (reasoning first)' if arm == 'cot' else 'B3 (direct answer)'} on {task}: the "
                    f"Qwen recipe unchanged except the base model ({UPDATES[task]} updates, seed 17, segments of "
                    f"{SEGMENT[task]}), scored on the development panel; the matched whole-question control for E8."),
        "inputs": {
            "code/src/slm_decomposition/model.py": f"{E8}/overlay/model.py",
            "code/experiments/10-unified/analysis/e4_whole_sft.py": f"{E8}/overlay/e4_whole_sft.py",
            "code/experiments/10-unified/analysis/e4_frozen_dev.py": "experiments/10-unified/analysis/e4_frozen_dev.py",
            "code/experiments/10-unified/analysis/make_u1.py": "experiments/10-unified/analysis/make_u1.py",
            f"out/train/{task}.json.gz": DATA[(arm, task)],
            f"out/train/{task}.yaml": f"{E8}/configs/b3-{arm}-{task}-gemma.yaml",
            "out/panels/inputs.json.gz": "runs/v100/u1-v100-eval-1/out/panels/inputs.json.gz",
            "out/panels/references.json.gz": "runs/v100/u1-v100-eval-1/out/panels/references.json.gz"},
        "steps": steps}


if __name__ == "__main__":
    for arm in ("direct", "cot"):
        for task in ("quantity", "calculator"):
            s = spec(arm, task)
            (HERE / f"{s['run_id']}.json").write_text(json.dumps(s, indent=1) + "\n")
            print(s["run_id"], len(s["steps"]), "steps")
