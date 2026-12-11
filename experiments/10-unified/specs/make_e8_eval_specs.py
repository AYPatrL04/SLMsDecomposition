"""Run spec for E8's Gemma pipeline evaluation (A6000, kernels image, development panels).

e8-gemma-eval-a6000-1: the Gemma 3 1B translator (e8-gemma-train-a40-1, the final version's recipe: E2-d mixture,
rank 32, 10,000 updates, seed 17) and the Gemma step solver (e8-gemma-solver-a6000-1, the first version's recipe,
3,576 updates) run through the frozen hybrid pipeline on the five development panels (make_u_eval.py, the same
panels as the Qwen final version's runs), at each of the translator's checkpoints (2,500 / 5,000 / 7,500 / final),
with --reject-caps and per-role LoRA layouts exactly as E2-d (e2-capacity-eval-1). The checkpoint is chosen by the
final version's rule (unified_metrics select-checkpoint). The base model comes from the E8 config's gemma1b entry
(pinned revision) through the E8 loader overlay; E10's frozen src/ and configs/ are unchanged.

Read out on the Mac against the Gemma whole-question controls (e8-gemma-b3[cot]-*) and the Qwen final version
(runs/a6000/e3e5-e2d-a6000-1, same panels, same GPU type).

    python3 experiments/10-unified/specs/make_e8_eval_specs.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRANSLATOR = "runs/a40/e8-gemma-train-a40-1/out/translator"
CHECKPOINTS = {"ck2500": f"{TRANSLATOR}/seg-03/checkpoint-2500.pt", "ck5000": f"{TRANSLATOR}/seg-05/checkpoint-5000.pt",
               "ck7500": f"{TRANSLATOR}/seg-08/checkpoint-7500.pt", "final": f"{TRANSLATOR}/seg-10/adapter.pt"}
SOLVER = "runs/a6000/e8-gemma-solver-a6000-1/out/solver/adapter.pt"
E8 = "experiments/10-unified/e8"


def spec():
    steps = [["python", "experiments/10-unified/analysis/make_u_eval.py", "--output", "{out}/panels"]]
    for name in CHECKPOINTS:
        steps.append(["python", "-m", "slm_decomposition.unified_eval", "--inputs", "{out}/panels/inputs.json.gz",
                      "--reject-caps", "--config", "{out}/configs/unified-translator-gemma.yaml", "--model", "gemma1b",
                      "--translator", f"{{out}}/weights/translator-{name}.pt", "--solver", "{out}/weights/solver.pt",
                      "--output", f"{{out}}/{name}", "--mixed-adapter-layouts"])
    steps.append(["python", "-m", "slm_decomposition.unified_metrics", "select-checkpoint", "--inputs",
                  "{out}/panels/inputs.json.gz", "--references", "{out}/panels/references.json.gz",
                  "--output", "{out}/selected.json",
                  *[x for name in CHECKPOINTS
                    for x in ("--candidate", f"{name}={{out}}/{name}={{out}}/weights/translator-{name}.pt")]])
    inputs = {"code/src/slm_decomposition/model.py": f"{E8}/overlay/model.py",
              "out/configs/unified-translator-gemma.yaml": f"{E8}/configs/unified-translator-gemma.yaml",
              "out/weights/solver.pt": SOLVER,
              "code/experiments/10-unified/analysis/make_u_eval.py": "experiments/10-unified/analysis/make_u_eval.py"}
    inputs.update({f"out/weights/translator-{name}.pt": path for name, path in CHECKPOINTS.items()})
    return {
        "run_id": "e8-gemma-eval-a6000-1", "stage": "E8", "image": "kernels", "expected_output_gb": 2.5,
        "purpose": ("E8 (FUTURE_EXPERIMENTS.md), development: the Gemma 3 1B translator (final version's recipe) and "
                    "step solver through the frozen hybrid pipeline on the five development panels, at checkpoints "
                    "2,500/5,000/7,500/final, checkpoint chosen by the final version's rule; compared on the Mac "
                    "with the Gemma whole-question controls and the Qwen final version. Gemma-derived weights: "
                    "never committed."),
        "inputs": inputs, "steps": steps}


if __name__ == "__main__":
    s = spec()
    (HERE / f"{s['run_id']}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(s["run_id"], len(s["steps"]), "steps")
