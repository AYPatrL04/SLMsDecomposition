"""Build an E2 checkpoint sweep and paired, same-platform comparisons."""
import argparse
from pathlib import Path

from slm_decomposition.common import write_json


TASKS = {"quantity": "a", "kinship": "a", "rules": "b", "calculator": "b"}
TRANSLATOR = "runs/v100/u1-sweep-solvers-1/out/selected-translator.pt"
SOLVER = "runs/v100/u1-sweep-solvers-1/out/selected-solver.pt"


def build(output, variant):
    action = variant == "action"
    train = "e2-action-s17-v100-1" if action else "e2-capacity-s17-1"
    name = f"e2-{variant}-eval-1"
    checkpoints = (1000, 2000, 3000, 4000) if action else (2500, 5000, 7500)
    paths = {f"ck{n}": f"{{runs}}/{train}/out/translator/checkpoint-{n}.pt" for n in checkpoints}
    paths["final"] = f"{{runs}}/{train}/out/translator/adapter.pt"
    evaluation = ["python", "-m", "slm_decomposition.unified_eval",
                  "--inputs", "{out}/panels/inputs.json.gz", "--reject-caps"]
    inputs = {}
    if action:
        translator, solver = (f"{{runs}}/u1-sweep-solvers-1/out/selected-{role}.pt"
                              for role in ("translator", "solver"))
    else:
        translator, solver = "{out}/weights/u1-translator.pt", "{out}/weights/u1-solver.pt"
        inputs = {"out/weights/u1-translator.pt": TRANSLATOR, "out/weights/u1-solver.pt": SOLVER}
    steps = [["python", "experiments/10-unified/analysis/make_u_eval.py", "--output", "{out}/panels"]]
    for candidate, weights in paths.items():
        steps.append([*evaluation, "--translator", weights, "--solver", solver, "--output", f"{{out}}/{candidate}",
                      *(["--action-fields"] if action else ["--mixed-adapter-layouts"])])
    selection = ["python", "-m", "slm_decomposition.unified_metrics", "select-checkpoint",
                 "--inputs", "{out}/panels/inputs.json.gz", "--references", "{out}/panels/references.json.gz",
                 "--output", "{out}/selected.json"]
    for candidate, weights in paths.items():
        selection += ["--candidate", f"{candidate}={{out}}/{candidate}={weights}"]
    first_control = len(steps) + 1
    steps.append([*evaluation, "--translator", translator, "--solver", solver, "--output", "{out}/u1"])
    for task, group in TASKS.items():
        weights = f"u1-baselines-{group}-1/out/weights/{task}.pt"
        if action:
            path = "{runs}/" + weights
        else:
            inputs[f"out/weights/{task}.pt"] = "runs/v100/" + weights
            path = f"{{out}}/weights/{task}.pt"
        steps.append([*evaluation, "--arm", "task_specific", "--tasks", task, "--translator", path,
                      "--output", f"{{out}}/task-specific-{task}"])
    steps.append(selection)
    report = ["python", "experiments/10-unified/analysis/score_e2.py", "--root", "{out}",
              "--output", "{out}/comparison.json", "--baseline", "u1={out}/u1",
              *(["--action-fields"] if action else [])]
    for task in TASKS:
        report += ["--baseline", f"task-specific-{task}={{out}}/task-specific-{task}"]
    steps.append(report)
    deps = {str(i): [1] for i in range(2, len(steps) - 1)}
    deps[str(len(steps) - 1)] = list(range(2, first_control))
    deps[str(len(steps))] = list(range(first_control, len(steps)))
    write_json(output / f"{name}.json", {"run_id": name, "stage": "E2", "image": "kernels", "inputs": inputs,
               "expected_output_gb": 4.0, "purpose": f"E2 {variant} sweep with matched U1 and four task-specific controls.",
               "steps": steps, "after": deps})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("action", "capacity"), required=True)
    args = parser.parse_args()
    build(args.output, args.variant)
