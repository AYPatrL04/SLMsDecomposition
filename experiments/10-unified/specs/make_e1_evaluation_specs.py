"""Create the scheduled E1 checkpoint screens and the fit/assessment comparison."""
import argparse
from pathlib import Path

from slm_decomposition.common import read_json, write_json


def build(data, asset_run, output):
    training = read_json(data / "manifest.json")
    script = ["python", "experiments/10-unified/analysis/evaluate_e1.py"]
    baseline = "{runs}/u1-sweep-tr-b-1/out/weights"
    roles = ["--u1-translator", f"{baseline}/translator/adapter.pt",
             "--u1-solver", f"{baseline}/solver/adapter.pt"]
    panel = [*script, "split", "--source", f"{{runs}}/{asset_run}", "--output", "{out}/panels"]
    checked = {}
    jobs = {}
    for role, midpoint_part, final_part in (("reader", 1, 2), ("decomposer", 1, 1), ("whole", 2, 3)):
        mid = training["roles"][role]["midpoint"]
        seeds = training["seeds"] if role != "whole" else [17]
        for seed in seeds:
            base = f"e1-{role}-s{seed}"
            name = base + "-selection"
            parent = f"{base}-p{final_part}"
            checked[(role, seed)] = name
            steps = [panel, [*script, "select", "--panels", "{out}/panels", "--output", "{out}/evaluation",
                             "--role", role, "--midpoint", f"{{runs}}/{base}-p{midpoint_part}/out/adapter/checkpoint-{mid}.pt",
                             "--final", f"{{runs}}/{parent}/out/adapter/adapter.pt", *roles]]
            write_json(output / f"{name}.json", {"run_id": name, "stage": "E1", "image": "kernels",
                       "expected_output_gb": 0.4, "purpose": "Select the midpoint or final weights using the pinned fit half.",
                       "steps": steps})
            jobs[name] = {"gpus": 1, "walltime": "03:00:00", "after": [parent]}
    combined = "e1-cross-dev-1"
    def weights(role, seed):
        return f"{{runs}}/{checked[(role, seed)]}/out/evaluation/selected.pt"
    steps = [panel, [*script, "combine", "--panels", "{out}/panels", "--output", "{out}/evaluation",
                     *roles, "--e1-translator", weights("decomposer", 17), "--e1-solver", weights("reader", 17),
                     "--peer-translator", weights("decomposer", 2), "--peer-solver", weights("reader", 2)]]
    write_json(output / f"{combined}.json", {"run_id": combined, "stage": "E1", "image": "kernels",
               "expected_output_gb": 0.8, "purpose": "Fit cross-scored hop selection and compare on the locked assessment half.",
               "steps": steps})
    jobs[combined] = {"gpus": 1, "walltime": "08:00:00",
                      "after": [checked[(role, seed)] for role in ("reader", "decomposer") for seed in training["seeds"]]}
    write_json(output / "jobs.json", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--asset-run", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.asset_run, args.output)
