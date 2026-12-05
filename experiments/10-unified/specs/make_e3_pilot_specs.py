"""Generate one independent standard-uncertainty pilot job per U2 development task."""
import argparse
from pathlib import Path

from slm_decomposition.common import write_json


def build(output):
    walltimes = {"quantity": "14:00:00", "kinship": "05:00:00", "rules": "02:30:00",
                 "calculator": "04:00:00", "hops": "02:30:00"}
    jobs = {}
    for task, limit in walltimes.items():
        name = f"e3-u1-{task}-pilot-1"
        jobs[name] = {"gpus": 1, "walltime": limit, "after": []}
        write_json(output / f"{name}.json", {
            "run_id": name, "stage": "E3", "image": "kernels", "expected_output_gb": 1.5,
            "purpose": f"Score eight-sample agreement and whole-answer P(True) on fixed U2 {task} answers.",
            "steps": [[
                "python", "experiments/10-unified/analysis/e3_uncertainty_pilot.py",
                "--task", task, "--u2", "{runs}/u2-v100-eval-1/out",
                "--translator", "{runs}/u1-sweep-solvers-1/out/selected-translator.pt",
                "--solver", "{runs}/u1-sweep-solvers-1/out/selected-solver.pt", "--output", "{out}/uncertainty",
            ]],
        })
    write_json(output / "jobs.json", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
