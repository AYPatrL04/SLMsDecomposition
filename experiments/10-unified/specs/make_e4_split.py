"""Separate frozen model sizes and merge the unchanged comparison on CPU."""
import argparse
from pathlib import Path

from slm_decomposition.common import read_json, write_json


def build(source, output):
    original = read_json(source)
    small, large, merge = ("e4-frozen-08b-dev-1", "e4-frozen-4b-dev-1", "e4-frozen-merge-1")
    jobs = {}
    for name, steps, gpus, hours in (
        (small, original["steps"][:2], 1, "06:00:00"),
        (large, original["steps"][2:3], 1, "09:00:00"),
    ):
        write_json(output / f"{name}.json", {
            "run_id": name, "stage": "E4", "image": original["image"], "expected_output_gb": 1.0,
            "purpose": "Independent frozen baseline jobs on the original V100 development panels.",
            "steps": steps,
        })
        jobs[name] = {"gpus": gpus, "walltime": hours, "after": []}
    paths = {"direct-0.8b": small, "cot-0.8b": small, "cot-4b": large}
    compare = original["steps"][3]
    for index, value in enumerate(compare):
        label = value.split("=", 1)[0]
        if label in paths:
            compare[index] = f"{label}={{runs}}/{paths[label]}/out/{label}"
    write_json(output / f"{merge}.json", {
        "run_id": merge, "stage": "E4", "image": "base", "expected_output_gb": 0.05,
        "purpose": "Merge the two frozen jobs with the archived U1 comparator without a GPU.",
        "steps": [compare],
    })
    jobs[merge] = {"gpus": 0, "walltime": "00:20:00", "after": [small, large]}
    write_json(output / "jobs.json", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("experiments/10-unified/specs/e4-frozen-dev.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
