"""Generate the seed and continuation jobs for E1-a, E1-b and E1-d."""
import argparse
from pathlib import Path

from slm_decomposition.common import read_json, write_json


def build(data, asset_run, output):
    settings = read_json(data / "manifest.json")
    shared = f"{{runs}}/{asset_run}"
    jobs = {}
    for role, seeds in (("reader", settings["seeds"]), ("decomposer", settings["seeds"]), ("whole", [17])):
        entry = settings["roles"][role]
        total, midpoint = entry["updates"], entry["midpoint"]
        ends = {"reader": [midpoint, total], "decomposer": [total],
                "whole": [total // 3, 2 * total // 3, total]}[role]
        for seed in seeds:
            previous = None
            for part, end in enumerate(ends, 1):
                name = f"e1-{role}-s{seed}-p{part}"
                cmd = ["python", "-m", "slm_decomposition.train", "--model", "0.8b",
                       "--config", f"{shared}/{role}.yaml", "--data", f"{shared}/{role}.json.gz",
                       "--seed", str(seed), "--output", "{out}/adapter"]
                if role == "whole":
                    cmd += ["--stop-after", str(total)]
                if end < total:
                    cmd += ["--segment-end", str(end)]
                if previous:
                    cmd += ["--resume-state", f"{{runs}}/{previous}/out/adapter/train-state.pt"]
                if (0 if part == 1 else ends[part - 2]) < midpoint <= end:
                    cmd += ["--save-at", str(midpoint)]
                spec = {
                    "run_id": name, "stage": "E1", "image": "kernels", "expected_output_gb": 0.25,
                    "purpose": f"MuSiQue {role} seed {seed}, global optimizer updates through {end}/{total}.",
                    "steps": [cmd],
                }
                write_json(output / f"{name}.json", spec)
                hours = {"reader": 30, "decomposer": 7, "whole": 40}[role]
                jobs[name] = {"gpus": 1, "walltime": f"{hours:02d}:00:00", "after": previous}
                previous = name
    write_json(output / "jobs.json", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--asset-run", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.asset_run, args.output)
