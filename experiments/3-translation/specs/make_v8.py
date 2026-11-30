"""Write the stage files of plan Section 27 (HY: rules first, neural fallback, on test4).

V100-cluster study (one server): greedy and seeded samples 1-8 of both X2-2 translators on test4, spread over 3 generation
jobs (all steps independent), then one scoring job (units for all 18 candidates, V0, log-probabilities in shards) that
reads them through {runs} and starts only after they all succeed. The rules run on the Mac.

    python3 experiments/3-translation/specs/make_v8.py
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_v6 as v6  # noqa: E402

HERE = Path(__file__).resolve().parent
SPLIT = "test4"
FOLDERS = ["greedy"] + [f"sample{k}" for k in range(1, 9)]
JOBS = 3
SHARDS = {"4b": 3, "0.8b": 2}


def main():
    where = {}
    for j in range(JOBS):
        run = f"v8-{SPLIT}-g{j + 1}-1"
        steps = []
        for size in v6.SIZES:  # 4B first, then 0.8B, dealt round-robin
            for folder in FOLDERS[j::JOBS]:
                steps.append(v6.generate(SPLIT, folder, size))
                where[(folder, size)] = f"{{runs}}/{run}/out/{SPLIT}/{folder}/{size}"
        v6.write({"run_id": run, "stage": "HY", "image": "base", "expected_output_gb": 0.05,
                  "purpose": f"Plan Section 27 (HY) on the V100 cluster, CLUTRR {SPLIT}: generation job {j + 1} of {JOBS} (greedy and "
                             f"seeded samples 1-8, T=0.7, top-p 0.95, of the X2-2 translators). No training.",
                  "inputs": dict(v6.ADAPTERS), "after": {str(i): [] for i in range(1, len(steps) + 1)}, "steps": steps})
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", SPLIT]
    for size in ("0.8b", "4b"):
        for folder in FOLDERS:
            units += ["--source", f"{size}={where[(folder, size)]}/outputs.json"]
    units += ["--output", f"{{out}}/{SPLIT}/units"]
    limit = ["--limit-files", f"{{out}}/{SPLIT}/units/units-clutrr-{SPLIT}.json.gz"]
    steps = [units, ["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", f"{{out}}/{SPLIT}/scores/v0"] + limit]
    for size in v6.SIZES:
        for i in range(1, SHARDS[size] + 1):
            steps.append(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size,
                          "--adapter-clutrr", v6.ADAPTER[size], "--adapter-medcalc", v6.ADAPTER[size],
                          "--output", f"{{out}}/{SPLIT}/scores/logprob"] + limit + ["--shard", f"{i}/{SHARDS[size]}"])
    v6.write({"run_id": f"v8-{SPLIT}-score-1", "stage": "HY", "image": "base", "expected_output_gb": 0.2,
              "purpose": f"Plan Section 27 (HY) on the V100 cluster, CLUTRR {SPLIT}: scoring units, V0 and translator log-probabilities "
                         f"(sharded) for greedy + 8 samples of each translator, read from runs v8-{SPLIT}-g1..g{JOBS}. No training.",
              "inputs": dict(v6.ADAPTERS), "after": {"2": [1], **{str(i): [1] for i in range(3, len(steps) + 1)}}, "steps": steps})


if __name__ == "__main__":
    main()
