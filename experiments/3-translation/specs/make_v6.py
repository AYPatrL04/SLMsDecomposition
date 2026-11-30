"""Write the stage files of plan Section 21 (V6: 8 and 16 seeded samples per translator).

V100-cluster study (one server): test3 (fresh) and dev. Generation is spread over several jobs, one stage each
(v6-<split>-g<i>); one scoring stage per split (v6-<split>-score) reads all of them through {runs} and starts
only after they all succeed (launch --after). Dev reuses the the V100 cluster greedy and samples 1-4 of run v4-dev-1.
A6000-server study: dev and release-gen, samples 5-16 on top of run v4-release-1, all in one run on GPU 0.

    python3 experiments/3-translation/specs/make_v6.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTERS = {"out/adapters/clutrr-0.8b-final.pt": "runs/a6000/x2-translate-2/out/clutrr-0.8b/adapter.pt",
            "out/adapters/clutrr-4b-update-100.pt": "runs/a6000/x2-translate-2/out/clutrr-4b/checkpoint-100.pt"}
ADAPTER = {"4b": "{out}/adapters/clutrr-4b-update-100.pt", "0.8b": "{out}/adapters/clutrr-0.8b-final.pt"}
SIZES = ("4b", "0.8b")
FOLDERS = ["greedy"] + [f"sample{k}" for k in range(1, 17)]


def generate(split, folder, size):
    cmd = ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "clutrr", "--config", "configs/clutrr.yaml",
           "--model", size, "--adapter", ADAPTER[size], "--inputs", f"data/clutrr/{split}.inputs.json.gz",
           "--output", f"{{out}}/{split}/{folder}/{size}"]
    return cmd + (["--sample", folder[len("sample"):]] if folder != "greedy" else [])


def scoring(split, where, shards):
    """units (all 34 candidate files), V0, then log-probabilities split into shards; `where[(folder, size)]` is the path."""
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", split]
    for size in ("0.8b", "4b"):
        for folder in FOLDERS:
            units += ["--source", f"{size}={where[(folder, size)]}/outputs.json"]
    units += ["--output", f"{{out}}/{split}/units"]
    steps = [units, ["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", f"{{out}}/{split}/scores/v0",
                     "--limit-files", f"{{out}}/{split}/units/units-clutrr-{split}.json.gz"]]
    for size in SIZES:
        for i in range(1, shards[size] + 1):
            steps.append(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size,
                          "--adapter-clutrr", ADAPTER[size], "--adapter-medcalc", ADAPTER[size],
                          "--output", f"{{out}}/{split}/scores/logprob",
                          "--limit-files", f"{{out}}/{split}/units/units-clutrr-{split}.json.gz", "--shard", f"{i}/{shards[size]}"])
    return steps


def write(spec):
    (HERE / f"{spec['run_id'][:-2]}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(spec["run_id"], len(spec["steps"]), "steps")


def v100_split(split, folders, jobs, shards, extra_inputs=None, reuse=None):
    """Generation jobs (all steps independent: 4B first, then 0.8B, dealt round-robin) and the scoring job."""
    where = dict(reuse or {})
    tasks = {size: [f for f in folders] for size in SIZES}
    for j in range(jobs):
        run = f"v6-{split}-g{j + 1}-1"
        steps = []
        for size in SIZES:
            for folder in tasks[size][j::jobs]:
                steps.append(generate(split, folder, size))
                where[(folder, size)] = f"{{runs}}/{run}/out/{split}/{folder}/{size}"
        write({"run_id": run, "stage": "V6", "image": "base", "expected_output_gb": 0.1,
               "purpose": f"Plan Section 21 (V6) on the V100 cluster, CLUTRR {split}: generation job {j + 1} of {jobs} "
                          f"(greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators). No training.",
               "inputs": dict(ADAPTERS), "after": {str(i): [] for i in range(1, len(steps) + 1)}, "steps": steps})
    steps = scoring(split, where, shards)
    write({"run_id": f"v6-{split}-score-1", "stage": "V6", "image": "base", "expected_output_gb": 0.3,
           "purpose": f"Plan Section 21 (V6) on the V100 cluster, CLUTRR {split}: scoring units, V0 and translator "
                      f"log-probabilities (sharded) for greedy + 16 samples of each translator, read from runs "
                      f"v6-{split}-g1..g{jobs} (and v4-dev-1's uploaded outputs for dev). No training.",
           "inputs": dict(ADAPTERS, **(extra_inputs or {})),
           "after": {"2": [1], **{str(i): [1] for i in range(3, len(steps) + 1)}}, "steps": steps})


def main():
    new = [f"sample{k}" for k in range(5, 17)]
    v100_split("test3", FOLDERS, 6, {"4b": 6, "0.8b": 3})
    reused = {}
    extra = {}
    for folder in FOLDERS[:5]:
        for size in SIZES:
            extra[f"out/dev/{folder}/{size}/outputs.json"] = f"runs/v100/v4-dev-1/out/dev/{folder}/{size}/outputs.json"
            reused[(folder, size)] = f"{{out}}/dev/{folder}/{size}"
    v100_split("dev", new, 2, {"4b": 3, "0.8b": 2}, extra, reused)

    # The A6000 server: one run on GPU 0 (one lane), dev and release-gen; greedy + samples 1-4 from v4-release-1
    inputs, steps = dict(ADAPTERS), []
    for split in ("dev", "release-gen"):
        for folder in FOLDERS[:5]:
            for size in SIZES:
                inputs[f"out/{split}/{folder}/{size}/outputs.json"] = \
                    f"runs/a6000/v4-release-1/out/{split}/{folder}/{size}/outputs.json"
    after = {}
    for split in ("dev", "release-gen"):
        first = len(steps) + 1
        for size in SIZES:
            for folder in new:
                steps.append(generate(split, folder, size))
                after[str(len(steps))] = []
        gen = list(range(first, len(steps) + 1))
        score = scoring(split, {(f, s): f"{{out}}/{split}/{f}/{s}" for f in FOLDERS for s in SIZES}, {"4b": 1, "0.8b": 1})
        for k, st in enumerate(score):
            steps.append([x for x in st if x not in ("--shard", "1/1")])
            after[str(len(steps))] = gen if k == 0 else [len(steps) - k]
    write({"run_id": "v6-release-1", "stage": "V6", "image": "kernels", "expected_output_gb": 0.6,
           "purpose": "Plan Section 21 (V6) on the A6000 server (GPU 0), CLUTRR dev and the release's generalisation sets: "
                      "seeded samples 5-16 of the X2-2 translators on top of run v4-release-1's greedy and samples 1-4; "
                      "scoring units, V0 and translator log-probabilities for all 34 candidates. The whole study stays "
                      "on the A6000 server. No training.",
           "inputs": inputs, "after": after, "steps": steps})


if __name__ == "__main__":
    main()
