"""Write the stage files of plan Sections 23 and 24 (V100 cluster, November 28, 2026).

Section 23 (V6 on CLUTRR's released test set): seeded samples 5-16 of the X2-2 translators on `test`, on top of run
v4-test-1's greedy and samples 1-4 (same server); generation over several jobs, then one scoring job (all 34
candidates) that starts after they all succeed.

Section 24 (translator seed check): the X2-2 CLUTRR recipe with training seeds 2 and 3 (one run per seed): 0.8B full
schedule; 4B stopped at 250 with checkpoints 25, 50, 100, the stop chosen on dev as the earliest checkpoint with the
best answer accuracy on k >= 10 stories (the rule that chose X2-2's update 100); then greedy and samples 1-4 of both
translators on test3, and V0 and log-probability scoring with that seed's translators.

    python3 experiments/3-translation/specs/make_v7.py
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_v6 as v6  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIG = "configs/clutrr.yaml"
SEEDS = (2, 3)


def section23():
    new = [f"sample{k}" for k in range(5, 17)]
    reused, extra = {}, {}
    for folder in v6.FOLDERS[:5]:
        for size in v6.SIZES:
            extra[f"out/test/{folder}/{size}/outputs.json"] = f"runs/v100/v4-test-1/out/test/{folder}/{size}/outputs.json"
            reused[(folder, size)] = f"{{out}}/test/{folder}/{size}"
    v6.v100_split("test", new, 3, {"4b": 6, "0.8b": 3}, extra, reused)


def seed_run(seed):
    steps, after = [], {}

    def add(cmd, needs):
        steps.append(cmd)
        after[str(len(steps))] = sorted(needs)
        return len(steps)

    def run(size, adapter, inputs, output, sample=None):
        cmd = ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "clutrr", "--config", CONFIG, "--model", size,
               "--adapter", adapter, "--inputs", inputs, "--output", output]
        return cmd + (["--sample", str(sample)] if sample else [])

    def score(output):
        return ["python", "-m", "slm_decomposition.xtasks", "score", "--run", output,
                "--references", "data/clutrr/dev.references.json.gz"]

    train = ["python", "-m", "slm_decomposition.train", "--config", CONFIG, "--seed", str(seed)]
    t08 = add(train + ["--model", "0.8b", "--output", "{out}/clutrr-0.8b", "--save-at", "100,250"], [])
    t4 = add(train + ["--model", "4b", "--output", "{out}/clutrr-4b", "--stop-after", "250", "--save-at", "25,50,100"], [])
    d08 = add(run("0.8b", "{out}/clutrr-0.8b/adapter.pt", "data/clutrr/dev.inputs.json.gz", "{out}/clutrr-0.8b/dev-final"), [t08])
    s08 = add(score("{out}/clutrr-0.8b/dev-final"), [d08])
    candidates, scored = [], []
    for update in (25, 50, 100, 250):
        adapter = f"{{out}}/clutrr-4b/checkpoint-{update}.pt" if update != 250 else "{out}/clutrr-4b/adapter.pt"
        d = add(run("4b", adapter, "data/clutrr/dev.inputs.json.gz", f"{{out}}/clutrr-4b/dev-update-{update}"), [t4])
        scored.append(add(score(f"{{out}}/clutrr-4b/dev-update-{update}"), [d]))
        candidates += ["--candidate", f"{{out}}/clutrr-4b/dev-update-{update}={adapter}"]
    choose = add(["python", "-m", "slm_decomposition.xtasks", "choose", "--min-k", "10"] + candidates +
                 ["--output", "{out}/chosen/clutrr-4b.pt"], scored)
    adapters = {"0.8b": "{out}/clutrr-0.8b/adapter.pt", "4b": "{out}/chosen/clutrr-4b.pt"}
    gens = []
    for size, needs in (("4b", [choose]), ("0.8b", [t08])):
        for k, folder in enumerate(v6.FOLDERS[:5]):
            gens.append(add(run(size, adapters[size], "data/clutrr/test3.inputs.json.gz", f"{{out}}/test3/{folder}/{size}", k or None), needs))
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", "test3"]
    for size in ("0.8b", "4b"):
        for folder in v6.FOLDERS[:5]:
            units += ["--source", f"{size}={{out}}/test3/{folder}/{size}/outputs.json"]
    u = add(units + ["--output", "{out}/test3/units"], gens)
    limit = ["--limit-files", "{out}/test3/units/units-clutrr-test3.json.gz"]
    add(["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", "{out}/test3/scores/v0"] + limit, [u])
    for size, shards in (("4b", 3), ("0.8b", 1)):
        for i in range(1, shards + 1):
            add(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size, "--adapter-clutrr", adapters[size],
                 "--adapter-medcalc", adapters[size], "--output", "{out}/test3/scores/logprob"] + limit +
                (["--shard", f"{i}/{shards}"] if shards > 1 else []), [u])
    spec = {"run_id": f"s-seed{seed}-1", "stage": "S", "image": "base", "expected_output_gb": 0.5,
            "purpose": f"Plan Section 24 (translator seed check) on the V100 cluster: the X2-2 CLUTRR translator recipe with training "
                       f"seed {seed} (0.8B full schedule; 4B stopped at 250 updates, stop chosen on dev k>=10 from "
                       f"25/50/100/250), then greedy and 4 seeded samples of both on test3, with V0 and log-probability "
                       f"scoring. Training on CLUTRR's own training stories only.",
            "inputs": {}, "after": after, "steps": steps}
    (HERE / f"s-seed{seed}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(spec["run_id"], len(steps), "steps")


def section26():
    """Plan Section 26 (exploratory, dev only): cross-scoring and a 0.8B verifier trained on ProofWriter's own pairs."""
    pw_adapters = {"out/adapters/pw-0.8b.pt": "runs/v100/p1-translate-1/out/chosen/pw-0.8b.pt",
                   "out/adapters/pw-4b.pt": "runs/v100/p1-translate-1/out/chosen/pw-4b.pt"}
    inputs = dict(v6.ADAPTERS, **pw_adapters)
    for folder in v6.FOLDERS[:5]:
        for size in v6.SIZES:
            inputs[f"out/pw-dev/{folder}/{size}/outputs.json"] = f"runs/v100/p1-translate-1/out/dev/{folder}/{size}/outputs.json"
            inputs[f"out/clutrr-dev/{folder}/{size}/outputs.json"] = f"runs/v100/v6-dev-score-1/out/dev/{folder}/{size}/outputs.json"
    steps, after = [], {}

    def add(cmd, needs):
        steps.append(cmd)
        after[str(len(steps))] = sorted(needs)
        return len(steps)

    train = add(["python", "-m", "slm_decomposition.train", "--config", "configs/verify.yaml", "--model", "0.8b",
                 "--data", "data/verify/pw-train.json.gz", "--output", "{out}/vpw", "--save-at", "1000,2000"], [])
    units = {}
    for task, folder in (("proofwriter", "pw-dev"), ("clutrr", "clutrr-dev")):
        cmd = ["python", "-m", "slm_decomposition.verify", "units", "--task", task, "--split", "dev", "--cross"]
        for size in ("0.8b", "4b"):
            for f in v6.FOLDERS[:5]:
                cmd += ["--source", f"{size}={{out}}/{folder}/{f}/{size}/outputs.json"]
        units[task] = add(cmd + ["--output", f"{{out}}/{folder}/units"], [])
    adapter = {("proofwriter", "0.8b"): "{out}/adapters/pw-0.8b.pt", ("proofwriter", "4b"): "{out}/adapters/pw-4b.pt",
               ("clutrr", "0.8b"): v6.ADAPTER["0.8b"], ("clutrr", "4b"): v6.ADAPTER["4b"]}
    for task, folder, shards in (("proofwriter", "pw-dev", {"4b": 1, "0.8b": 1}), ("clutrr", "clutrr-dev", {"4b": 2, "0.8b": 1})):
        for size in v6.SIZES:
            for i in range(1, shards[size] + 1):
                cmd = ["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size,
                       "--adapter-clutrr", v6.ADAPTER[size], "--adapter-medcalc", v6.ADAPTER[size]]
                if task == "proofwriter":
                    cmd += ["--adapter-proofwriter", adapter[(task, size)]]
                cmd += ["--output", f"{{out}}/{folder}/scores/logprob", "--limit-files", f"{{out}}/{folder}/units/units-{task}-dev.json.gz"]
                add(cmd + (["--shard", f"{i}/{shards[size]}"] if shards[size] > 1 else []), [units[task]])
    score = ["python", "-m", "slm_decomposition.verify", "score-qwen", "--ask", "pw"]
    add(score + ["--adapter", "{out}/vpw/adapter.pt", "--output", "{out}/pw-dev/scores/vpw",
                 "--limit-files", "{out}/pw-dev/units/units-proofwriter-dev.json.gz"], [train, units["proofwriter"]])
    for name, adapter_path in (("final", "{out}/vpw/adapter.pt"), ("update-1000", "{out}/vpw/checkpoint-1000.pt"),
                               ("update-2000", "{out}/vpw/checkpoint-2000.pt")):
        add(score + ["--adapter", adapter_path, "--output", f"{{out}}/vpw-pairs/{name}", "--limit-files", "data/verify/pw-dev.json.gz"], [train])
    spec = {"run_id": "vx-dev-1", "stage": "VX", "image": "base", "expected_output_gb": 0.2,
            "purpose": "Plan Section 26 (exploratory, dev only) on the V100 cluster: (a) every dev candidate translation of CLUTRR and "
                       "ProofWriter scored by both translators (cross-scoring); (b) a 0.8B verifier trained on 23,500 pairs "
                       "built from ProofWriter's own NatLang training split (gold lines and edited lines; no translator output), "
                       "scored on ProofWriter dev candidates and on held-out dev pairs. No test data.",
            "inputs": inputs, "after": after, "steps": steps}
    (HERE / "vx-dev.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(spec["run_id"], len(steps), "steps")


def main():
    section23()
    for seed in SEEDS:
        seed_run(seed)
    section26()


if __name__ == "__main__":
    main()
