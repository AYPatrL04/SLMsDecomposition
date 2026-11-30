"""Write the stage files of plan Sections 28-30 (V100 cluster, November 28, 2026).

Section 28 (VT, pre-registered): every test4 candidate (greedy + samples 1-8 of both X2-2 translators, read from runs
v8-test4-g1..g3-1 through {runs}) scored by both translators (`verify units --cross`, then log-probabilities).
Section 29 (L4, exploratory): the CLUTRR 4B on its full planned schedule (660 updates) for training seeds 17, 2 and 3;
stop chosen on dev by the k >= 10 rule; greedy + samples 1-4 of the chosen 4B on test3, scored together with the same
seed's uploaded 0.8B outputs.
Section 30 (PWL, exploratory): both ProofWriter translators on their full planned schedule (2,078 updates); checkpoint
chosen on dev; greedy translations of test.

    python3 experiments/3-translation/specs/make_v9.py
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_v6 as v6  # noqa: E402

HERE = Path(__file__).resolve().parent
TEST4 = ["greedy"] + [f"sample{k}" for k in range(1, 9)]
POOL4 = ["greedy"] + [f"sample{k}" for k in range(1, 5)]


class Steps:
    def __init__(self):
        self.steps, self.after = [], {}

    def add(self, cmd, needs=()):
        self.steps.append(cmd)
        self.after[str(len(self.steps))] = sorted(needs)
        return len(self.steps)


def write(spec):
    (HERE / f"{spec['run_id'][:-2]}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(spec["run_id"], len(spec["steps"]), "steps")


def section28():
    s = Steps()
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", "test4", "--cross"]
    for size in ("0.8b", "4b"):
        for k, folder in enumerate(TEST4):
            units += ["--source", f"{size}={{runs}}/v8-test4-g{k % 3 + 1}-1/out/test4/{folder}/{size}/outputs.json"]
    u = s.add(units + ["--output", "{out}/test4/units"])
    for size, shards in (("4b", 4), ("0.8b", 2)):
        for i in range(1, shards + 1):
            s.add(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size,
                   "--adapter-clutrr", v6.ADAPTER[size], "--adapter-medcalc", v6.ADAPTER[size],
                   "--output", "{out}/test4/scores/logprob", "--limit-files", "{out}/test4/units/units-clutrr-test4.json.gz",
                   "--shard", f"{i}/{shards}"], [u])
    write({"run_id": "vx-test4-1", "stage": "VT", "image": "base", "expected_output_gb": 0.2,
           "purpose": "Plan Section 28 (VT, pre-registered) on the V100 cluster, CLUTRR test4: every candidate translation (greedy + "
                      "samples 1-8 of both X2-2 translators, from runs v8-test4-g1..g3-1) scored by both translators "
                      "(cross-scoring). No training.",
           "inputs": dict(v6.ADAPTERS), "after": s.after, "steps": s.steps})


def clutrr_run(size, adapter, inputs, output, sample=None):
    cmd = ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "clutrr", "--config", "configs/clutrr.yaml",
           "--model", size, "--adapter", adapter, "--inputs", inputs, "--output", output]
    return cmd + (["--sample", str(sample)] if sample else [])


def section29(seed):
    if seed == 17:  # the X2-2 0.8B (A6000 server) and its test3 outputs from the V6 runs (V100 cluster)
        adapter08 = "runs/a6000/x2-translate-2/out/clutrr-0.8b/adapter.pt"
        outputs08 = {f: f"runs/v100/v6-test3-g{k + 1}-1/out/test3/{f}/0.8b/outputs.json" for k, f in enumerate(POOL4)}
    else:
        adapter08 = f"runs/v100/s-seed{seed}-1/out/clutrr-0.8b/adapter.pt"
        outputs08 = {f: f"runs/v100/s-seed{seed}-1/out/test3/{f}/0.8b/outputs.json" for f in POOL4}
    inputs = {"out/adapters/clutrr-0.8b.pt": adapter08}
    inputs.update({f"out/test3/{f}/0.8b/outputs.json": p for f, p in outputs08.items()})
    for p in inputs.values():
        if not (HERE.parents[2] / p).exists():
            raise SystemExit(f"missing input {p}")
    s = Steps()
    t4 = s.add(["python", "-m", "slm_decomposition.train", "--config", "configs/clutrr.yaml", "--seed", str(seed),
                "--model", "4b", "--output", "{out}/clutrr-4b", "--save-at", "100,250,400,500"])
    scored, candidates = [], []
    for update in (100, 250, 400, 500, 660):
        adapter = f"{{out}}/clutrr-4b/checkpoint-{update}.pt" if update != 660 else "{out}/clutrr-4b/adapter.pt"
        d = s.add(clutrr_run("4b", adapter, "data/clutrr/dev.inputs.json.gz", f"{{out}}/clutrr-4b/dev-update-{update}"), [t4])
        scored.append(s.add(["python", "-m", "slm_decomposition.xtasks", "score", "--run", f"{{out}}/clutrr-4b/dev-update-{update}",
                             "--references", "data/clutrr/dev.references.json.gz"], [d]))
        candidates += ["--candidate", f"{{out}}/clutrr-4b/dev-update-{update}={adapter}"]
    choose = s.add(["python", "-m", "slm_decomposition.xtasks", "choose", "--min-k", "10"] + candidates +
                   ["--output", "{out}/chosen/clutrr-4b.pt"], scored)
    gens = [s.add(clutrr_run("4b", "{out}/chosen/clutrr-4b.pt", "data/clutrr/test3.inputs.json.gz",
                             f"{{out}}/test3/{f}/4b", k or None), [choose]) for k, f in enumerate(POOL4)]
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", "test3"]
    for size in ("0.8b", "4b"):
        for f in POOL4:
            units += ["--source", f"{size}={{out}}/test3/{f}/{size}/outputs.json"]
    u = s.add(units + ["--output", "{out}/test3/units"], gens)
    limit = ["--limit-files", "{out}/test3/units/units-clutrr-test3.json.gz"]
    s.add(["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", "{out}/test3/scores/v0"] + limit, [u])
    adapters = {"4b": "{out}/chosen/clutrr-4b.pt", "0.8b": "{out}/adapters/clutrr-0.8b.pt"}
    for size, shards in (("4b", 2), ("0.8b", 1)):
        for i in range(1, shards + 1):
            s.add(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size, "--adapter-clutrr", adapters[size],
                   "--adapter-medcalc", adapters[size], "--output", "{out}/test3/scores/logprob"] + limit +
                  (["--shard", f"{i}/{shards}"] if shards > 1 else []), [u])
    write({"run_id": f"l4-seed{seed}-1", "stage": "L4", "image": "base", "expected_output_gb": 0.5,
           "purpose": f"Plan Section 29 (L4, exploratory) on the V100 cluster: the CLUTRR 4B translator with training seed {seed} on "
                      f"its full planned schedule (660 updates; checkpoints 100/250/400/500), stop chosen on dev by the "
                      f"k>=10 rule, then greedy and samples 1-4 of the chosen 4B on test3, scored (units, V0, "
                      f"log-probabilities) with the same seed's uploaded 0.8B outputs. Training on CLUTRR's own training "
                      f"stories only.",
           "inputs": inputs, "after": s.after, "steps": s.steps})


def section30():
    s = Steps()

    def pw_run(size, adapter, split, output):
        return ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "proofwriter", "--config", "configs/proofwriter.yaml",
                "--model", size, "--adapter", adapter, "--inputs", f"data/proofwriter/{split}.inputs.json.gz", "--output", output]

    def pw_score(output, split):
        return ["python", "-m", "slm_decomposition.xtasks", "score", "--run", output,
                "--references", f"data/proofwriter/{split}.references.json.gz"]

    plan = {"0.8b": (1000, 1500), "4b": (250, 500, 1000, 1500)}
    for size, saves in plan.items():
        t = s.add(["python", "-m", "slm_decomposition.train", "--config", "configs/proofwriter.yaml", "--model", size,
                   "--output", f"{{out}}/pw-{size}", "--save-at", ",".join(map(str, saves))])
        scored, candidates = [], []
        for update in saves + (2078,):
            adapter = f"{{out}}/pw-{size}/checkpoint-{update}.pt" if update != 2078 else f"{{out}}/pw-{size}/adapter.pt"
            out = f"{{out}}/pw-{size}/dev-update-{update}"
            d = s.add(pw_run(size, adapter, "dev", out), [t])
            scored.append(s.add(pw_score(out, "dev"), [d]))
            candidates += ["--candidate", f"{out}={adapter}"]
        c = s.add(["python", "-m", "slm_decomposition.proofwriter", "choose"] + candidates +
                  ["--output", f"{{out}}/chosen/pw-{size}.pt"], scored)
        g = s.add(pw_run(size, f"{{out}}/chosen/pw-{size}.pt", "test", f"{{out}}/test/greedy/{size}"), [c])
        s.add(pw_score(f"{{out}}/test/greedy/{size}", "test"), [g])
    write({"run_id": "pwl-1", "stage": "PWL", "image": "base", "expected_output_gb": 0.3,
           "purpose": "Plan Section 30 (PWL, exploratory) on the V100 cluster: both ProofWriter NatLang translators on their full "
                      "planned schedule (2,078 updates; checkpoints 0.8B 1000/1500, 4B 250/500/1000/1500), each size's "
                      "checkpoint chosen on dev answer accuracy, then greedy translations of test. Training on ProofWriter's "
                      "public training split only.",
           "inputs": {}, "after": s.after, "steps": s.steps})


def main():
    section28()
    for seed in (17, 2, 3):
        section29(seed)
    section30()


if __name__ == "__main__":
    main()
