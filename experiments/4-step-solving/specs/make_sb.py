"""Write the stage files of plan Section 39 (SB: a small model solves step by step; Stages B0 and B1).

    python3 experiments/4-step-solving/specs/make_sb.py b0 [--full-2b]     # training + the stop screen, and the frozen dev runs
    python3 experiments/4-step-solving/specs/make_sb.py devfull STOP.json SERVER     # the chosen checkpoint of each trained solver on dev
    python3 experiments/4-step-solving/specs/make_sb.py test STOP.json K.json SERVER  # B1 on D16-B and D8-B (only after Section 39 is frozen)
SERVER is the runs/ folder the B0 runs were fetched into (v100 or a6000).

b0: per size (0.8B, 2B, 4B) one LoRA run (T) and, for the 0.8B (and the 2B with --full-2b), one full fine-tune
(U): train with checkpoints every 100 updates, then every checkpoint and the final weights on D16-dev at k = 1, 2, 4
(rule 1's screen; no signals). Per size one frozen run (F): every arm on D16-dev and D8-dev, signals at every k.
devfull: the chosen checkpoint (STOP.json from `verify_sb.py stop`) with every arm and signals at every k on D16-dev
and D8-dev (rules 2-5). test: every solver on D16-B and D8-B with every arm; signals only at its k* (K.json maps
"SIZE:REGIME" to k*). Every step runs on one GPU; `after` lets a multi-GPU job run the evaluations in parallel.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SIZES = ("0.8b", "2b", "4b")
CHECKPOINTS = (100, 200, 300, 400, 500, 600, 700, 800, 900)
CHECKPOINTS_FULL = (200, 400, 600, 800)  # full weights are 1.5-4 GB each in bfloat16; the server's temp budget is 40 GB
ARMS = ["step1", "step2", "step4", "ws", "direct", "vote4", "program", "exact"]
PURPOSE = "Plan Section 39 (SB, Stages B0/B1): a small model solves two-chain MathGAP questions step by step"
IMAGE = "kernels"
B0_RUN = 2  # the -1 runs trained on the all-positive mixture (plan Section 39, "B0 halted and the mixture fixed")


def solve(size, weights, panel, output, arms, signals):
    cmd = ["python", "-m", "slm_decomposition.stepsolve", "--model", size, "--inputs", panel, "--output", output,
           "--arms", *arms]
    if weights:
        cmd += ["--weights", weights]
    if signals:
        cmd += ["--signals-k", *map(str, signals)]
    return cmd


def write(name, stage, purpose, steps, after, gb, inputs=None):
    spec = {"run_id": name, "stage": stage, "image": IMAGE, "expected_output_gb": gb, "purpose": purpose,
            "inputs": inputs or {}, "after": {str(i): a for i, a in after.items()}, "steps": steps}
    (HERE / f"{name[:-2]}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(name, len(steps), "steps")


def b0(full_2b):
    dev16 = "data/ladder/D16-dev.inputs.json.gz"
    trained = [(s, "T") for s in SIZES] + [("0.8b", "U")] + ([("2b", "U")] if full_2b else [])
    for size, regime in trained:
        folder = f"{{out}}/{size}-{regime}"
        updates = CHECKPOINTS_FULL if regime == "U" else CHECKPOINTS
        train = ["python", "-m", "slm_decomposition.train", "--config", "configs/stepsolve.yaml", "--model", size,
                 "--output", folder, "--save-at", ",".join(map(str, updates))] + (["--full"] if regime == "U" else [])
        steps, after = [train], {1: []}
        for update in updates + ("final",):
            weights = f"{folder}/adapter.pt" if update == "final" else f"{folder}/checkpoint-{update}.pt"
            steps.append(solve(size, weights, dev16, f"{folder}/stop/D16-dev-{update}", ["step1", "step2", "step4"], []))
            after[len(steps)] = [1]
        gb = 9 if regime == "U" and size == "0.8b" else 21 if regime == "U" else 0.5
        write(f"sb-b0-{size}-{regime}-{B0_RUN}", "SB-B0", f"{PURPOSE}. B0: train the {size} ({'LoRA' if regime == 'T' else 'all weights'}) "
              f"on the 512 short training parents with checkpoints every {updates[1] - updates[0]} updates, then each checkpoint and the final "
              f"weights on D16-dev at k = 1, 2, 4 for the stop rule (rule 1). Development data only.", steps, after, gb)
    for size in SIZES:
        steps, after = [], {}
        for panel in ("D16-dev", "D8-dev"):
            steps.append(solve(size, None, f"data/ladder/{panel}.inputs.json.gz", f"{{out}}/{size}-F/{panel}", ARMS, [1, 2, 4]))
            after[len(steps)] = []
        write(f"sb-b0-{size}-F-{B0_RUN}", "SB-B0", f"{PURPOSE}. B0: the frozen {size} with worked examples, every arm on D16-dev and "
              f"D8-dev, signals at every k (the bar, rule 3). Development data only.", steps, after, 0.5)


def chosen(stop, server):
    """{"SIZE:REGIME": weights path relative to that run's output} from verify_sb.py stop's JSON."""
    out = {}
    for label, entry in json.loads(Path(stop).read_text()).items():
        size, regime = label.split(":")
        update = entry["chosen_update"]
        name = "adapter.pt" if update == "final" else f"checkpoint-{update}.pt"
        out[(size, regime)] = (f"runs/{server}/sb-b0-{size}-{regime}-{B0_RUN}/out/{size}-{regime}/{name}", update)
    return out


def devfull(stop, server):
    for (size, regime), (source, update) in chosen(stop, server).items():
        weights = f"{{out}}/weights/{size}-{regime}.pt"
        steps = [solve(size, weights, f"data/ladder/{p}.inputs.json.gz", f"{{out}}/{size}-{regime}/{p}", ARMS, [1, 2, 4])
                 for p in ("D16-dev", "D8-dev")]
        write(f"sb-dev-{size}-{regime}-1", "SB-B0", f"{PURPOSE}. Dev: the {size} {regime} at its chosen stop ({update}) with "
              f"every arm and signals at every k on D16-dev and D8-dev (rules 2-5). Development data only.",
              steps, {1: [], 2: []}, 0.5, {f"out/weights/{size}-{regime}.pt": source})


def test(stop, ks, server):
    k_star = json.loads(Path(ks).read_text())
    solvers = {(s, "F"): None for s in SIZES} | {key: value[0] for key, value in chosen(stop, server).items()}
    for (size, regime), source in solvers.items():
        weights = f"{{out}}/weights/{size}-{regime}.pt" if source else None
        steps = [solve(size, weights, f"data/sb/{p}.inputs.json.gz", f"{{out}}/{size}-{regime}/{p}", ARMS,
                       [k_star[f"{size}:{regime}"]]) for p in ("D16-B", "D8-B")]
        write(f"sb-test-{size}-{regime}-1", "SB-B1", f"{PURPOSE}. B1 (pre-registered): the {size} {regime} on the fresh "
              f"test panels D16-B and D8-B, every arm, signals at k* = {k_star[f'{size}:{regime}']}.",
              steps, {1: [], 2: []}, 0.5, {f"out/weights/{size}-{regime}.pt": source} if source else {})


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "b0":
        b0("--full-2b" in sys.argv)
    elif command == "devfull":
        devfull(sys.argv[2], sys.argv[3])
    elif command == "test":
        test(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
