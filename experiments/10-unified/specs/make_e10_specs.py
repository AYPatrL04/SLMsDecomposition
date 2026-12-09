"""E10 held-out inference specs (V100 cluster), written December 7 after the freeze receipt
(experiments/10-unified/e10/freeze.json). Every job receives the blind panel (inputs only); references stay on the
Mac. Commands repeat the development runs' commands (e2d-v100-eval-1, e3e5-e2d-a6000-1, e4-b3-eval-a6000-1,
e4-b3cot-*-eval-1, e4-b5-e2d-b3s2-a6000-1, e1-cross-dev-2, e1-cot-selection-1, e4-frozen-4b-8k-*) on the E10 panel.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/specs/make_e10_specs.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ("quantity", "kinship", "rules", "calculator", "hops")
FORMAL = TASKS[:4]
PANEL = {"out/panels/inputs.json.gz": "data/e10/panel/inputs.json.gz"}
CODE = {f"code/experiments/10-unified/analysis/{n}.py": f"experiments/10-unified/analysis/{n}.py"
        for n in ("e3_uncertainty_pilot", "e4_whole_sft", "e4_frozen_dev", "e4_formal", "make_u1")}
SEEDS = {"s17": dict(translator="runs/a6000/e2-polarity-s17-1/out/selected.pt",
                     solver="runs/a6000/e2-capacity-eval-1/out/weights/u1-solver.pt", peer="s2"),
         "s2": dict(translator="runs/a6000/e2-polarity-s2-1/out/selected.pt",
                    solver="runs/v100/u2-v100-eval-1/out/weights/seed2-solver.pt", peer="s17")}
EVAL = ["python", "-m", "slm_decomposition.unified_eval", "--reject-caps", "--mixed-adapter-layouts",
        "--inputs", "{out}/panels/inputs.json.gz"]
# self-consistency shards per task (V100 estimates from the A6000 development rates x 1.6)
SC_SHARDS = {"quantity": 3, "kinship": 2, "rules": 1, "calculator": 1, "hops": 1}
PURPOSE = "E10 held-out inference (docs/E10_PREREGISTRATION.md; freeze receipt experiments/10-unified/e10/freeze.json). "


def spec(run_id, purpose, inputs, steps, independent=True):
    out = {"run_id": run_id, "stage": "E10", "image": "kernels", "expected_output_gb": 2.0,
           "purpose": PURPOSE + purpose, "inputs": {**PANEL, **CODE, **inputs}, "steps": steps}
    if independent and len(steps) > 1:
        out["after"] = {str(i): [] for i in range(2, len(steps) + 1)}
    (HERE / f"{run_id}.json").write_text(json.dumps(out, indent=1) + "\n")
    return run_id


def weights(seed):
    other = SEEDS[seed]["peer"]
    return {"out/weights/translator.pt": SEEDS[seed]["translator"], "out/weights/solver.pt": SEEDS[seed]["solver"],
            "out/weights/peer-translator.pt": SEEDS[other]["translator"],
            "out/weights/peer-solver.pt": SEEDS[other]["solver"]}


def main():
    made = []
    for seed in SEEDS:
        made.append(spec(f"e10-hybrid-{seed}-1", f"the final version, seed {seed[1:]}, cross-scored by the other seed, "
                         "one step per task", weights(seed),
                         [[*EVAL, "--arm", "hybrid", "--tasks", t, "--output", f"{{out}}/hybrid/{t}",
                           "--translator", "{out}/weights/translator.pt", "--solver", "{out}/weights/solver.pt",
                           "--peer-translator", "{out}/weights/peer-translator.pt",
                           "--peer-solver", "{out}/weights/peer-solver.pt"] for t in TASKS]))
        steps = []
        for t in TASKS:
            for k in range(SC_SHARDS[t]):
                shard = ["--shard", str(k), "--shards", str(SC_SHARDS[t])] if SC_SHARDS[t] > 1 else []
                steps.append(["python", "experiments/10-unified/analysis/e3_uncertainty_pilot.py", "--task", t,
                              "--u2", f"{{runs}}/e10-hybrid-{seed}-1/out", "--run", f"hybrid/{t}",
                              "--translator", "{out}/weights/translator.pt", "--solver", "{out}/weights/solver.pt",
                              "--mixed-adapter-layouts", "--all-theory", *shard,
                              "--output", f"{{out}}/sc/{t}" + (f"/part-{k}" if shard else "")])
        made.append(spec(f"e10-sc-{seed}-1", f"8-sample self-consistency and P(True) on seed {seed[1:]}'s fixed "
                         "answers (blind mode), after e10-hybrid", {k: v for k, v in weights(seed).items()
                                                                    if "peer" not in k}, steps))
    made.append(spec("e10-task-specific-1", "the four task-specific translators with the same code (endpoint 2)",
                     {f"out/weights/{t}.pt": f"runs/a6000/e2-capacity-eval-1/out/weights/{t}.pt" for t in FORMAL},
                     [[*EVAL, "--arm", "task_specific", "--tasks", t, "--translator", f"{{out}}/weights/{t}.pt",
                       "--output", f"{{out}}/task-specific/{t}"] for t in FORMAL]))
    b3 = {}
    for t in FORMAL:
        b3[f"out/b3/s17/{t}.pt"] = f"runs/v100/e4-b3-{t}-s17-1/out/adapter/adapter.pt"
        b3[f"out/b3/s2/{t}.pt"] = f"runs/a6000/e4-b5-e2d-b3s2-a6000-1/out/b3-s2/{t}/adapter.pt"
        b3[f"out/b3/{t}.yaml"] = f"runs/v100/e4-b3-{t}-s17-1/out/train/{t}.yaml"
    made.append(spec("e10-b3-1", "B3, the whole-question direct-answer fine-tunes, seeds 17 and 2", b3,
                     [["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", t, "--panels",
                       "{out}/panels", "--config", f"{{out}}/b3/{t}.yaml", "--adapter", f"{{out}}/b3/{s}/{t}.pt",
                       "--output", f"{{out}}/b3-{s}/{t}"] for s in ("s17", "s2") for t in FORMAL]))
    cot = {"quantity": ("runs/v100/e4-b3cot-quantity-s17-seg2/out", 4096, 3),
           "kinship": ("runs/v100/e4-b3cot-kinship-s17-1/out", 2048, 1),
           "rules": ("runs/v100/e4-b3cot-rules-s17-1/out", 2048, 1),
           "calculator": ("runs/v100/e4-b3cot-calculator-s17-1/out", 3645, 3)}
    inputs, steps = {}, []
    for t, (src, cap, shards) in cot.items():
        inputs[f"out/b3cot/{t}.pt"] = f"{src}/adapter/adapter.pt"
        inputs[f"out/b3cot/{t}.yaml"] = f"{src}/train/{t}.yaml"
        for k in range(shards):
            steps.append(["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", t,
                          "--panels", "{out}/panels", "--config", f"{{out}}/b3cot/{t}.yaml",
                          "--adapter", f"{{out}}/b3cot/{t}.pt", "--arm", "cot", "--max-tokens", str(cap),
                          "--shard", str(k), "--shards", str(shards), "--output", f"{{out}}/b3cot/{t}/part-{k}"])
    made.append(spec("e10-b3cot-1", "B3-CoT, the whole-question fine-tune trained on gold reasoning, seed 17, "
                     "same output caps as development", inputs, steps))
    made.append(spec("e10-b5-1", "archived B5 (formal-only, whole-translation rejection), both seeds",
                     {"out/weights/s17.pt": SEEDS["s17"]["translator"], "out/weights/s2.pt": SEEDS["s2"]["translator"]},
                     [["python", "experiments/10-unified/analysis/e4_formal.py", "--task", t, "--panels",
                       "{out}/panels", "--adapter", f"{{out}}/weights/{s}.pt", "--output", f"{{out}}/b5-{s}/{t}"]
                      for s in ("s17", "s2") for t in FORMAL]))
    made.append(spec("e10-musique-1", "MuSiQue: E1's chosen pipeline (greedy; peers as in e1-cross-dev-2) and "
                     "E1-d-CoT (its selected checkpoint)",
                     {"out/weights/e1-decomposer.pt": "runs/v100/u1-sweep-tr-b-1/out/weights/translator/adapter.pt",
                      "out/weights/e1-reader.pt": "runs/v100/e1-reader-s17-selection/out/evaluation/selected.pt",
                      "out/weights/e1-peer-decomposer.pt": "runs/v100/e1-decomposer-s2-selection/out/evaluation/selected.pt",
                      "out/weights/e1-peer-reader.pt": "runs/v100/e1-reader-s2-selection/out/evaluation/selected.pt",
                      "out/weights/e1d-cot.pt": "runs/v100/e1-cot-selection-1/out/evaluation/selected.pt"},
                     [[*EVAL, "--arm", "hybrid", "--tasks", "hops", "--output", "{out}/e1-pipeline",
                       "--translator", "{out}/weights/e1-decomposer.pt", "--solver", "{out}/weights/e1-reader.pt",
                       "--peer-translator", "{out}/weights/e1-peer-decomposer.pt",
                       "--peer-solver", "{out}/weights/e1-peer-reader.pt"],
                      [*EVAL, "--arm", "cot", "--tasks", "hops", "--whole-adapter", "{out}/weights/e1d-cot.pt",
                       "--output", "{out}/e1d-cot"]]))
    made.append(spec("e10-4b-musique-1", "MuSiQue: the frozen 4B reasoning first with 8,192 output tokens (endpoint 1), "
                     "three shards", {},
                     [["python", "experiments/10-unified/analysis/e4_frozen_dev.py", "run", "--panels", "{out}/panels",
                       "--model", "4b", "--arm", "cot", "--max-tokens", "8192", "--tasks", "hops", "--output",
                       f"{{out}}/cot-4b/part-{k}", "--shard", str(k), "--shards", "3", "--chunk", "8"] for k in range(3)]))
    print("\n".join(made))


def one_gpu():
    """Amendment 2 (December 7, 1:35 pm, user approved): the same commands as main(), regrouped into one-GPU jobs
    so they start sooner. Returns [(run_id, time limit, run ids it must wait for)]."""
    plan, hybrid_steps = [], {}
    for seed in SEEDS:
        groups = {"rules": (["rules"], "04:30:00"), "qh": (["quantity", "hops"], "03:15:00"),
                  "kc": (["kinship", "calculator"], "03:00:00")}
        for name, (tasks, limit) in groups.items():
            rid = f"e10-1g-hybrid-{seed}-{name}"
            for t in tasks:
                hybrid_steps[(seed, t)] = rid
            spec(rid, f"the final version, seed {seed[1:]}, cross-scored by the other seed: {', '.join(tasks)} "
                 "(amendment 2: one-GPU layout)", weights(seed),
                 [[*EVAL, "--arm", "hybrid", "--tasks", t, "--output", f"{{out}}/hybrid/{t}",
                   "--translator", "{out}/weights/translator.pt", "--solver", "{out}/weights/solver.pt",
                   "--peer-translator", "{out}/weights/peer-translator.pt",
                   "--peer-solver", "{out}/weights/peer-solver.pt"] for t in tasks], independent=False)
            plan.append((rid, limit, []))
        own = {k: v for k, v in weights(seed).items() if "peer" not in k}

        def sc(t, k, n):
            shard = ["--shard", str(k), "--shards", str(n)] if n > 1 else []
            return ["python", "experiments/10-unified/analysis/e3_uncertainty_pilot.py", "--task", t,
                    "--u2", f"{{runs}}/{hybrid_steps[(seed, t)]}/out", "--run", f"hybrid/{t}",
                    "--translator", "{out}/weights/translator.pt", "--solver", "{out}/weights/solver.pt",
                    "--mixed-adapter-layouts", "--all-theory", *shard,
                    "--output", f"{{out}}/sc/{t}" + (f"/part-{k}" if shard else "")]
        jobs = {**{f"q{k}": ([("quantity", k, 3)], "04:45:00") for k in range(3)},
                **{f"k{k}": ([("kinship", k, 2)], "04:45:00") for k in range(2)},
                "c": ([("calculator", 0, 1)], "04:00:00"), "rh": ([("rules", 0, 1), ("hops", 0, 1)], "03:30:00")}
        for name, (steps, limit) in jobs.items():
            rid = f"e10-1g-sc-{seed}-{name}"
            spec(rid, f"8-sample self-consistency and P(True) on seed {seed[1:]}'s fixed answers (blind), "
                 "amendment 2", own, [sc(*x) for x in steps], independent=False)
            plan.append((rid, limit, sorted({hybrid_steps[(seed, t)] for t, _, _ in steps})))
    ts = {f"out/weights/{t}.pt": f"runs/a6000/e2-capacity-eval-1/out/weights/{t}.pt" for t in FORMAL}
    for name, tasks in (("rules", ["rules"]), ("qkc", ["quantity", "kinship", "calculator"])):
        rid = f"e10-1g-ts-{name}"
        spec(rid, "the task-specific translators with the same code (endpoint 2), amendment 2", ts,
             [[*EVAL, "--arm", "task_specific", "--tasks", t, "--translator", f"{{out}}/weights/{t}.pt",
               "--output", f"{{out}}/task-specific/{t}"] for t in tasks], independent=False)
        plan.append((rid, "04:30:00", []))
    cot = {"quantity": ("runs/v100/e4-b3cot-quantity-s17-seg2/out", 4096, 3),
           "kinship": ("runs/v100/e4-b3cot-kinship-s17-1/out", 2048, 1),
           "rules": ("runs/v100/e4-b3cot-rules-s17-1/out", 2048, 1),
           "calculator": ("runs/v100/e4-b3cot-calculator-s17-1/out", 3645, 3)}
    cin = {}
    for t, (src, _, _) in cot.items():
        cin[f"out/b3cot/{t}.pt"] = f"{src}/adapter/adapter.pt"
        cin[f"out/b3cot/{t}.yaml"] = f"{src}/train/{t}.yaml"

    def cstep(t, k):
        _, cap, n = cot[t]
        return ["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", t, "--panels",
                "{out}/panels", "--config", f"{{out}}/b3cot/{t}.yaml", "--adapter", f"{{out}}/b3cot/{t}.pt",
                "--arm", "cot", "--max-tokens", str(cap), "--shard", str(k), "--shards", str(n),
                "--output", f"{{out}}/b3cot/{t}/part-{k}"]
    for name, steps, limit in (("q0", [("quantity", 0)], "03:00:00"), ("q1", [("quantity", 1)], "03:00:00"),
                               ("q2", [("quantity", 2)], "03:00:00"), ("kr", [("kinship", 0), ("rules", 0)], "03:30:00"),
                               ("c01", [("calculator", 0), ("calculator", 1)], "05:00:00"),
                               ("c2", [("calculator", 2)], "02:15:00")):
        rid = f"e10-1g-b3cot-{name}"
        spec(rid, "B3-CoT, seed 17, development output caps, amendment 2", cin, [cstep(*x) for x in steps],
             independent=False)
        plan.append((rid, limit, []))
    for s_ in ("s17", "s2"):
        for name, tasks, limit in (("qr", ["quantity", "rules"], "03:30:00"), ("kc", ["kinship", "calculator"], "02:30:00")):
            rid = f"e10-1g-b5-{s_}-{name}"
            spec(rid, "archived B5 (formal-only, whole-translation rejection), amendment 2",
                 {f"out/weights/{s_}.pt": SEEDS[s_]["translator"]},
                 [["python", "experiments/10-unified/analysis/e4_formal.py", "--task", t, "--panels", "{out}/panels",
                   "--adapter", f"{{out}}/weights/{s_}.pt", "--output", f"{{out}}/b5-{s_}/{t}"] for t in tasks],
                 independent=False)
            plan.append((rid, limit, []))
    for k in range(3):
        rid = f"e10-1g-4b-musique-{k}"
        spec(rid, "MuSiQue: the frozen 4B reasoning first, 8,192 output tokens (endpoint 1), amendment 2", {},
             [["python", "experiments/10-unified/analysis/e4_frozen_dev.py", "run", "--panels", "{out}/panels",
               "--model", "4b", "--arm", "cot", "--max-tokens", "8192", "--tasks", "hops", "--output",
               f"{{out}}/cot-4b/part-{k}", "--shard", str(k), "--shards", "3", "--chunk", "8"]])
        plan.append((rid, "03:00:00", []))
    (HERE / "e10-one-gpu-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(len(plan), "one-GPU jobs")


if __name__ == "__main__":
    import sys
    one_gpu() if "--one-gpu" in sys.argv else main()
