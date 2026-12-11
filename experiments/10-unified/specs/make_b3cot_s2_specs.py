"""B3-CoT seed 2 on the V100 (plan item 2d; user, December 8, 11:30 pm: more V100 runs).

The seed-17 B3-CoT runs (make_b3cot_specs.py) repeated with --seed 2: the same training data, update budget, midpoint
checkpoint, output caps and three evaluation shards per task on the V100 development panel. MathGAP trains in two
segments, as for seed 17. Time limits: measured seed-17 V100 runtimes plus about 20% (TIMES, hours).

    python3 experiments/10-unified/specs/make_b3cot_s2_specs.py
"""
import json
from pathlib import Path

import make_b3cot_specs as base

SEED = "2"
TIMES = {"train": {"kinship": "01:15:00", "rules": "01:50:00", "calculator": "01:55:00", "quantity": "01:05:00"},
         "eval": {"kinship": "00:20:00", "rules": "00:30:00", "calculator": "01:05:00", "quantity": "02:20:00"}}


def train_step(task, out):
    return base.train_step(task, out) + ["--seed", SEED]


def main():
    plan = []  # (run_id, spec, time, after_run)
    for task in base.TASKS:
        run = f"e4-b3cot-{task}-s2-1"
        if task in base.SEGMENTED:
            first, run = f"e4-b3cot-{task}-s2-seg1", f"e4-b3cot-{task}-s2-seg2"
            middle = base.SEGMENTED[task]
            plan.append((first, {"run_id": first, "stage": "E4", "image": "base", "expected_output_gb": 0.3,
                                 "purpose": f"{base.PURPOSE} Seed 2. Training for {task}, first segment: updates 1-{middle}.",
                                 "inputs": base.data_inputs(task),
                                 "steps": [train_step(task, "{out}") + ["--segment-end", str(middle)]]},
                         TIMES["train"][task], None))
            plan.append((run, {"run_id": run, "stage": "E4", "image": "base", "expected_output_gb": 0.3,
                               "purpose": f"{base.PURPOSE} Seed 2. Training for {task}, second segment, resumed from {first}.",
                               "inputs": base.data_inputs(task),
                               "steps": [train_step(task, "{out}") + ["--resume-state",
                                                                      f"{{runs}}/{first}/out/adapter/train-state.pt"]]},
                         TIMES["train"][task], first))
        else:
            plan.append((run, {"run_id": run, "stage": "E4", "image": "base", "expected_output_gb": 0.3,
                               "purpose": f"{base.PURPOSE} Seed 2. Training for {task} ({base.UPDATES[task]} updates).",
                               "inputs": base.data_inputs(task), "steps": [train_step(task, "{out}")]},
                         TIMES["train"][task], None))
        for k in range(base.SHARDS):
            name = f"e4-b3cot-{task}-s2-eval-{k + 1}"
            plan.append((name, {"run_id": name, "stage": "E4", "image": "base", "expected_output_gb": 0.05,
                                "purpose": f"{base.PURPOSE} Seed 2. Scores shard {k} of {base.SHARDS} of the {task} V100 "
                                           f"dev panel with the adapter from {run}.",
                                "inputs": base.CODE,
                                "steps": [base.eval_step(task, f"{{runs}}/{run}/out", "{runs}/u1-v100-eval-1/out/panels",
                                                         f"{{out}}/eval/part-{k}", k, base.SHARDS)]},
                         TIMES["eval"][task], run))
    for name, spec, _, _ in plan:
        (base.SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    (base.SPECS / "b3cot-s2-plan.json").write_text(json.dumps([[n, t, a] for n, _, t, a in plan], indent=1) + "\n")
    print("\n".join(f"{n}  {t}  after {a}" for n, _, t, a in plan))


if __name__ == "__main__":
    main()
