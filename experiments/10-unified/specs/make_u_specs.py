"""Generate local/server run specifications for the unified evaluations."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART = "experiments/10-unified/analysis"
TRAIN_DIR = "runs/a6000/u1-train-1/out"
MIX = "runs/local/u1"
MOD = ["python", "-m", "slm_decomposition.unified_eval"]
METRICS = ["python", "-m", "slm_decomposition.unified_metrics"]
PANELS = ["--inputs", "{out}/panels/inputs.json.gz"]
SCORED = PANELS + ["--references", "{out}/panels/references.json.gz"]
PREP = ["python", f"{PART}/make_u_eval.py", "--output", "{out}/panels"]
PREP_VERIFIER = ["python", f"{PART}/make_u2.py"]
TASK_WEIGHTS = {
    "quantity": "runs/a6000/t1a-sweep-1/out/a3-0.8b/adapter.pt",
    "kinship": "runs/a6000/x2-translate-2/out/clutrr-0.8b/adapter.pt",
    "rules": "runs/a6000/pw2-test-1/out/adapters/pw-0.8b.pt",
    "calculator": "runs/a6000/x2-translate-2/out/medcalc-0.8b/adapter.pt",
}
FILES = tuple(f"checkpoint-{n}.pt" for n in (1000, 2000, 3000, 4000)) + ("adapter.pt",)


def train(model, config, data, output, extra=()):
    return ["python", "-m", "slm_decomposition.train", "--model", model, "--config", config,
            "--data", data, "--output", output, *extra]


def spec(name, purpose, inputs, steps, expected=0.5):
    return {"run_id": f"{name}-1", "stage": name.split("-")[0].upper(), "image": "kernels",
            "purpose": purpose, "expected_output_gb": expected, "inputs": inputs, "steps": steps}


def infer(arm, label, translator=None, solver=None, extra=()):
    command = MOD + PANELS + ["--arm", arm, "--output", f"{{out}}/{label}"]
    if translator:
        command += ["--translator", translator]
    if solver:
        command += ["--solver", solver]
    return command + list(extra)


def score(arms, label, extra=()):
    return METRICS + ["score", *SCORED, "--output", f"{{out}}/{label}.json", *extra,
                      *(v for arm in arms for v in ("--run", f"{arm}={{out}}/{arm}"))]


def sweep():
    inputs = {}
    steps = [PREP]

    def stage(role, labels, other):
        candidates = []
        for filename in labels:
            suffix = filename.removesuffix(".pt")
            name = f"{role}-{suffix}"
            weights = f"weights/{role}/{filename}"
            inputs[f"out/{weights}"] = f"{TRAIN_DIR}/{role}/{filename}"
            current = f"{{out}}/{weights}"
            translator, solver = (current, other) if role == "translator" else (other, current)
            steps.append(infer("hybrid" if role == "translator" else "neural", name, translator, solver))
            candidates.extend(("--candidate", f"{name}={{out}}/{name}={current}"))
        steps.append(METRICS + ["select-checkpoint", *SCORED, "--output", f"{{out}}/selected-{role}.json", *candidates])

    stage("translator", FILES, "{out}/weights/solver/adapter.pt")
    stage("solver", [f for f in FILES if f != "checkpoint-4000.pt"], "{out}/selected-translator.pt")
    return spec("u1-sweep", "Choose unified checkpoints by macro dev accuracy. Sweep translator first at final solver, "
                "then solver at the chosen translator. Earliest checkpoint wins ties.", inputs, steps, expected=2.0)


def u1_eval():
    inputs = {f"out/weights/{name}.pt": f"runs/local/u1-sweep-1/out/selected-{name}.pt"
              for name in ("translator", "solver")}
    inputs.update({f"out/weights/{task}.pt": path for task, path in TASK_WEIGHTS.items()})
    inputs["out/weights/b0-solver.pt"] = "runs/a6000/sb-b0-0.8b-T-2/out/0.8b-T/checkpoint-800.pt"
    translator, solver = ("{out}/weights/translator.pt", "{out}/weights/solver.pt")
    steps = [PREP, infer("hybrid", "hybrid", translator, solver), infer("neural", "neural", translator, solver)]
    steps.append(infer("neural", "b0-solver-quantity", translator, "{out}/weights/b0-solver.pt",
                       extra=("--tasks", "quantity")))
    labels = ["hybrid", "neural", "b0-solver-quantity"]
    for task in TASK_WEIGHTS:
        label = f"task-specific-{task}"
        steps.append(infer("task_specific", label, f"{{out}}/weights/{task}.pt", extra=("--tasks", task)))
        labels.append(label)
    for model, style in (("0.8b", "direct"), ("0.8b", "cot"), ("4b", "cot")):
        label = f"{style}-{model}"
        steps.append(infer(style, label, extra=("--model", model, "--tasks", "hops")))
        labels.append(label)
    steps.append(score(labels, "u1-evaluation"))
    return spec("u1-eval", "Evaluate selected unified checkpoints against task-specific translators and frozen MuSiQue controls.",
                inputs, steps, expected=1.2)


def u2_train():
    inputs = {f"out/mix/{role}.json.gz": f"{MIX}/{role}.json.gz" for role in ("translator", "solver")}
    steps = [train("0.8b", f"configs/unified-{role}.yaml", f"{{out}}/mix/{role}.json.gz",
                   f"{{out}}/seed2-{role}", extra=("--seed", "2")) for role in ("translator", "solver")]
    steps += [PREP_VERIFIER + ["mixture", "--translator", "{out}/mix/translator.json.gz", "--solver",
                             "{out}/mix/solver.json.gz", "--output", "{out}/verifiers"],
              train("0.8b", "{out}/verifiers/v-synth/config.yaml", "{out}/verifiers/v-synth/examples.json.gz", "{out}/v-synth")]
    return spec("u2-train", "Train second-seed adapters for cross-scoring and the synthetic verifier.", inputs, steps)


def u2_real():
    inputs = {f"out/mix/{role}.json.gz": f"{MIX}/{role}.json.gz" for role in ("translator", "solver")}
    steps, mined = [], []
    for role, boundary in (("translator", "translation"), ("solver", "execution")):
        fold, records = f"{{out}}/fold-{role}", f"{{out}}/mined-{role}.json"
        steps += [
            PREP_VERIFIER + ["fold", "--source", f"{{out}}/mix/{role}.json.gz", "--output", fold],
            train("0.8b", f"{fold}/config.yaml", f"{fold}/examples.json.gz", f"{fold}/adapter"),
            PREP_VERIFIER + ["mine", "--fold", fold, "--adapter", f"{fold}/adapter/adapter.pt",
                             "--boundary", boundary, "--output", records],
        ]
        mined += ["--mined", records]
    steps += [PREP_VERIFIER + ["mixture", "--translator", "{out}/mix/translator.json.gz", "--solver",
                              "{out}/mix/solver.json.gz", "--output", "{out}/verifiers", *mined],
              train("0.8b", "{out}/verifiers/v-real/config.yaml", "{out}/verifiers/v-real/examples.json.gz", "{out}/v-real")]
    return spec("u2-real-train", "Train mining-only adapters on parent-disjoint folds and build a count-matched real-error verifier.",
                inputs, steps)


def u2_weights(real=False):
    inputs = {f"out/weights/{name}.pt": f"runs/local/u1-sweep-1/out/selected-{name}.pt"
              for name in ("translator", "solver")}
    inputs.update({f"out/weights/{name}.pt": f"runs/local/u2-train-1/out/{name}/adapter.pt"
                   for name in ("seed2-translator", "seed2-solver", "v-synth")})
    extra = ["--peer-translator", "{out}/weights/seed2-translator.pt",
             "--peer-solver", "{out}/weights/seed2-solver.pt", "--verifier", "{out}/weights/v-synth.pt", "--self-review"]
    if real:
        inputs["out/weights/v-real.pt"] = "runs/local/u2-real-train-1/out/v-real/adapter.pt"
        extra += ["--verifier-real", "{out}/weights/v-real.pt"]
    return inputs, extra


def u2_eval(real=False):
    inputs, options = u2_weights(real)
    steps = [PREP, infer("hybrid", "full", "{out}/weights/translator.pt", "{out}/weights/solver.pt", options),
             infer("neural", "formal-neural", "{out}/weights/translator.pt", "{out}/weights/solver.pt",
                   options + ["--tasks", "quantity", "kinship", "rules"]),
             score(["full", "formal-neural"], "u2-evaluation", ["--calibrate"])]
    name = "u2-eval-real" if real else "u2-eval"
    return spec(name, "Compare all scoring arms on identical predictions with a group-disjoint development calibration split.",
                inputs, steps, expected=1.2)


def u3(args):
    policy = json.loads(args.policy.read_text())
    if args.risk != policy["risk"]:
        raise ValueError("The run's risk must match the frozen policy")
    if args.real != ("verifier_real" in policy["protocol"]["options"]):
        raise ValueError("Use --real exactly when the frozen policy includes V-real")
    inputs, options = u2_weights(args.real)
    inputs["out/policy.json"] = str(args.policy)
    inputs["out/panels/inputs.json.gz"] = str(args.holdout_inputs)
    inputs["out/panels/references.json.gz"] = str(args.holdout_references)
    translator, solver = ("{out}/weights/translator.pt", "{out}/weights/solver.pt")
    steps = [infer("hybrid", "online", translator, solver, options + ["--policy", "{out}/policy.json", "--risk", args.risk]),
             infer("hybrid", "full", translator, solver, options),
             score(["online"], "u3-evaluation", ["--policy", "{out}/policy.json", "--ungated", "{out}/full"])]
    return spec(args.run_id, "Evaluate the frozen early-stopping policy and matched post-hoc gate on a held-out panel.",
                inputs, steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--holdout-inputs", type=Path)
    parser.add_argument("--holdout-references", type=Path)
    parser.add_argument("--risk", choices=("0.05", "0.1", "0.2"), default="0.1")
    parser.add_argument("--real", action="store_true", help="Include V-real in the U3 policy protocol.")
    parser.add_argument("--run-id", default="u3-holdout")
    args = parser.parse_args()
    if any((args.policy, args.holdout_inputs, args.holdout_references)):
        if not all((args.policy, args.holdout_inputs, args.holdout_references)):
            parser.error("U3 requires --policy, --holdout-inputs and --holdout-references")
        specs = [u3(args)]
    else:
        specs = [sweep(), u1_eval(), u2_train(), u2_real(), u2_eval(), u2_eval(real=True)]
    args.output.mkdir(parents=True, exist_ok=True)
    for plan in specs:
        name = plan["run_id"].removesuffix("-1")
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(plan, indent=1) + "\n")
        print(path, len(plan["steps"]))


if __name__ == "__main__":
    main()
