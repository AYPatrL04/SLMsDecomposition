"""Build the two E2 follow-up runs on the A6000 server (FUTURE_EXPERIMENTS.md, E2, revision of December 3):

- e2-capacity-s2-1: E2-b's recipe with seed 2 (seed variance; the second seed for cross-scoring);
- e2-polarity-s17-1: E2-d, E2-b's recipe on the mixture with polarity counterexamples
  (`python -m slm_decomposition.polarity training`), plus the held-out-frame panels.

Each run trains, scores checkpoints 2,500 / 5,000 / 7,500 and the final weights on the five dev panels,
selects by macro accuracy, and scores the choice against the same-GPU controls of `e2-capacity-eval-1`
(U1, four task-specific translators and E2-b seed 17), which stay on the server until both runs finish.
E2-d also runs its selected weights and the controls on the held-out-frame panels. The wording audit runs
last in both.

`--polarity-seed2` builds only `e2-polarity-s2-1` (E2-d's recipe with seed 2), the peer seed E10's two-seed
cross-scoring needs if E2-d passes its bar (added December 4 on review). It leaves the other two specs untouched.
"""
import argparse
from pathlib import Path

from slm_decomposition.common import read_json, write_json
from slm_decomposition.polarity import PANEL_STEMS

ANALYSIS = "experiments/10-unified/analysis"
SCRIPTS = {f"code/{ANALYSIS}/{name}.py": f"{ANALYSIS}/{name}.py" for name in ("make_u_eval", "score_e2", "e2_wording_audit")}
CONTROL = "{runs}/e2-capacity-eval-1/out"
TASKS = ("quantity", "kinship", "rules", "calculator")
CHECKPOINTS = (2500, 5000, 7500)


def build(output, name, seed, data, polarity=None):
    inputs = dict(SCRIPTS)
    inputs["out/train/translator.json.gz"] = data
    if polarity:
        inputs["out/train/manifest.json"] = str(Path(data).parent / "manifest.json")
    evaluation = ["python", "-m", "slm_decomposition.unified_eval", "--reject-caps"]
    solver = f"{CONTROL}/weights/u1-solver.pt"
    steps = [["python", "-m", "slm_decomposition.train", "--config", "configs/e2-capacity.yaml", "--seed", str(seed),
              "--data", "{out}/train/translator.json.gz", "--output", "{out}/translator",
              "--save-at", ",".join(map(str, CHECKPOINTS))],
             ["python", f"{ANALYSIS}/make_u_eval.py", "--output", "{out}/panels"]]
    paths = {f"ck{n}": f"{{out}}/translator/checkpoint-{n}.pt" for n in CHECKPOINTS}
    paths["final"] = "{out}/translator/adapter.pt"
    for candidate, weights in paths.items():
        steps.append([*evaluation, "--inputs", "{out}/panels/inputs.json.gz", "--translator", weights,
                      "--solver", solver, "--output", f"{{out}}/{candidate}", "--mixed-adapter-layouts"])
    selection = ["python", "-m", "slm_decomposition.unified_metrics", "select-checkpoint",
                 "--inputs", "{out}/panels/inputs.json.gz", "--references", "{out}/panels/references.json.gz",
                 "--output", "{out}/selected.json"]
    for candidate, weights in paths.items():
        selection += ["--candidate", f"{candidate}={{out}}/{candidate}={weights}"]
    steps.append(selection)
    report = ["python", f"{ANALYSIS}/score_e2.py", "--root", "{out}", "--output", "{out}/comparison.json",
              "--baseline", f"u1={CONTROL}/u1", "--baseline", f"e2b-s17={CONTROL}/final"]
    for task in TASKS:
        report += ["--baseline", f"task-specific-{task}={CONTROL}/task-specific-{task}"]
    steps.append(report)
    audit = ["python", f"{ANALYSIS}/e2_wording_audit.py", "--output", "{out}/wording_audit.json",
             *[x for c in paths for x in ("--run", f"{c}={{out}}/{c}")],
             "--run", f"u1={CONTROL}/u1", "--run", f"e2b-s17={CONTROL}/final",
             "--run", f"task-specific={CONTROL}/task-specific-quantity"]
    if polarity:
        for stem in PANEL_STEMS:
            tier = stem.split("-")[1]
            panel = stem.replace(f"-{tier}-", f"-{tier}P-")
            for kind in ("inputs", "references"):
                inputs[f"out/polarity/{panel}.{kind}.json.gz"] = f"{polarity}/{panel}.{kind}.json.gz"
        inputs["out/polarity/manifest.json"] = f"{polarity}/manifest.json"
        make = ["python", f"{ANALYSIS}/make_u_eval.py", "--output", "{out}/polarity-panel"]
        for stem in PANEL_STEMS:
            tier = stem.split("-")[1]
            make += ["--panel", "quantity", "{out}/polarity", stem.replace(f"-{tier}-", f"-{tier}P-")]
        steps.append(make)
        arms = {"selected": ("{out}/selected.pt", []), "e2b-s17": (f"{{runs}}/e2-capacity-s17-1/out/translator/adapter.pt", []),
                "u1": (f"{CONTROL}/weights/u1-translator.pt", []),
                "task-specific": (f"{CONTROL}/weights/quantity.pt", ["--arm", "task_specific", "--tasks", "quantity"])}
        for label, (weights, extra) in arms.items():
            steps.append([*evaluation, "--inputs", "{out}/polarity-panel/inputs.json.gz", *extra, "--translator", weights,
                          *(["--solver", solver] if not extra else []), "--output", f"{{out}}/polarity-{label}",
                          *(["--mixed-adapter-layouts"] if label in ("selected", "e2b-s17") else [])])
            audit += ["--run", f"polarity-{label}={{out}}/polarity-{label}"]
        audit += ["--references", "{out}/polarity"]
    steps.append(audit)
    variant = "E2-d polarity counterexamples" if polarity else f"E2-b recipe, seed {seed}"
    spec = {"run_id": name, "stage": "E2", "image": "kernels", "expected_output_gb": 5.0,
            "purpose": f"{variant}: train, score checkpoints on the five dev panels, select, and compare with the "
                       "same-GPU controls of e2-capacity-eval-1.",
            "inputs": inputs, "steps": steps}
    write_json(output / f"{name}.json", spec)
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    parser.add_argument("--polarity-seed2", action="store_true", help="build only e2-polarity-s2-1")
    args = parser.parse_args()
    manifest = read_json(Path("runs/local/future-e2d/manifest.json"))
    if manifest["held_out_frames"] != ["collect_before", "take_for", "only_with_extra"]:
        raise ValueError("The E2-d split differs from the one written into FUTURE_EXPERIMENTS.md")
    if args.polarity_seed2:
        build(args.output, "e2-polarity-s2-1", 2, "runs/local/future-e2d/translator.json.gz",
              polarity="runs/local/future-e2d/panels")
    else:
        build(args.output, "e2-capacity-s2-1", 2, "runs/local/u1/translator.json.gz")
        build(args.output, "e2-polarity-s17-1", 17, "runs/local/future-e2d/translator.json.gz",
              polarity="runs/local/future-e2d/panels")
