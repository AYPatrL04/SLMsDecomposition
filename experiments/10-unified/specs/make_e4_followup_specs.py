"""Create E4 development baseline jobs on the already pinned U1 panels."""
import argparse
from pathlib import Path

from slm_decomposition.common import read_json, write_json


ANALYSIS = "experiments/10-unified/analysis"
PANELS = "{runs}/u1-v100-eval-1/out/panels"
TASKS = ("quantity", "kinship", "rules", "calculator")


def spec(name, purpose, steps, inputs=None):
    return {"run_id": name, "stage": "E4", "image": "base", "expected_output_gb": 0.35,
            "purpose": purpose, "inputs": inputs or {}, "steps": steps}


def whole(task, train):
    cfg = f"{{out}}/train/{task}.yaml"
    return spec(f"e4-b3-{task}-s17-1", "Same-source-parent whole-question 0.8B SFT with matched U1 update budget.", [
        ["python", "-m", "slm_decomposition.train", "--config", cfg, "--model", "0.8b",
         "--data", f"{{out}}/train/{task}.json.gz", "--output", "{out}/adapter"],
        ["python", f"{ANALYSIS}/e4_whole_sft.py", "eval", "--task", task, "--panels", PANELS,
         "--config", cfg, "--adapter", "{out}/adapter/adapter.pt", "--output", "{out}/eval"],
    ], {f"out/train/{name}": str(train / name) for name in (f"{task}.yaml", f"{task}.json.gz", "manifest.json")})



def formal(task):
    return spec(f"e4-b5-{task}-1", "U1 translator and a formal solver, with one syntax-triggered regeneration.", [
        ["python", f"{ANALYSIS}/e4_formal.py", "--task", task, "--panels", PANELS,
         "--adapter", "{runs}/u1-sweep-solvers-1/out/selected-translator.pt", "--output", "{out}/eval"],
    ])


def claim_step(task, sources, limit=None):
    return ["python", f"{ANALYSIS}/e4_claim_gate.py", "--task", task, "--panels", PANELS,
            "--adapter", "{runs}/u1-sweep-solvers-1/out/selected-solver.pt",
            "--peer", "{runs}/u2-v100-eval-1/out/weights/seed2-solver.pt",
            "--output", f"{{out}}/{task}", "--source", *sources,
            *(["--limit", str(limit)] if limit else [])]


def claim_specs():
    old = [f"{{runs}}/e4-frozen-08b-cot-2/out/cot-0.8b/part-{k}" for k in range(3)]
    b2 = [f"{{runs}}/e4-frozen-4b-cot-3{'a' if k < 3 else 'b'}/out/cot-4b/part-{k}" for k in range(6)]
    yield spec("e4-b4-pilot-1", "Test post-hoc gating on 64 existing 0.8B CoT predictions per supported panel.",
               [claim_step(task, old, 64) for task in ("kinship", "calculator", "hops")])
    yield spec("e4-b4-b2-1", "Score the frozen 4B reasoning-first predictions with the post-hoc gate.",
               [claim_step(task, b2) for task in (*TASKS, "hops")])
    b3_hops = "{out}/b3-hops"
    hops = ["python", f"{ANALYSIS}/e4_whole_sft.py", "eval", "--task", "hops", "--panels", PANELS,
            "--config", "{runs}/future-e1-inputs-20261202/whole.yaml",
            "--adapter", "{runs}/e1-whole-s17-selection/out/evaluation/selected.pt", "--output", b3_hops]
    yield spec("e4-b4-b3-formal-1", "Apply the post-hoc gate to fixed formal-task B3 predictions.",
               [claim_step(task, [f"{{runs}}/e4-b3-{task}-s17-1/out/eval"]) for task in TASKS])
    yield spec("e4-b4-b3-hops-1", "Apply the post-hoc gate to the fixed MuSiQue whole-question SFT predictions.",
               [hops, claim_step("hops", [b3_hops])])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert set(read_json(args.train / "manifest.json")["tasks"]) == set(TASKS)
    args.output.mkdir(parents=True, exist_ok=True)
    for run in (*(whole(task, args.train) for task in TASKS), *(formal(task) for task in TASKS), *claim_specs()):
        write_json(args.output / f"{run['run_id']}.json", run)


if __name__ == "__main__":
    main()
