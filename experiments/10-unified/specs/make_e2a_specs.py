"""Run specs for 2a, the whole-passage translator on the same executor (A6000, kernels image, development panels).

e2a-whole-s{17,2}-a6000-1: train on runs/local/future-e2a (make_e2a_whole.py: 4,000 updates, checkpoints at
500/1,000/2,000/3,000), build the development panels (make_u_eval.py, the same panels as the final version's runs),
keep MathGAP and CLUTRR, run each checkpoint through the frozen pipeline with whole-passage translation
(e2a/whole_passage.py; the final version's step solver; output cap from the data manifest; --reject-caps), and choose
the checkpoint by the final version's rule (unified_metrics select-checkpoint). The paired comparison with the final
version (runs/a6000/e3e5-e2d-a6000-1, same panels, same GPU type) is read out on the Mac.

    python3 experiments/10-unified/specs/make_e2a_specs.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = "runs/local/future-e2a"
CHECKPOINTS = (500, 1000, 2000, 3000)


def spec(seed):
    cap = str(json.loads((ROOT / DATA / "manifest.json").read_text())["cap"])
    candidates = [(f"ck{n}", f"{{out}}/translator/checkpoint-{n}.pt") for n in CHECKPOINTS]
    candidates.append(("final", "{out}/translator/adapter.pt"))
    steps = [
        ["python", "-m", "slm_decomposition.train", "--config", "{out}/train/whole.yaml",
         "--data", "{out}/train/whole.json.gz", "--seed", str(seed), "--output", "{out}/translator",
         "--save-at", ",".join(map(str, CHECKPOINTS))],
        ["python", "experiments/10-unified/analysis/make_u_eval.py", "--output", "{out}/panels-all"],
        ["python", "experiments/10-unified/e2a/whole_passage.py", "subset", "--panels", "{out}/panels-all",
         "--output", "{out}/panels"]]
    for name, weights in candidates:
        steps.append(["python", "experiments/10-unified/e2a/whole_passage.py", "eval", "--inputs",
                      "{out}/panels/inputs.json.gz", "--output", f"{{out}}/{name}", "--whole", weights,
                      "--solver", "{out}/weights/u1-solver.pt", "--cap", cap, "--reject-caps"])
    steps.append(["python", "-m", "slm_decomposition.unified_metrics", "select-checkpoint", "--inputs",
                  "{out}/panels/inputs.json.gz", "--references", "{out}/panels/references.json.gz",
                  "--output", "{out}/selected.json",
                  *[x for name, weights in candidates for x in ("--candidate", f"{name}={{out}}/{name}={weights}")]])
    return {
        "run_id": f"e2a-whole-s{seed}-a6000-1", "stage": "2a", "image": "kernels", "expected_output_gb": 1.5,
        "purpose": (f"2a (NEXT_STEP_FEEDBACK_DRAFT.md; FUTURE_EXPERIMENTS.md), development: the whole-passage 0.8B "
                    f"translator, seed {seed}, the final version's recipe on MathGAP and CLUTRR whole passages "
                    f"(4,000 updates), run through the frozen pipeline with the same executor and step solver, "
                    f"checkpoint chosen by the final version's rule; output cap {cap} tokens."),
        "inputs": {
            "out/train/whole.json.gz": f"{DATA}/whole.json.gz", "out/train/whole.yaml": f"{DATA}/whole.yaml",
            "out/train/manifest.json": f"{DATA}/manifest.json",
            "out/weights/u1-solver.pt": "runs/a6000/e2-capacity-eval-1/out/weights/u1-solver.pt",
            "code/experiments/10-unified/e2a/whole_passage.py": "experiments/10-unified/e2a/whole_passage.py",
            "code/experiments/10-unified/analysis/make_u_eval.py": "experiments/10-unified/analysis/make_u_eval.py"},
        "steps": steps}


if __name__ == "__main__":
    for seed in (17, 2):
        s = spec(seed)
        (HERE / f"{s['run_id']}.json").write_text(json.dumps(s, indent=1) + "\n")
        print(s["run_id"], len(s["steps"]), "steps")
