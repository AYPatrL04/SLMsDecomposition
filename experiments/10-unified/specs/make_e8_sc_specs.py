"""E8 uncertainty baselines for Gemma 3 1B (user, December 10: "schedule more runs", FUTURE_EXPERIMENTS 2e / E8 decision
"eight-sample self-consistency (a few A6000 hours)"): 8-sample self-consistency and P(True) on the Gemma pipeline's
fixed development answers (selected checkpoint ck7500, e8-gemma-eval-a6000-1), per task, with ProofWriter's
all-theory rule, exactly as the Qwen E3 rerun (e3e5-e2d-a6000-1, uncertainty-s17) but with Gemma's config and model.
Learn-then-Test (E5) runs on the Mac from the saved outputs. One A6000, the GPU type of every Gemma evaluation and of
the Qwen comparison. Development only; one seed, so no cross score.

Code: the E8 overlays of model.py (loader) and e3_uncertainty_pilot.py (--config/--model; summary limited to the
scores the run has), staged over the originals so E10's hashed copies stay unchanged. Smoke-tested on the Mac
(December 10: two MathGAP, MedCalc and MuSiQue questions; samples, P(True) and summaries written).

Steps run fastest first (Qwen A6000 minutes: ProofWriter 28, MuSiQue 34, MedCalc 59, CLUTRR 148, MathGAP 325;
Gemma's pipeline ran about 1.15 times Qwen's time), about 11-12 hours in all.

    python3 experiments/10-unified/specs/make_e8_sc_specs.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = "runs/a6000/e8-gemma-eval-a6000-1/out"
TASKS = ("rules", "hops", "calculator", "kinship", "quantity")


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main():
    selected = json.loads((ROOT / EVAL / "selected.json").read_text())["selected"]
    manifest = json.loads((ROOT / EVAL / selected / "manifest.json").read_text())
    translator = f"{EVAL}/weights/translator-{selected}.pt"
    if manifest["adapters"]["translator"] != sha(translator) or manifest["adapters"]["solver"] != sha(f"{EVAL}/weights/solver.pt"):
        raise SystemExit("weights differ from the ones that made the fixed answers")
    inputs = {
        "out/panels/inputs.json.gz": f"{EVAL}/panels/inputs.json.gz",
        "out/panels/references.json.gz": f"{EVAL}/panels/references.json.gz",
        f"out/{selected}/manifest.json": f"{EVAL}/{selected}/manifest.json",
        f"out/{selected}/outputs.json": f"{EVAL}/{selected}/outputs.json",
        "out/weights/translator.pt": translator,
        "out/weights/solver.pt": f"{EVAL}/weights/solver.pt",
        "out/configs/unified-translator-gemma.yaml": f"{EVAL}/configs/unified-translator-gemma.yaml",
        "code/src/slm_decomposition/model.py": "experiments/10-unified/e8/overlay/model.py",
        "code/experiments/10-unified/analysis/e3_uncertainty_pilot.py": "experiments/10-unified/e8/overlay/e3_uncertainty_pilot.py"}
    steps = [["python", "experiments/10-unified/analysis/e3_uncertainty_pilot.py", "--task", t, "--u2", "{out}",
              "--run", selected, "--translator", "{out}/weights/translator.pt", "--solver", "{out}/weights/solver.pt",
              "--config", "{out}/configs/unified-translator-gemma.yaml", "--model", "gemma1b",
              "--mixed-adapter-layouts", "--all-theory", "--output", f"{{out}}/uncertainty/{t}"] for t in TASKS]
    spec = {"run_id": "e8-gemma-sc-a6000-1", "stage": "E8", "image": "kernels", "expected_output_gb": 3.0,
            "purpose": "E8 (user, December 10): Gemma 3 1B 8-sample self-consistency and P(True) on the pipeline's fixed "
                       f"development answers (checkpoint {selected}), the Qwen E3 protocol with Gemma's config; one seed, "
                       "no cross score. Overlays: model.py and e3_uncertainty_pilot.py (E8 copies).",
            "inputs": inputs, "steps": steps}
    (HERE / "e8-gemma-sc-a6000-1.json").write_text(json.dumps(spec, indent=1) + "\n")
    print("e8-gemma-sc-a6000-1", {k: sha(v)[:12] for k, v in inputs.items() if k.startswith(("out/weights", "code/"))})


if __name__ == "__main__":
    main()
