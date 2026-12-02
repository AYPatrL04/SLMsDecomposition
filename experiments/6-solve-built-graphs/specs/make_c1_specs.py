"""Writes the C1-dev run specs of plan Section 41 (run from the repository root after make_c1.py)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
PANELS = [f"{d}-{t}-dev" for d in ("D8", "D16", "D32") for t in ("F0", "F1", "F2")]
WEIGHTS = {"0.8b": "runs/a6000/sb-b0-0.8b-T-2/out/0.8b-T/checkpoint-800.pt",
           "2b": "runs/a6000/sb-b0-2b-T-2/out/2b-T/checkpoint-900.pt",
           "4b": "runs/a6000/sb-b0-4b-T-2/out/4b-T/checkpoint-800.pt"}


def spec(run_id, model, trained, cells, arms, image, purpose):
    inputs, steps = {}, []
    if trained:
        inputs[f"out/weights/{model}-T.pt"] = WEIGHTS[model]
    for source, panel in cells:
        inputs[f"out/inputs/{source}/{panel}.inputs.json.gz"] = f"runs/local/c1-inputs/{source}/{panel}.inputs.json.gz"
        step = ["python", "-m", "slm_decomposition.stepsolve", "--model", model]
        if trained:
            step += ["--weights", f"{{out}}/weights/{model}-T.pt"]
        steps.append(step + ["--inputs", f"{{out}}/inputs/{source}/{panel}.inputs.json.gz",
                             "--output", f"{{out}}/{source}/{panel}", "--arms", *arms])
    return {"run_id": run_id, "stage": "C1-dev", "image": image, "expected_output_gb": 0.05 * len(steps),
            "purpose": f"Plan Section 41, C1-dev (exploratory, development panels only): {purpose}",
            "inputs": inputs, "after": {str(i + 1): [] for i in range(len(steps))}, "steps": steps}


def main():
    k = ["step1", "step2", "step4"]
    every = [(s, p) for s in ("gold", "0.8b", "2b", "4b") for p in PANELS]
    pair = [(s, p) for s in ("gold", "0.8b") for p in PANELS]
    v100 = [("0.8b", "D16-F1-dev"), ("0.8b", "D16-F2-dev"), ("gold", "D16-F2-dev")]
    specs = {
        "c1-08b": spec("c1-08b-1", "0.8b", True, every, k, "kernels",
                       "the trained 0.8B step solver (LoRA, update 800) on graphs built by code from the gold facts and from the 0.8B, 2B and 4B translators' facts, nine dev panels"),
        "c1-2b": spec("c1-2b-1", "2b", True, pair, k, "kernels",
                      "the trained 2B step solver (LoRA, update 900) on graphs built from the gold facts and from the 0.8B translator's facts, nine dev panels"),
        "c1-frozen-2b": spec("c1-frozen-2b-1", "2b", False, pair, ["step1"], "kernels",
                             "the frozen 2B with worked examples, one update per call (the bar F*), on graphs built from the gold facts and from the 0.8B translator's facts, nine dev panels"),
        "c1v-08b": spec("c1v-08b-1", "0.8b", True, v100, k, "base",
                        "V100 check: the trained 0.8B step solver (update 800) on D16-F1 and D16-F2 graphs from the 0.8B translator and D16-F2 from gold; the same-GPU partner of c1v-4b-1 and a reproduction of c1-08b-1"),
        "c1v-4b": spec("c1v-4b-1", "4b", True, v100, k, "base",
                       "V100 check: the trained 4B step solver (update 800) on D16-F1 and D16-F2 graphs from the 0.8B translator and D16-F2 from gold; compared only with c1v-08b-1"),
    }
    for name, s in specs.items():
        (HERE / f"{name}.json").write_text(json.dumps(s, indent=1) + "\n")
        print(name, len(s["steps"]), "steps")


if __name__ == "__main__":
    main()
