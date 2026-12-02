"""Writes the TR run specs of plan Section 42 (run from the repository root)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
SIZES = ("0.8b", "2b", "4b")
DEV = [f"{d}-{t}-dev" for d in ("D8", "D16", "D32") for t in ("F1", "F2")]
ARMS = ("pair", "lb3", "own", "other", "vote")
SOLVER = "runs/a6000/sb-b0-0.8b-T-2/out/0.8b-T/checkpoint-800.pt"


def tr_spec(run_id, panels, purpose, image="kernels"):
    inputs = {f"out/weights/a3-{s}.pt": f"runs/a6000/t1a-sweep-1/out/a3-{s}/adapter.pt" for s in SIZES}
    inputs["out/weights/solver-0.8b.pt"] = SOLVER
    for s in SIZES:
        for p in panels:
            d, t, _ = p.split("-")
            inputs[f"out/t1a/{s}/{d.lower()}-{t.lower()}/outputs.json"] = \
                f"runs/a6000/t1a-sweep-1/out/{s}/{d.lower()}-{t.lower()}/outputs.json"
    common = ["--data", "data/phase2", "--translations", "{out}/t1a", "--layout", "t1a", "--panels", *panels]
    rt = ["python", "-m", "slm_decomposition.retranslate"]
    steps = [rt + ["units", *common, "--output", "{out}/units.json.gz"],
             rt + ["sample", "--adapter", "{out}/weights/a3-0.8b.pt", "--units", "{out}/units.json.gz",
                   "--samples", "8", "--output", "{out}/samples"],
             rt + ["candidates", "--units", "{out}/units.json.gz", "--samples", "{out}/samples/samples.json",
                   "--output", "{out}/candidates.json.gz"]]
    for s in SIZES:
        steps.append(["python", "-m", "slm_decomposition.graph_review", "--config", "configs/translate.yaml",
                      "--model", s, "--adapter", f"{{out}}/weights/a3-{s}.pt", "--shots", "0",
                      "--units", "{out}/candidates.json.gz", "--output", "{out}/scores", "--label", f"a3-{s}"])
    steps.append(rt + ["choose", "--units", "{out}/units.json.gz", "--samples", "{out}/samples/samples.json",
                       "--scores", "{out}/scores", *common, "--arms", *ARMS, "--output", "{out}/arms"])
    for arm in ARMS:
        for p in panels:
            steps.append(["python", "-m", "slm_decomposition.stepsolve", "--model", "0.8b",
                          "--weights", "{out}/weights/solver-0.8b.pt", "--inputs", f"{{out}}/arms/{arm}/{p}.inputs.json.gz",
                          "--output", f"{{out}}/solve/{arm}/{p}", "--arms", "step1"])
    return {"run_id": run_id, "stage": "TR", "image": image, "expected_output_gb": 0.3,
            "purpose": f"Plan Section 42, TR (exploratory, development panels only): {purpose}",
            "inputs": inputs, "steps": steps}


def main():
    spec = tr_spec("tr1-dev-1", DEV, "re-translate the sentences the three T1a translators disagree on (0.8B samples, "
                   "chosen by translator probabilities or a vote), rebuild the graph and solve with the trained 0.8B, "
                   "F1 and F2 dev panels at D8, D16 and D32")
    (HERE / "tr1-dev.json").write_text(json.dumps(spec, indent=1) + "\n")
    print("tr1-dev", len(spec["steps"]), "steps")


if __name__ == "__main__":
    main()
