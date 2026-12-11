"""Runs moved off the A40 cluster (user, December 8, 11:30 pm): Delta's queue had not started any job in about six hours.

- E8 Gemma runs move to the A6000 (the same GA102 chip as the A40, the same kernels image):
  e8-gemma-solver-a6000-1, the Gemma step solver (steps 11-14 of e8-gemma-train-a40-1, the first version's solver
  recipe in four resumable segments; the Gemma translator finished on the A40 and is unchanged), and
  e8-gemma-b3[cot]-{quantity,calculator}-a6000-1, copies of the A40 whole-question specs (make_e8_b3_specs.py).
  E8's evaluations should all run on one GPU type; from here on that is the A6000.
- E13 (medcalc-reread) moves to the V100: one self-contained run (baseline extraction and re-reads in the same run).

    python3 experiments/10-unified/specs/make_moved_specs.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def moved(src, run_id, note):
    spec = json.loads((HERE / f"{src}.json").read_text())
    spec["run_id"] = run_id
    spec["purpose"] = spec["purpose"] + " " + note
    return spec


def solver():
    train = json.loads((ROOT / "runs/a40/e8-gemma-train-a40-1/run.json").read_text())
    steps = train["steps"][10:14]
    if not all("unified-solver-gemma.yaml" in " ".join(s) for s in steps):
        raise SystemExit("expected the four solver segments as steps 11-14")
    return {"run_id": "e8-gemma-solver-a6000-1", "stage": "E8", "image": "kernels", "expected_output_gb": 0.5,
            "purpose": ("E8: the Gemma 3 1B step solver (the first version's solver recipe, 3,576 updates, seed 17) in four "
                        "resumable segments; steps 11-14 of e8-gemma-train-a40-1, moved to the A6000 (user, December 8). "
                        "The Gemma translator finished on the A40 (runs/a40/e8-gemma-train-a40-1)."),
            "inputs": {"code/src/slm_decomposition/model.py": "experiments/10-unified/e8/overlay/model.py",
                       "out/configs/unified-solver-gemma.yaml": "experiments/10-unified/e8/configs/unified-solver-gemma.yaml",
                       "out/train/solver.json.gz": "runs/local/u1/solver.json.gz"},
            "steps": steps}


if __name__ == "__main__":
    specs = [solver()]
    for name in ("e8-gemma-b3-quantity", "e8-gemma-b3-calculator", "e8-gemma-b3cot-quantity", "e8-gemma-b3cot-calculator"):
        specs.append(moved(f"{name}-a40-1", f"{name}-a6000-1", "Moved from the A40 to the A6000 (user, December 8)."))
    reread = moved("medcalc-reread-a40-1", "medcalc-reread-v100-1",
                   "Moved from the A40 to the V100 (user, December 8); baseline and re-reads on the same V100.")
    reread["purpose"] = reread["purpose"].replace(" Baseline and re-reads on the same A40.", "")
    specs.append(reread)
    for spec in specs:
        (HERE / f"{spec['run_id']}.json").write_text(json.dumps(spec, indent=1) + "\n")
        print(spec["run_id"], len(spec["steps"]), "steps")
