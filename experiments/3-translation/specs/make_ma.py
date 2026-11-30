"""Write the stage files of plan Section 38 (MA: MedCalc reliability, Stage A) for the A6000 server (GPU 0).

One server for the whole study: the X2-2 MedCalc translators were trained and first run on the A6000 server (A6000s), so
every MA candidate is generated and scored there too. Greedy outputs already exist (x2-translate-2 on dev, x2-test-1
on test) and are uploaded unchanged; each run adds seeded samples 1-8 of both translators (T=0.7, top-p 0.95) and
scores all 18 candidate files per item: units with cross-scoring, V0, and log-probabilities under both translators.

    python3 experiments/3-translation/specs/make_ma.py dev     # ma-dev-1 (no test data)
    python3 experiments/3-translation/specs/make_ma.py test    # ma-test-1 (written only after Section 38 is frozen)
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SAMPLES = 8
FOLDERS = ["greedy"] + [f"sample{k}" for k in range(1, SAMPLES + 1)]
ADAPTER = {"0.8b": "{out}/adapters/medcalc-0.8b-final.pt", "4b": "{out}/adapters/medcalc-4b-update-250.pt"}
INPUTS = {"out/adapters/medcalc-0.8b-final.pt": "runs/a6000/x2-translate-2/out/medcalc-0.8b/adapter.pt",
          "out/adapters/medcalc-4b-update-250.pt": "runs/a6000/x2-translate-2/out/medcalc-4b/adapter.pt"}
GREEDY = {"dev": {"0.8b": "runs/a6000/x2-translate-2/out/medcalc-0.8b/dev-final/outputs.json",
                  "4b": "runs/a6000/x2-translate-2/out/medcalc-4b/dev-update-250/outputs.json"},
          "test": {"0.8b": "runs/a6000/x2-test-1/out/medcalc-0.8b/test-final/outputs.json",
                   "4b": "runs/a6000/x2-test-1/out/medcalc-4b/test-update-250/outputs.json"}}
PURPOSE = "Plan Section 38 (MA, MedCalc reliability, Stage A) on the A6000 server (GPU 0)"


def generate(split, folder, size):
    return ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "medcalc", "--config", "configs/medcalc.yaml",
            "--model", size, "--adapter", ADAPTER[size], "--inputs", f"data/medcalc/{split}.inputs.json.gz",
            "--output", f"{{out}}/{split}/{folder}/{size}", "--sample", folder[len("sample"):]]


def write(split):
    run = f"ma-{split}-1"
    steps = [generate(split, f, size) for size in ("0.8b", "4b") for f in FOLDERS[1:]]
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "medcalc", "--split", split, "--cross"]
    for size in ("0.8b", "4b"):
        units += [x for f in FOLDERS for x in ("--source", f"{size}={{out}}/{split}/{f}/{size}/outputs.json")]
    units += ["--output", f"{{out}}/{split}/units"]
    limit = ["--limit-files", f"{{out}}/{split}/units/units-medcalc-{split}.json.gz"]
    steps.append(units)
    steps.append(["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", f"{{out}}/{split}/scores/v0"] + limit)
    for size in ("4b", "0.8b"):
        steps.append(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size,
                      "--adapter-clutrr", ADAPTER[size], "--adapter-medcalc", ADAPTER[size],
                      "--output", f"{{out}}/{split}/scores/logprob"] + limit)
    inputs = dict(INPUTS)
    inputs.update({f"out/{split}/greedy/{size}/outputs.json": p for size, p in GREEDY[split].items()})
    spec = {"run_id": run, "stage": "MA", "image": "kernels", "expected_output_gb": 0.5,
            "purpose": f"{PURPOSE}, MedCalc {split}: seeded samples 1-{SAMPLES} of the X2-2 MedCalc translators (0.8B final, "
                       f"4B update 250) on top of their greedy outputs, then scoring all {2 * len(FOLDERS)} candidate files: "
                       f"units with cross-scoring, V0, and log-probabilities under both translators. No training.",
            "inputs": inputs, "steps": steps}
    (HERE / f"ma-{split}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(run, len(steps), "steps")


if __name__ == "__main__":
    write({"dev": "dev", "test": "test"}[sys.argv[1]])
