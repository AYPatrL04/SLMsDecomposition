"""Writes the B1 run specs of plan Section 43 (run from the repository root). b1-solve is written once the
adoption rule has been applied to TR1-dev (Section 43, step 3): python make_b1_specs.py --solve-arm ARM."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
SIZES = ("0.8b", "2b", "4b")
PANELS = ["D16-F1-test", "D16-F2-test", "D32-F1-test", "D32-F2-test"]
TR_ARMS = ("base", "pair", "lb3", "own", "other", "vote")
DATA = "data/b1-fresh"
A3 = {f"out/weights/a3-{s}.pt": f"runs/a6000/t1a-sweep-1/out/a3-{s}/adapter.pt" for s in SIZES}
SOLVERS = {"0.8b": "runs/a6000/sb-b0-0.8b-T-2/out/0.8b-T/checkpoint-800.pt",
           "4b": "runs/a6000/sb-b0-4b-T-2/out/4b-T/checkpoint-800.pt"}
PURPOSE = "Plan Section 43, B1 on translated graphs (pre-registered; fresh panels): "


def translate():
    steps = [["python", "-m", "slm_decomposition.translate", "run", "--config", "configs/translate.yaml", "--model", s,
              "--adapter", f"{{out}}/weights/a3-{s}.pt", "--inputs", f"{DATA}/{p}.inputs.json.gz", "--output",
              f"{{out}}/{s}/{p}"] for s in SIZES for p in PANELS]
    return {"run_id": "b1-translate-1", "stage": "B1", "image": "kernels", "expected_output_gb": 0.5,
            "purpose": PURPOSE + "the trained T1a translators (0.8B, 2B, 4B) translate the fresh passages greedily",
            "inputs": dict(A3), "after": {str(i + 1): [] for i in range(len(steps))}, "steps": steps}


def review():
    rt = ["python", "-m", "slm_decomposition.retranslate"]
    common = ["--data", DATA, "--translations", "{runs}/b1-translate-1/out", "--layout", "plain", "--panels", *PANELS]
    steps = [rt + ["units", *common, "--output", "{out}/units.json.gz"],
             rt + ["sample", "--adapter", "{out}/weights/a3-0.8b.pt", "--units", "{out}/units.json.gz", "--samples", "8",
                   "--output", "{out}/samples"],
             rt + ["candidates", "--units", "{out}/units.json.gz", "--samples", "{out}/samples/samples.json",
                   "--output", "{out}/candidates.json.gz"]]
    steps += [["python", "-m", "slm_decomposition.graph_review", "--config", "configs/translate.yaml", "--model", s,
               "--adapter", f"{{out}}/weights/a3-{s}.pt", "--shots", "0", "--units", "{out}/candidates.json.gz",
               "--output", "{out}/scores", "--label", f"a3-{s}"] for s in SIZES]
    steps.append(rt + ["choose", "--units", "{out}/units.json.gz", "--samples", "{out}/samples/samples.json",
                       "--scores", "{out}/scores", *common, "--arms", *TR_ARMS, "--output", "{out}/arms"])
    steps.append(rt + ["sentences", "--data", DATA, "--arms-dir", "{out}/arms", "--arms", *TR_ARMS, "--panels", *PANELS,
                       "--output", "{out}/sentences.json.gz"])
    steps += [["python", "-m", "slm_decomposition.graph_review", "--config", "configs/translate.yaml", "--model", s,
               "--adapter", f"{{out}}/weights/a3-{s}.pt", "--shots", "0", "--units", "{out}/sentences.json.gz",
               "--output", "{out}/sentence-scores", "--label", f"a3-{s}"] for s in ("2b", "4b")]
    after = {"4": [3], "5": [3], "6": [3], "7": [4, 5, 6], "8": [7], "9": [8], "10": [8]}
    return {"run_id": "b1-review-1", "stage": "B1", "image": "kernels", "expected_output_gb": 0.5,
            "purpose": PURPOSE + "the TR review (flag, sample, score, choose) of the 0.8B's translations, and P_other of every final sentence",
            "inputs": dict(A3), "after": after, "steps": steps}


def solve(arm):
    graphs = lambda a, p: f"{{runs}}/b1-review-1/out/arms/{a}/{p}.inputs.json.gz"  # noqa: E731
    steps = []
    for p in PANELS:
        steps.append(["python", "-m", "slm_decomposition.stepsolve", "--model", "0.8b", "--weights", "{out}/weights/0.8b-T.pt",
                      "--inputs", graphs(arm, p), "--output", f"{{out}}/0.8b-T/{arm}/{p}", "--arms", "step1"])
        steps.append(["python", "-m", "slm_decomposition.stepsolve", "--model", "2b",
                      "--inputs", graphs(arm, p), "--output", f"{{out}}/2b-F/{arm}/{p}", "--arms", "step1"])
        steps.append(["python", "-m", "slm_decomposition.stepsolve", "--model", "4b", "--weights", "{out}/weights/4b-T.pt",
                      "--inputs", graphs(arm, p), "--output", f"{{out}}/4b-T/{arm}/{p}", "--arms", "step1"])
        if arm != "base":
            steps.append(["python", "-m", "slm_decomposition.stepsolve", "--model", "0.8b", "--weights", "{out}/weights/0.8b-T.pt",
                          "--inputs", graphs("base", p), "--output", f"{{out}}/0.8b-T/base/{p}", "--arms", "step1"])
    return {"run_id": "b1-solve-1", "stage": "B1", "image": "kernels", "expected_output_gb": 0.5,
            "purpose": PURPOSE + f"the trained 0.8B, frozen 2B and trained 4B step solvers (k = 1) on the {arm} graphs",
            "inputs": {"out/weights/0.8b-T.pt": SOLVERS["0.8b"], "out/weights/4b-T.pt": SOLVERS["4b"]},
            "after": {str(i + 1): [] for i in range(len(steps))}, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve-arm", choices=TR_ARMS)
    args = parser.parse_args()
    specs = {"b1-translate": translate(), "b1-review": review()}
    if args.solve_arm:
        specs["b1-solve"] = solve(args.solve_arm)
    for name, spec in specs.items():
        (HERE / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
        print(name, len(spec["steps"]), "steps")


if __name__ == "__main__":
    main()
