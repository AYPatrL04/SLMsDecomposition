"""Write the E7 run specs (FUTURE_EXPERIMENTS E7; V100 cluster, same GPU type as the frozen controls).

Training (four small runs, in parallel): the decomposer and the hop reader on U1's MuSiQue budget of 2WikiMultiHopQA
data (8,000 examples each, 1,000 updates, U1's configs; make_e7_train.py), seeds 17 and 2 (the cross-scoring peer).
Evaluation (four small runs): the 500 dev questions in two halves split by evidence group, for two arms:
  zs  zero-shot: U1's selected translator and solver (trained on MuSiQue, no 2WikiMultiHopQA data), U2's seed-2 peers;
  tr  trained: the seed-17 E7 decomposer and reader, with the seed-2 ones as peers.
Comparison hops run in code (unified.compare_values) whenever the decomposition writes them in the trained format.

    python experiments/10-unified/specs/make_e7_specs.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPECS = ROOT / "experiments" / "10-unified" / "specs"
DATA = "runs/local/future-e7/train-u1budget"
PANELS = "runs/local/future-e7/prepared"
ROLES = {"dec": "decomposer", "read": "reader"}
PURPOSE = "E7, 2WikiMultiHopQA (second non-formal task)."


def train(role, seed):
    name = f"e7-{role}-s{seed}-1"
    file = ROLES[role]
    return name, {
        "run_id": name, "stage": "E7", "image": "base", "expected_output_gb": 0.2,
        "purpose": f"{PURPOSE} Train the {file} on 8,000 2WikiMultiHopQA examples (U1's MuSiQue budget, U1's config, "
                   f"1,000 updates), seed {seed}.",
        "inputs": {f"out/train/{file}.json.gz": f"{DATA}/{file}.json.gz", f"out/train/{file}.yaml": f"{DATA}/{file}.yaml",
                   "out/train/manifest.json": f"{DATA}/manifest.json"},
        "steps": [["python", "-m", "slm_decomposition.train", "--config", f"{{out}}/train/{file}.yaml", "--model", "0.8b",
                   "--data", f"{{out}}/train/{file}.json.gz", "--output", "{out}/adapter", "--seed", str(seed)]]}


def evaluate(arm, half):
    name = f"e7-{arm}-{half}-1"
    if arm == "zs":
        weights = ["--translator", "{runs}/u1-sweep-solvers-1/out/selected-translator.pt",
                   "--solver", "{runs}/u1-sweep-solvers-1/out/selected-solver.pt",
                   "--peer-translator", "{runs}/u2-v100-eval-1/out/weights/seed2-translator.pt",
                   "--peer-solver", "{runs}/u2-v100-eval-1/out/weights/seed2-solver.pt"]
        what = "zero-shot: U1's selected translator and solver with U2's seed-2 peers"
    else:
        weights = ["--translator", "{runs}/e7-dec-s17-1/out/adapter/adapter.pt",
                   "--solver", "{runs}/e7-read-s17-1/out/adapter/adapter.pt",
                   "--peer-translator", "{runs}/e7-dec-s2-1/out/adapter/adapter.pt",
                   "--peer-solver", "{runs}/e7-read-s2-1/out/adapter/adapter.pt"]
        what = "trained: the seed-17 E7 decomposer and reader with the seed-2 ones as peers"
    return name, {
        "run_id": name, "stage": "E7", "image": "base", "expected_output_gb": 0.1,
        "purpose": f"{PURPOSE} Evaluate dev half {half} ({what}).",
        "inputs": {"out/panels/inputs.json.gz": f"{PANELS}/dev-{half}/inputs.json.gz",
                   "out/panels/references.json.gz": f"{PANELS}/dev-{half}/references.json.gz"},
        "steps": [["python", "-m", "slm_decomposition.unified_eval", "--inputs", "{out}/panels/inputs.json.gz",
                   "--arm", "hybrid", "--output", "{out}/eval", *weights]]}


def main():
    specs = [train(role, seed) for role in ROLES for seed in (17, 2)]
    specs += [evaluate(arm, half) for arm in ("zs", "tr") for half in ("a", "b")]
    for name, spec in specs:
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print("\n".join(name for name, _ in specs))


if __name__ == "__main__":
    main()
