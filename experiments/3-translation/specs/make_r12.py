"""Write the stage files of plan Section 37 (R1 and R2 on fresh set 6, test6).

V100-cluster study (one server). Seed-17 translators: the X2-2 0.8B and the new 4B (Section 29, update 660), as in
Section 36. Greedy and seeded samples 1-16 of both translators on test6; the new 4B's dev samples 9-16 (its greedy
and samples 1-8 exist from f5-dev-g1-1 and f5-dev-g2-1; the 0.8B's dev candidates exist from v4-dev-1, v6-dev-g1-1 and
v6-dev-g2-1). One scoring job per split over all 34 candidate files: `units --cross`, V0, and log-probabilities under
both translators (sharded). Scoring jobs read generation outputs through {runs} (uploaded inputs for files fetched
earlier) and are launched with --after the generation jobs.

    python3 experiments/3-translation/specs/make_r12.py dev      # dev generation only (no test6 needed)
    python3 experiments/3-translation/specs/make_r12.py test6    # test6 generation and both scoring jobs
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FOLDERS = ["greedy"] + [f"sample{k}" for k in range(1, 17)]
INPUTS = {"out/adapters/clutrr-0.8b-final.pt": "runs/a6000/x2-translate-2/out/clutrr-0.8b/adapter.pt",
          "out/adapters/clutrr-4b-full.pt": "runs/v100/l4-seed17-1/out/chosen/clutrr-4b.pt"}
ADAPTER = {"0.8b": "{out}/adapters/clutrr-0.8b-final.pt", "4b": "{out}/adapters/clutrr-4b-full.pt"}
NAME = {"0.8b": "the X2-2 0.8B", "4b": "the new 4B (Section 29, update 660)"}
PURPOSE = "Plan Section 37 (R1 and R2, pre-registered) on the V100 cluster, CLUTRR"
EXP = "runs/v100"
# Dev candidates fetched earlier: the 0.8B's from V4/V6, the new 4B's greedy and samples 1-8 from F5.
DEV_08 = {f: f"{EXP}/{'v4-dev-1' if f in FOLDERS[:5] else ('v6-dev-g1-1' if int(f[6:]) % 2 else 'v6-dev-g2-1')}"
             f"/out/dev/{f}/0.8b/outputs.json" for f in FOLDERS}
DEV_4_F5 = {f: f"{EXP}/{'f5-dev-g1-1' if f == 'greedy' or int(f[6:]) % 2 == 0 else 'f5-dev-g2-1'}/out/dev/{f}/4b/outputs.json"
            for f in FOLDERS[:9]}
DEV_GEN = {"r12-dev-g1-1": [f"sample{k}" for k in (9, 11, 13, 15)], "r12-dev-g2-1": [f"sample{k}" for k in (10, 12, 14, 16)]}


def generate(split, folder, size):
    cmd = ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "clutrr", "--config", "configs/clutrr.yaml",
           "--model", size, "--adapter", ADAPTER[size], "--inputs", f"data/clutrr/{split}.inputs.json.gz",
           "--output", f"{{out}}/{split}/{folder}/{size}"]
    return cmd + (["--sample", folder[len("sample"):]] if folder != "greedy" else [])


def write(spec):
    (HERE / f"{spec['run_id'][:-2]}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(spec["run_id"], len(spec["steps"]), "steps")


def gen_job(run, split, size, folders):
    write({"run_id": run, "stage": "R12", "image": "base", "expected_output_gb": 0.05,
           "purpose": f"{PURPOSE} {split}: generation, {NAME[size]}, {', '.join(folders)} (T=0.7, top-p 0.95 for samples). "
                      f"No training.",
           "inputs": {k: v for k, v in INPUTS.items() if ADAPTER[size].endswith(Path(k).name)},
           "after": {str(i): [] for i in range(1, len(folders) + 1)}, "steps": [generate(split, f, size) for f in folders]})
    return {f: f"{{runs}}/{run}/out/{split}/{f}/{size}/outputs.json" for f in folders}


def score_job(run, split, sources, shards, uploads):
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", split, "--cross"]
    for size in ("0.8b", "4b"):
        units += [x for f in FOLDERS for x in ("--source", f"{size}={sources[size][f]}")]
    units += ["--output", f"{{out}}/{split}/units"]
    limit = ["--limit-files", f"{{out}}/{split}/units/units-clutrr-{split}.json.gz"]
    steps = [units, ["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", f"{{out}}/{split}/scores/v0"] + limit]
    for size in ("4b", "0.8b"):
        for i in range(1, shards[size] + 1):
            steps.append(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", size,
                          "--adapter-clutrr", ADAPTER[size], "--adapter-medcalc", ADAPTER[size],
                          "--output", f"{{out}}/{split}/scores/logprob"] + limit + ["--shard", f"{i}/{shards[size]}"])
    write({"run_id": run, "stage": "R12", "image": "base", "expected_output_gb": 0.5,
           "purpose": f"{PURPOSE} {split}: scoring the pair 0.8B + the new 4B over greedy and samples 1-16 of both: units "
                      f"with cross-scoring, V0, and every candidate's log-probability under both translators (sharded). "
                      f"No training.",
           "inputs": dict(INPUTS, **uploads), "after": {"1": [], **{str(i): [1] for i in range(2, len(steps) + 1)}},
           "steps": steps})


def dev():
    for run, folders in DEV_GEN.items():
        gen_job(run, "dev", "4b", folders)


def test6():
    t08 = {}
    for j in range(2):
        t08.update(gen_job(f"r12-test6-08-g{j + 1}-1", "test6", "0.8b", FOLDERS[j::2]))
    t4 = {}
    for j in range(6):
        t4.update(gen_job(f"r12-test6-4b-g{j + 1}-1", "test6", "4b", FOLDERS[j::6]))
    score_job("r12-test6-score-1", "test6", {"0.8b": t08, "4b": t4}, {"4b": 8, "0.8b": 4}, {})
    # dev scoring: earlier files are uploaded; the new 4B's samples 9-16 are read from r12-dev-g1/g2 through {runs}
    dev4 = {f: f"{{out}}/dev/{f}/4b/outputs.json" for f in FOLDERS[:9]}
    for run, folders in DEV_GEN.items():
        dev4.update({f: f"{{runs}}/{run}/out/dev/{f}/4b/outputs.json" for f in folders})
    dev08 = {f: f"{{out}}/dev/{f}/0.8b/outputs.json" for f in FOLDERS}
    uploads = {f"out/dev/{f}/0.8b/outputs.json": p for f, p in DEV_08.items()}
    uploads.update({f"out/dev/{f}/4b/outputs.json": p for f, p in DEV_4_F5.items()})
    score_job("r12-dev-score-1", "dev", {"0.8b": dev08, "4b": dev4}, {"4b": 6, "0.8b": 3}, uploads)


if __name__ == "__main__":
    {"dev": dev, "test6": test6}[sys.argv[1]]()
