"""Write the stage files of plan Section 36 (F5: the full-schedule CLUTRR 4B on fresh stories, test5).

V100-cluster study (one server). Seed-17 translators: the X2-2 0.8B, the earlier X2-2 4B (update 100) and the new 4B
(Section 29, update 660). Greedy and seeded samples 1-8 of each on test5; the new 4B also on dev. Two scoring jobs on
test5, one per pair (0.8B + new 4B, 0.8B + earlier 4B), because log-probability keys name the size, not the checkpoint;
each runs `units --cross`, V0 and both translators' log-probabilities. One dev scoring job for the new pair (the earlier
pair's dev scores exist: v6-dev-score-1, vxe-dev-1). Scoring jobs read generation outputs through {runs} and are
launched with --after the generation jobs.
Seeds 2 and 3 (Section 36.1): the same test5 generation and per-pair scoring with that seed's 0.8B (s-seed<s>-1), earlier
4B (s-seed<s>-1, update 250) and new 4B (l4-seed<s>-1); run ids f5-s<seed>-...; no dev runs.

    python3 experiments/3-translation/specs/make_f5.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDERS = ["greedy"] + [f"sample{k}" for k in range(1, 9)]
INPUTS = {"out/adapters/clutrr-0.8b-final.pt": "runs/a6000/x2-translate-2/out/clutrr-0.8b/adapter.pt",
          "out/adapters/clutrr-4b-update-100.pt": "runs/a6000/x2-translate-2/out/clutrr-4b/checkpoint-100.pt",
          "out/adapters/clutrr-4b-full.pt": "runs/v100/l4-seed17-1/out/chosen/clutrr-4b.pt"}
ADAPTER = {"0.8b": "{out}/adapters/clutrr-0.8b-final.pt", "old": "{out}/adapters/clutrr-4b-update-100.pt",
           "new": "{out}/adapters/clutrr-4b-full.pt"}
SIZE = {"0.8b": "0.8b", "old": "4b", "new": "4b"}
# Dev: the 0.8B's existing V100-cluster candidates, from the first run folder that holds each (as r0_ledger.py reads them).
DEV_08 = {f: f"runs/v100/{'v4-dev-1' if f in FOLDERS[:5] else ('v6-dev-g1-1' if int(f[6:]) % 2 else 'v6-dev-g2-1')}"
             f"/out/dev/{f}/0.8b/outputs.json" for f in FOLDERS}
PURPOSE = "Plan Section 36 (F5, pre-registered) on the V100 cluster, CLUTRR"
SEEDS = {s: {f"out/adapters/clutrr-0.8b-s{s}.pt": f"runs/v100/s-seed{s}-1/out/clutrr-0.8b/adapter.pt",
             f"out/adapters/clutrr-4b-update-250-s{s}.pt": f"runs/v100/s-seed{s}-1/out/chosen/clutrr-4b.pt",
             f"out/adapters/clutrr-4b-full-s{s}.pt": f"runs/v100/l4-seed{s}-1/out/chosen/clutrr-4b.pt"} for s in (2, 3)}


def use_seed(seed):
    """Point INPUTS, ADAPTER and PURPOSE at another training seed's translators (Section 36.1)."""
    global INPUTS, PURPOSE
    INPUTS = SEEDS[seed]
    names = [k.rsplit("/", 1)[1] for k in INPUTS]
    ADAPTER.update({"0.8b": f"{{out}}/adapters/{names[0]}", "old": f"{{out}}/adapters/{names[1]}",
                    "new": f"{{out}}/adapters/{names[2]}"})
    PURPOSE = f"Plan Section 36.1 (F5, seed {seed}, pre-registered) on the V100 cluster, CLUTRR"


def generate(split, folder, who):
    cmd = ["python", "-m", "slm_decomposition.xtasks", "run", "--task", "clutrr", "--config", "configs/clutrr.yaml",
           "--model", SIZE[who], "--adapter", ADAPTER[who], "--inputs", f"data/clutrr/{split}.inputs.json.gz",
           "--output", f"{{out}}/{split}/{folder}/{SIZE[who]}"]
    return cmd + (["--sample", folder[len("sample"):]] if folder != "greedy" else [])


def write(spec):
    (HERE / f"{spec['run_id'][:-2]}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(spec["run_id"], len(spec["steps"]), "steps")


def gen_jobs(split, who, jobs, label, prefix="f5"):
    where = {}
    for j in range(jobs):
        run = f"{prefix}-{split}-{label}{j + 1}-1" if jobs > 1 else f"{prefix}-{split}-{label}-1"
        folders = FOLDERS[j::jobs]
        steps = [generate(split, f, who) for f in folders]
        for f in folders:
            where[f] = f"{{runs}}/{run}/out/{split}/{f}/{SIZE[who]}/outputs.json"
        name = ({"0.8b": "the X2-2 0.8B", "old": "the earlier 4B (X2-2, update 100)", "new": "the new 4B (Section 29, update 660)"}
                if prefix == "f5" else {"0.8b": "this seed's 0.8B", "old": "this seed's earlier 4B (update 250)",
                                        "new": "this seed's new 4B (Section 29)"})[who]
        write({"run_id": run, "stage": "F5", "image": "base", "expected_output_gb": 0.05,
               "purpose": f"{PURPOSE} {split}: generation, {name}, {', '.join(folders)} (T=0.7, top-p 0.95 for samples). "
                          f"No training.",
               "inputs": {k: v for k, v in INPUTS.items() if ADAPTER[who].endswith(Path(k).name)},
               "after": {str(i): [] for i in range(1, len(steps) + 1)}, "steps": steps})
    return where


def score_job(run, split, sources, four, shards, inputs, what):
    units = ["python", "-m", "slm_decomposition.verify", "units", "--task", "clutrr", "--split", split, "--cross"]
    for size in ("0.8b", "4b"):
        units += [x for f in FOLDERS for x in ("--source", f"{size}={sources[size][f]}")]
    units += ["--output", f"{{out}}/{split}/units"]
    limit = ["--limit-files", f"{{out}}/{split}/units/units-clutrr-{split}.json.gz"]
    steps = [units, ["python", "-m", "slm_decomposition.verify", "score-deberta", "--output", f"{{out}}/{split}/scores/v0"] + limit]
    for who, n in (("4b", shards["4b"]), ("0.8b", shards["0.8b"])):
        adapter = ADAPTER[four] if who == "4b" else ADAPTER["0.8b"]
        for i in range(1, n + 1):
            steps.append(["python", "-m", "slm_decomposition.verify", "score-logprob", "--size", who,
                          "--adapter-clutrr", adapter, "--adapter-medcalc", adapter,
                          "--output", f"{{out}}/{split}/scores/logprob"] + limit + ["--shard", f"{i}/{n}"])
    adapters = {k: v for k, v in INPUTS.items() if k.endswith((Path(ADAPTER["0.8b"]).name, Path(ADAPTER[four]).name))}
    write({"run_id": run, "stage": "F5", "image": "base", "expected_output_gb": 0.3,
           "purpose": f"{PURPOSE} {split}: scoring the pair 0.8B + {what}: units with cross-scoring, V0, and every "
                      f"candidate's log-probability under both translators (sharded). No training.",
           "inputs": dict(adapters, **inputs), "after": {"1": [], **{str(i): [1] for i in range(2, len(steps) + 1)}},
           "steps": steps})


def main():
    # dev: the new 4B only
    dev4 = gen_jobs("dev", "new", 2, "g")
    dev08 = {f: f"{{out}}/dev/{f}/0.8b/outputs.json" for f in FOLDERS}
    score_job("f5-dev-score-1", "dev", {"0.8b": dev08, "4b": dev4}, "new", {"4b": 3, "0.8b": 2},
              {f"out/dev/{f}/0.8b/outputs.json": p for f, p in DEV_08.items()}, "the new 4B")
    # test5: all three translators, then one scoring job per pair
    t08 = gen_jobs("test5", "0.8b", 1, "08")
    tnew = gen_jobs("test5", "new", 3, "new-g")
    told = gen_jobs("test5", "old", 3, "old-g")
    score_job("f5-test5-score-new-1", "test5", {"0.8b": t08, "4b": tnew}, "new", {"4b": 4, "0.8b": 2}, {}, "the new 4B")
    score_job("f5-test5-score-old-1", "test5", {"0.8b": t08, "4b": told}, "old", {"4b": 4, "0.8b": 2}, {}, "the earlier 4B")
    for seed in (2, 3):
        use_seed(seed)
        pre = f"f5-s{seed}"
        t08 = gen_jobs("test5", "0.8b", 1, "08", pre)
        tnew = gen_jobs("test5", "new", 3, "new-g", pre)
        told = gen_jobs("test5", "old", 3, "old-g", pre)
        score_job(f"{pre}-test5-score-new-1", "test5", {"0.8b": t08, "4b": tnew}, "new", {"4b": 4, "0.8b": 2}, {}, "this seed's new 4B")
        score_job(f"{pre}-test5-score-old-1", "test5", {"0.8b": t08, "4b": told}, "old", {"4b": 4, "0.8b": 2}, {}, "this seed's earlier 4B")


if __name__ == "__main__":
    main()
