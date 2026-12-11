"""Descriptive held-out (E10) runs added December 9 on the V100 (user, December 9, 4:30 pm), specified after the
primary E10 scoring and recorded here, with hashes, before any of their outputs exists. Not among the 20 registered
tests.

1. B3-CoT seed 2 on the E10 formal panels: the seed-2 B3-CoT adapters (make_b3cot_s2_specs.py, development readout
   REPORT 11.58) run with exactly the commands, output caps, shards and job layout of seed 17's held-out B3-CoT jobs
   (make_e10_specs.py --one-gpu, amendment 2). Scored on the Mac like seed 17, giving a two-seed held-out
   reasoning-trained baseline.
2. 2a seed 17 on the E10 MathGAP and CLUTRR panels: the whole-passage translator checkpoint chosen by the recorded
   rule on development data (e2a-whole-s17-a6000-1, selected ck1000, adapter sha256 recorded below), run through
   the frozen pipeline with the final version's step solver, the recorded output cap and --reject-caps, as in
   amendment 7(a)'s development runs. Compared on the Mac with the final version's held-out outputs (V100, same
   panel). Seed 2 follows once its development selection is done. One job per task.

Time limits: measured V100 runtimes of seed 17's held-out B3-CoT jobs plus about 20%; for 2a, the A6000 development
per-task time (MathGAP 44 min / 960, CLUTRR 17 min / 900) scaled to the E10 panel, x1.6 for the V100, plus about 25%.

    python3 experiments/10-unified/specs/make_e10_descriptive_specs.py
    python3 experiments/10-unified/specs/make_e10_descriptive_specs.py --e2a-seed2
    python3 experiments/10-unified/specs/make_e10_descriptive_specs.py --seed3

--e2a-seed2 (December 10) writes only seed 2's two 2a jobs, from e2a-whole-s2-a6000-1 (selected by the same rule),
and its own record e10-descriptive-e2a-s2-2026-12-10.json; the December 9 record is left as it is. Time limits: seed
17's measured V100 wall times (MathGAP 46 min, CLUTRR 34 min) plus about 20% and start-up.

--seed3 (December 10, user: "schedule more runs" from FUTURE_EXPERIMENTS 2d) writes the final version's third training
seed (e2-polarity-s3-1, selected final weights, sha256 recorded; development solver: the u1 solver, as in its
development scoring) on the E10 panel with exactly the commands and one-GPU layout of seeds 17 and 2
(make_e10_specs.py one_gpu: rules / quantity+hops / kinship+calculator), cross-scored by seed 2 (translator and
solver), the peer seed 17 also used. Descriptive, outside the Holm family. Record: e10-descriptive-s3-2026-12-10.json.
Time limits: seed 17's measured job times (23, 79 and 102 minutes) plus about 20% and start-up.
"""
import sys
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PANEL = {"out/panels/inputs.json.gz": "data/e10/panel/inputs.json.gz"}
CODE = {f"code/experiments/10-unified/analysis/{n}.py": f"experiments/10-unified/analysis/{n}.py"
        for n in ("e3_uncertainty_pilot", "e4_whole_sft", "e4_frozen_dev", "e4_formal", "make_u1")}
PURPOSE = ("E10 descriptive held-out run (specified December 9 after the primary scoring; "
           "experiments/10-unified/specs/e10-descriptive-2026-12-09.json). ")
COT = {"quantity": ("runs/v100/e4-b3cot-quantity-s2-seg2/out", 4096, 3),
       "kinship": ("runs/v100/e4-b3cot-kinship-s2-1/out", 2048, 1),
       "rules": ("runs/v100/e4-b3cot-rules-s2-1/out", 2048, 1),
       "calculator": ("runs/v100/e4-b3cot-calculator-s2-1/out", 3645, 3)}
COT_JOBS = (("q0", [("quantity", 0)], "03:20:00"), ("q1", [("quantity", 1)], "03:20:00"),
            ("q2", [("quantity", 2)], "03:10:00"), ("kr", [("kinship", 0), ("rules", 0)], "03:00:00"),
            ("c01", [("calculator", 0), ("calculator", 1)], "03:45:00"), ("c2", [("calculator", 2)], "01:55:00"))
E2A = "runs/a6000/e2a-whole-s17-a6000-1/out"
E2A_JOBS = (("quantity", "02:15:00"), ("kinship", "01:20:00"))
E2A_S2 = "runs/a6000/e2a-whole-s2-a6000-1/out"
E2A_S2_JOBS = (("quantity", "01:15:00"), ("kinship", "01:00:00"))


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def write(spec):
    (HERE / f"{spec['run_id']}.json").write_text(json.dumps(spec, indent=1) + "\n")
    return spec["run_id"]


def b3cot():
    inputs = {**PANEL, **CODE}
    for t, (src, _, _) in COT.items():
        inputs[f"out/b3cot/{t}.pt"] = f"{src}/adapter/adapter.pt"
        inputs[f"out/b3cot/{t}.yaml"] = f"{src}/train/{t}.yaml"

    def step(t, k):
        _, cap, n = COT[t]
        return ["python", "experiments/10-unified/analysis/e4_whole_sft.py", "eval", "--task", t, "--panels",
                "{out}/panels", "--config", f"{{out}}/b3cot/{t}.yaml", "--adapter", f"{{out}}/b3cot/{t}.pt",
                "--arm", "cot", "--max-tokens", str(cap), "--shard", str(k), "--shards", str(n),
                "--output", f"{{out}}/b3cot/{t}/part-{k}"]
    plan = []
    for name, steps, limit in COT_JOBS:
        rid = write({"run_id": f"e10-1g-b3cot-s2-{name}", "stage": "E10", "image": "kernels",
                     "expected_output_gb": 2.0, "purpose": PURPOSE + "B3-CoT, seed 2, development output caps, "
                     "the same commands and job layout as seed 17's e10-1g-b3cot jobs.",
                     "inputs": inputs, "steps": [step(*x) for x in steps]})
        plan.append((rid, limit))
    return plan, {k: sha(v) for k, v in inputs.items() if k.startswith("out/b3cot/")}


def e2a(src=E2A, seed=17, jobs=E2A_JOBS):
    cap = str(json.loads((ROOT / "runs/local/future-e2a/manifest.json").read_text())["cap"])
    selected = json.loads((ROOT / src / "selected.json").read_text())
    inputs = {**PANEL, "out/weights/whole.pt": f"{src}/selected.pt",
              "out/weights/u1-solver.pt": f"{src}/weights/u1-solver.pt",
              "code/experiments/10-unified/e2a/whole_passage.py": "experiments/10-unified/e2a/whole_passage.py"}
    plan = []
    for task, limit in jobs:
        rid = write({"run_id": f"e10-e2a-s{seed}-{task}", "stage": "E10", "image": "kernels", "expected_output_gb": 1.0,
                     "purpose": PURPOSE + f"2a, the whole-passage translator, seed {seed} (selected "
                     f"{selected['selected']}), {task}, "
                     f"through the frozen pipeline with the final version's step solver; output cap {cap}.",
                     "inputs": inputs,
                     "steps": [["python", "experiments/10-unified/e2a/whole_passage.py", "eval", "--inputs",
                                "{out}/panels/inputs.json.gz", "--output", f"{{out}}/e2a/{task}", "--whole",
                                "{out}/weights/whole.pt", "--solver", "{out}/weights/u1-solver.pt", "--cap", cap,
                                "--reject-caps", "--tasks", task]]})
        plan.append((rid, limit))
    if selected["candidates"][selected["selected"]]["adapter_sha256"] != sha(f"{src}/selected.pt"):
        raise SystemExit("selected.pt does not match the selected checkpoint")
    return plan, {"selected": selected["selected"], "whole.pt": sha(f"{src}/selected.pt"),
                  "u1-solver.pt": sha(f"{src}/weights/u1-solver.pt"), "cap": int(cap),
                  "whole_passage.py": sha("experiments/10-unified/e2a/whole_passage.py")}


def main_e2a_seed2():
    plan, hashes = e2a(E2A_S2, 2, E2A_S2_JOBS)
    record = {
        "date": "2026-12-10", "decided_by": "user (December 9, about 4:30 pm: 2a seed 2 follows seed 17 once selected)",
        "status": "descriptive; specified after the primary E10 scoring; recorded before any of these runs' outputs "
                  "exists. Seed 17's held-out outputs were fetched (December 9, 8:28 pm) but not scored when this was "
                  "written",
        "gpu": "V100 (Expanse), the GPU type of every E10 held-out run",
        "runs": {"e2a_seed2": {"jobs": [r for r, _ in plan], **hashes,
                               "analysis": "as e2a_seed17 in e10-descriptive-2026-12-09.json, with seed 2 paired "
                                           "against the final version's held-out seed-2 outputs; two-seed means"}},
        "spec_sha256": {r: sha(f"experiments/10-unified/specs/{r}.json") for r, _ in plan},
        "time_limits": dict(plan)}
    (HERE / "e10-descriptive-e2a-s2-2026-12-10.json").write_text(json.dumps(record, indent=1) + "\n")
    for rid, limit in plan:
        print(rid, limit)


S3 = {"translator": "runs/a6000/e2-polarity-s3-1/out/selected.pt",
      "solver": "runs/a6000/e2-capacity-eval-1/out/weights/u1-solver.pt",
      "peer-translator": "runs/a6000/e2-polarity-s2-1/out/selected.pt",
      "peer-solver": "runs/v100/u2-v100-eval-1/out/weights/seed2-solver.pt"}
S3_JOBS = (("rules", ["rules"], "00:40:00"), ("qh", ["quantity", "hops"], "01:40:00"),
           ("kc", ["kinship", "calculator"], "02:05:00"))
EVAL = ["python", "-m", "slm_decomposition.unified_eval", "--reject-caps", "--mixed-adapter-layouts",
        "--inputs", "{out}/panels/inputs.json.gz"]


def main_seed3():
    selected = json.loads((ROOT / "runs/a6000/e2-polarity-s3-1/out/selected.json").read_text())
    if selected["candidates"][selected["selected"]]["adapter_sha256"] != sha(S3["translator"]):
        raise SystemExit("seed 3's selected.pt does not match its selected checkpoint")
    weights = {f"out/weights/{k}.pt": v for k, v in S3.items()}
    plan = []
    for name, tasks, limit in S3_JOBS:
        rid = write({"run_id": f"e10-1g-hybrid-s3-{name}", "stage": "E10", "image": "kernels", "expected_output_gb": 2.0,
                     "purpose": PURPOSE + f"the final version, seed 3 (selected {selected['selected']}), cross-scored by "
                     f"seed 2: {', '.join(tasks)}; the commands and layout of seeds 17 and 2 (amendment 2).",
                     "inputs": {**PANEL, **CODE, **weights},
                     "steps": [[*EVAL, "--arm", "hybrid", "--tasks", t, "--output", f"{{out}}/hybrid/{t}",
                                "--translator", "{out}/weights/translator.pt", "--solver", "{out}/weights/solver.pt",
                                "--peer-translator", "{out}/weights/peer-translator.pt",
                                "--peer-solver", "{out}/weights/peer-solver.pt"] for t in tasks]})
        plan.append((rid, limit))
    record = {
        "date": "2026-12-10", "decided_by": "user (December 10: schedule the FUTURE_EXPERIMENTS runs; item 2d)",
        "status": "descriptive, outside the 20-test Holm family; specified after the primary E10 scoring and after seed 3's "
                  "development result (unseen frames 74.9-95.8%); recorded before any of these runs' outputs exists",
        "gpu": "V100 (Expanse), the GPU type of every E10 held-out run",
        "runs": {"final_seed3": {"jobs": [r for r, _ in plan], "selected": selected["selected"],
                                 "weights_sha256": {k: sha(v) for k, v in weights.items()},
                                 "analysis": "per task: accuracy with group-bootstrap intervals; MathGAP by depth, wording "
                                             "and base against held-out-frame passages (data/e10/mathgap-frames); "
                                             "paired against seeds 17 and 2 and their mean; own-score AURC; pointing "
                                             "(own, and cross with the seed-2 peer) against the all-labelled-element "
                                             "chance comparator; structural refusal's coverage and risk. No certified "
                                             "cutoff exists for seed 3 (no V100 development scoring), so no endpoint-5 "
                                             "analogue"}},
        "spec_sha256": {r: sha(f"experiments/10-unified/specs/{r}.json") for r, _ in plan},
        "time_limits": dict(plan)}
    (HERE / "e10-descriptive-s3-2026-12-10.json").write_text(json.dumps(record, indent=1) + "\n")
    for rid, limit in plan:
        print(rid, limit)


def main():
    if "--seed3" in sys.argv[1:]:
        return main_seed3()
    if "--e2a-seed2" in sys.argv[1:]:
        return main_e2a_seed2()
    cot_plan, cot_hashes = b3cot()
    e2a_plan, e2a_hashes = e2a()
    record = {
        "date": "2026-12-09", "decided_by": "user (December 9, about 4:30 pm)",
        "status": "descriptive; specified after the primary E10 scoring (December 8, 9:26 pm); recorded before any of "
                  "these runs' outputs exists",
        "gpu": "V100 (Expanse), the GPU type of every E10 held-out run",
        "runs": {
            "b3cot_seed2": {"jobs": [r for r, _ in cot_plan], "adapters_sha256": cot_hashes,
                            "analysis": "accuracy per formal task with group-bootstrap intervals; final version minus "
                                        "B3-CoT (two-seed means of each) as for seed 17; whole-output answer score "
                                        "AURC as REPORT 11.37"},
            "e2a_seed17": {"jobs": [r for r, _ in e2a_plan], **e2a_hashes,
                           "analysis": "amendment 7(a)'s descriptive comparison: paired accuracy against the final "
                                       "version's held-out seed-17 outputs by task, MathGAP depth and wording, "
                                       "truncated and malformed outputs by depth and target length, AURC of each "
                                       "system's own score, correct pointers per total failure, time per question"}},
        "spec_sha256": {r: sha(f"experiments/10-unified/specs/{r}.json") for r, _ in cot_plan + e2a_plan},
        "time_limits": dict(cot_plan + e2a_plan)}
    (HERE / "e10-descriptive-2026-12-09.json").write_text(json.dumps(record, indent=1) + "\n")
    for rid, limit in cot_plan + e2a_plan:
        print(rid, limit)


if __name__ == "__main__":
    main()
