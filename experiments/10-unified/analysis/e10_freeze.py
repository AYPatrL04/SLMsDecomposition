"""E10 freeze receipt: decisions, thresholds and SHA-256 of every panel, adapter, config and script (December 7).

Writes experiments/10-unified/e10/freeze.json. Run before any held-out inference; `--verify` re-hashes every
recorded file and fails on any difference (run at staging and again before scoring).

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_freeze.py
    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_freeze.py --verify
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

from slm_decomposition.common import read_json, sha256, write_json

OUT = Path("experiments/10-unified/e10/freeze.json")
TASKS = ("quantity", "kinship", "rules", "calculator")
B3COT = {t: f"runs/v100/e4-b3cot-{t}-s17-1/out/adapter/adapter.pt" for t in ("kinship", "rules", "calculator")}
B3COT["quantity"] = "runs/v100/e4-b3cot-quantity-s17-seg2/out/adapter/adapter.pt"

FILES = {
    "panel": ["data/e10/panel/inputs.json.gz", "runs/local/e10-keys/panel/references.json.gz", "data/e10/panel/manifest.json",
              "data/e10/manifest.json", "data/e10/musique/manifest.json", "data/e10/musique/groups.json.gz"],
    "adapters": {
        "final_s17_translator": "runs/a6000/e2-polarity-s17-1/out/selected.pt",
        "final_s2_translator": "runs/a6000/e2-polarity-s2-1/out/selected.pt",
        "solver_s17": "runs/a6000/e2-capacity-eval-1/out/weights/u1-solver.pt",
        "solver_s2": "runs/v100/u2-v100-eval-1/out/weights/seed2-solver.pt",
        **{f"task_specific_{t}": f"runs/a6000/e2-capacity-eval-1/out/weights/{t}.pt" for t in TASKS},
        **{f"b3_s17_{t}": f"runs/v100/e4-b3-{t}-s17-1/out/adapter/adapter.pt" for t in TASKS},
        **{f"b3_s2_{t}": f"runs/a6000/e4-b5-e2d-b3s2-a6000-1/out/b3-s2/{t}/adapter.pt" for t in TASKS},
        **{f"b3_config_{t}": f"runs/v100/e4-b3-{t}-s17-1/out/train/{t}.yaml" for t in TASKS},
        **{f"b3cot_{t}": p for t, p in B3COT.items()},
        "musique_e1_decomposer": "runs/v100/u1-sweep-tr-b-1/out/weights/translator/adapter.pt",
        "musique_e1_reader_s17": "runs/v100/e1-reader-s17-selection/out/evaluation/selected.pt",
        "musique_e1_peer_decomposer": "runs/v100/e1-decomposer-s2-selection/out/evaluation/selected.pt",
        "musique_e1_peer_reader_s2": "runs/v100/e1-reader-s2-selection/out/evaluation/selected.pt",
        "musique_e1d_cot": "runs/v100/e1-cot-selection-1/out/evaluation/selected.pt",
    },
    "configs": ["configs/unified-translator.yaml"],
    "code": sorted(str(p) for p in Path("src/slm_decomposition").glob("[!.]*.py")) + [
        f"experiments/10-unified/analysis/{n}.py" for n in (
            "make_e10_panels", "make_e10_musique", "make_e10_eval", "e10_code_only_control", "e10_freeze",
            "e3_uncertainty_pilot", "e4_whole_sft", "e4_frozen_dev", "e4_formal", "make_u_eval", "make_u1",
            "e5_group_calibration", "e3_final_version")] + ["experiments/10-unified/specs/make_e10_specs.py"] + sorted(
        str(p) for p in Path("experiments/10-unified/specs").glob("e10-*.json")),
    "development_evidence": [
        "experiments/10-unified/results/e5_final_version_v100_full_own.json",
        "experiments/10-unified/results/e5_final_version_v100_full-s2_own.json",
        "experiments/10-unified/results/e3_final_version.json",
        "experiments/10-unified/results/e2d_v100_readout.json",
        "experiments/10-unified/results/e10_code_only_control.json"],
}

TARGET = {"quantity": "0.2", "kinship": "0.1", "rules": "0.2", "calculator": "0.2"}


def thresholds():
    out = {}
    for seed, run in (("seed17", "full"), ("seed2", "full-s2")):
        e5 = read_json(Path(f"experiments/10-unified/results/e5_final_version_v100_{run}_own.json"))
        out[seed] = {t: {"risk_target": TARGET[t], "cutoff": e5["tasks"][t]["operating_points"][TARGET[t]]["ltt"]["cutoff"],
                         "development_coverage": e5["tasks"][t]["operating_points"][TARGET[t]]["ltt"]["item_weighted"]["coverage"]}
                     for t in TASKS}
    return out


DECISIONS = {
    "systems": {
        "pipeline": "final version, seeds 17 and 2 (rank-32 translator with 400 reworded MathGAP sentences); each seed "
                    "answers with its own solver and is cross-scored by the other seed (hybrid arm, --reject-caps "
                    "--mixed-adapter-layouts), V100, exactly as e2d-v100-eval-1",
        "primary_statistic": "every endpoint is computed per seed; the primary statistic is the two-seed mean of the "
                             "per-seed statistic (accuracy, AURC difference, pointing), with one shared group resample "
                             "for both seeds",
        "musique_pipeline": "E1's chosen pipeline (first version decomposer, seed-17 E1 reader, greedy; peers: E1-b "
                            "seed-2 decomposer and seed-2 reader), as e1-cross-dev-2 `arms` greedy; the final version's "
                            "own MuSiQue answers are reported beside it",
    },
    "scores": {
        "formal_ranking_and_gate": "own: the answering seed's own weakest-element probability on the scored path "
                                   "(user decision, December 7, after E3 and E5 on both seeds); cross (the other seed's) "
                                   "is secondary, two-sided, no directional claim",
        "multi_hop_ranking_and_gate": "the final hop's own probability (draft, December 5)",
        "pointing": "cross, weakest path element, any labelled element (draft; on development data cross points better "
                    "than own on every task)",
        "proofwriter": "all-theory rule for code-produced Unknown answers",
        "refusals": "ranked last as abstentions; tied scores share their average error (unified_metrics.aurc)",
    },
    "endpoints": {
        "1": "MuSiQue: E1 pipeline minus frozen 4B reasoning first (8,192 tokens), paired exact-match difference with "
             "group CI; secondary, not in the Holm family",
        "2": "formal noninferiority, per task: final version (two-seed mean) minus the task-specific translator with the "
             "same code; holds if the lower 95% group-bootstrap bound exceeds -2.0 points (4 tests)",
        "3": "ranking the same answers, per task: AURC(primary score) minus AURC(8-sample self-consistency), two-seed "
             "mean; noninferior if the upper 95% bound is below delta = 0.01 on the formal tasks and 0.02 on MuSiQue "
             "(AURCs there are 10-40 times larger) (5 tests). Secondary, two-sided: cross minus own, P(True); last-line "
             "probability is a labelled reference only on the formal tasks",
        "3b": "system comparisons, descriptive (paired CIs, no tests): B3 direct (seeds 17 and 2), B3-CoT (seed 17, "
              "whole-output score), archived B5 (whole-translation rejection), the path-matched code-only control "
              "(rule in E10_PREREGISTRATION 3b, computed from the pipeline's outputs), on MuSiQue E1-d-CoT and E1-d "
              "(its checkpoint chosen by e1-whole-s17-selection's fit-half rule, fixed before its outputs exist); AUROC "
              "two ways, risk at coverage 20/50/80%, full-coverage accuracy, per-item time",
        "4": "pointing, per task: hit rate of the weakest cross-scored path element minus the case-specific chance "
             "comparator, two-seed mean; formal: lower 95% bound above +25 points (4 tests); MuSiQue: above 0 (1 test)",
        "5": "selective risk at the declared threshold, formal tasks: the own score's Learn-then-Test cutoff certified "
             "on V100 development data for that seed (targets: MathGAP 20%, CLUTRR 10%, ProofWriter 20%, MedCalc 20%); "
             "holds if the upper 95% group-bootstrap bound of risk among accepted answers is at or below the target, "
             "for both seeds (4 tests). MuSiQue: descriptive (no certified cutoff on development data)",
        "6": "early stop: not run (E6 did not support the comparison)",
    },
    "multiplicity": "Holm at family-wise alpha 0.05 over the 18 tests of endpoints 2-5 listed above, plus the two E7 "
                    "tests (ranking noninferiority, pointing above chance) added in the E7 addendum before E7 inference",
    "statistics": "group bootstrap, 2,000 resamples, unified_metrics.clustered_interval (seed 46) for accuracy and "
                  "pointing; paired AURC differences with numpy default_rng(17) as e3_final_version.py; groups: MathGAP "
                  "canonical case, CLUTRR story, ProofWriter theory, MedCalc source note, MuSiQue connected component",
    "self_consistency": "8 samples, temperature 0.7, top-p 0.95, e3_uncertainty_pilot.py on the fixed answers; P(True) "
                        "from the same script",
    "blindness": "held-out references stay on the Mac: every E10 reference file was moved from data/e10 to "
                 "runs/local/e10-keys (git-ignored, never uploaded; the launcher copies data/ into every run). GPU jobs "
                 "receive inputs only and write outputs (blind modes in e3_uncertainty_pilot, e4_whole_sft, "
                 "e4_frozen_dev); scoring happens after the outputs are fetched, against this receipt. ProofWriter's and "
                 "MedCalc's public test references sit in data/ as before; no E10 job reads them",
    "amendments": "any change before references are read is recorded here with a timestamp; none after",
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.count("\n")
    return {"head": head, "uncommitted_paths": dirty, "note": "file hashes below are authoritative"}


def hashes():
    out = {}
    for group, files in FILES.items():
        items = files.items() if isinstance(files, dict) else ((p, p) for p in files)
        out[group] = {name: {"path": path, "sha256": sha256(Path(path))} for name, path in items}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        receipt = read_json(OUT)
        # macOS AppleDouble sidecars ('._*') were globbed into the code list at the freeze; they hold Finder
        # metadata, not code, and can change on their own, so they are reported but never fail verification.
        sidecar = lambda f: Path(f["path"]).name.startswith("._")
        changed = [(g, n, sidecar(f)) for g, files in receipt["files"].items() for n, f in files.items()
                   if not Path(f["path"]).exists() or sha256(Path(f["path"])) != f["sha256"]]
        bad = [(g, n) for g, n, s in changed if not s]
        side = [(g, n) for g, n, s in changed if s]
        print("all files match" if not bad else f"MISMATCH: {bad}")
        if side:
            print(f"metadata sidecars changed or missing (not code; ignored): {len(side)}")
        raise SystemExit(1 if bad else 0)
    receipt = {"frozen_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "base_model": "Qwen3.5-0.8B at the revision pinned in configs/unified-translator.yaml; frozen 4B at its "
                             "pinned revision", "runtime": "V100 cluster, project image (kernels), float32, batch 8",
               "git": git_state(), "decisions": DECISIONS, "thresholds": thresholds(), "files": hashes()}
    write_json(OUT, receipt)
    print(json.dumps({k: receipt[k] for k in ("frozen_at", "thresholds")}, indent=1))


if __name__ == "__main__":
    main()
