"""Record E10's E7 addendum (amendment 4) in the freeze receipt, before any E7 held-out inference (user, December 8).

Adds a decisions entry, a hashed file group ("e7_addendum": panel, keys, adapters, training data, specs, code) and
an amendment-log entry. `e10_freeze.py --verify` then checks these files with the rest. Refuses to run twice.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_e7_addendum.py
"""
import datetime
import json
from pathlib import Path

from slm_decomposition.common import read_json, sha256, write_json

RECEIPT = Path("experiments/10-unified/e10/freeze.json")
ADAPTER = "runs/v100/e7-{role}-s{seed}-1/out/adapter/{name}"
FILES = {
    "panel_inputs": "data/e10/e7/inputs.json.gz",
    "panel_groups": "data/e10/e7/groups.json.gz",
    "panel_manifest": "data/e10/e7/manifest.json",
    "panel_references": "runs/local/e10-keys/e7/references.json.gz",
    "draft_primary": "runs/local/future-e7/heldout-draft/primary.json",
    "draft_manifest": "runs/local/future-e7/heldout-draft/manifest.json",
    **{f"{role}_s{seed}{suffix}": ADAPTER.format(role=role, seed=seed, name=name)
       for role in ("dec", "read") for seed in (17, 2)
       for suffix, name in (("", "adapter.pt"), ("_receipt", "adapter-receipt.json"))},
    "b3cot_train_data": "runs/local/future-e7/train-whole/cot.json.gz",
    "b3cot_train_config": "runs/local/future-e7/train-whole/cot.yaml",
    "b3cot_train_manifest": "runs/local/future-e7/train-whole/manifest.json",
    **{f"spec_{r}": f"experiments/10-unified/specs/{r}.json" for r in ("e10-e7-s17", "e10-e7-s2", "e10-e7-b3cot")},
    **{f"code_{n}": f"experiments/10-unified/analysis/{n}.py"
       for n in ("make_e10_e7", "make_e7", "make_e7_heldout", "make_e7_whole", "e10_e7_addendum")},
    "code_make_e10_e7_specs": "experiments/10-unified/specs/make_e10_e7_specs.py",
}
DECISION = {
    "panel": "1,000 held-out 2WikiMultiHopQA dev-split questions drawn December 4 from metadata only (make_e7_heldout.py, "
             "primary SHA-256 e6be1171...): 295 compositional, 295 inference, 294 comparison, 116 bridge-comparison; "
             "converted with make_e7's converter (make_e10_e7.py); 889 carry gold hops (111 oracle rejections stay in "
             "the panel, scored on their answer, not eligible for pointing); grouped bootstrap over the draft's 944 "
             "components of shared supporting articles",
    "systems": "the E7 pipeline (V100-trained decomposer and reader, rank 16, 1,000 updates each), seed 17 and seed 2 "
               "answering, each cross-scored by the other seed's adapters as on development data; greedy; "
               "--reject-caps as in every E10 run; primary statistic the two-seed mean of each per-seed statistic",
    "tests": "two, joining the Holm family of 20 already frozen: (E7-3) ranking: AURC of the final hop's own probability "
             "minus AURC of 8-sample self-consistency on the same answers, upper 95% bound below 0.02 (MuSiQue's "
             "margin); (E7-4) pointing: cross, weakest path element, any labelled element, minus chance; the lower "
             "95% bound above 0 (user, December 5)",
    "statistics": "as the frozen 'statistics' decision: group bootstrap, 2,000 resamples, clustered_interval seed 46 for "
                  "accuracy and pointing, paired AURC differences with default_rng(17); refusals ranked last; full "
                  "denominator",
    "descriptive": "accuracy by question type for both seeds; the matched whole-question 0.8B with gold hops written "
                   "first (E7-B3-CoT recipe, seed 17, 2,000 updates) trained on the V100 and scored on its whole output "
                   "(endpoint 3b rules), paired with the pipeline; no selective-risk test (no certified cutoff)",
    "blindness": "references only in runs/local/e10-keys/e7 (git-ignored, never uploaded); jobs receive inputs only",
}


def main():
    receipt = read_json(RECEIPT)
    if "e7_addendum" in receipt["files"]:
        raise SystemExit("the E7 addendum is already recorded")
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    receipt["decisions"]["e7_addendum"] = dict(DECISION, recorded_at=now)
    receipt["files"]["e7_addendum"] = {name: {"path": path, "sha256": sha256(Path(path))} for name, path in FILES.items()}
    receipt["amendment_log"].append({
        "at": now, "number": 4,
        "what": "E7 addendum (user, December 8, 6:47 pm): the held-out 2WikiMultiHopQA arm the frozen multiplicity "
                "already counts (two tests: ranking non-inferiority to self-consistency, pointing above chance). Panel, "
                "systems, tests, statistics and the descriptive V100 E7-B3-CoT recorded with hashes before any E7 "
                "held-out inference. No held-out outcome of any task has been read."})
    write_json(RECEIPT, receipt)
    print(f"recorded amendment 4 at {now}: {len(FILES)} files hashed")


if __name__ == "__main__":
    main()
