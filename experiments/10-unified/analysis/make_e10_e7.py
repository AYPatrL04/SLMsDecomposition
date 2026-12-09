"""E10's E7 addendum panel (2WikiMultiHopQA, held out; user, December 8, 2026, before any model reads it).

Converts the 1,000 primary questions drawn on December 4 from question metadata only (make_e7_heldout.py ->
runs/local/future-e7/heldout-draft/primary.json, SHA-256 e6be1171...) with make_e7's converter, exactly as the E7
development panel was built. The bootstrap groups are the draft's 944 components of shared supporting articles,
as E10_PREREGISTRATION.md states. A question whose gold comparison the converter cannot resolve stays in
the panel (scored on its answer) without gold hops (not eligible for pointing), recorded as oracle_unresolved. Inputs (no answers, hops, evidence or supporting facts) go to data/e10/e7/;
references go to the git-ignored runs/local/e10-keys/e7/ and are never uploaded.

    PYTHONPATH=src .venv/bin/python -I experiments/10-unified/analysis/make_e10_e7.py
"""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

from slm_decomposition.common import sha256, write_json
from slm_decomposition.panels import write_gz

HERE = Path(__file__).resolve().parent
DRAFT = Path("runs/local/future-e7/heldout-draft")
RAW = Path("runs/local/future-e7/raw/dev.parquet")
INPUTS, KEYS = Path("data/e10/e7"), Path("runs/local/e10-keys/e7")
PRIMARY_SHA = "e6be1171200d54a65b7bf426d33423c9e744617e5ae0b9e9530c3edb55b05f97"
RAW_SHA = "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"


def load_make_e7():
    spec = importlib.util.spec_from_file_location("make_e7", HERE / "make_e7.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assemble = module.assemble

    def guarded(row, context):  # a comparison the oracle cannot resolve returns None; record it as a rejection
        try:
            return assemble(row, context)
        except TypeError as exc:
            raise ValueError("oracle_unresolved") from exc

    module.assemble = guarded
    return module


def main():
    if sha256(DRAFT / "primary.json") != PRIMARY_SHA or sha256(RAW) != RAW_SHA:
        sys.exit("draft panel or raw file differs from the recorded hashes")
    primary = json.loads((DRAFT / "primary.json").read_text())
    groups = {"2wiki/" + row["id"]: row["group"] for row in primary}
    records, _, audit, bad = load_make_e7().convert(RAW, {row["id"] for row in primary}, True)
    if len(records) != len(primary):
        sys.exit(f"converted {len(records)} of {len(primary)} questions")
    order = {"2wiki/" + row["id"]: i for i, row in enumerate(primary)}
    records.sort(key=lambda r: order[r[0]["id"]])
    references = {}
    for case, reference in records:
        reference["evidence_group"] = reference["group"]
        reference["group"] = groups[case["id"]]
        references[case["id"]] = reference
    INPUTS.mkdir(parents=True, exist_ok=True)
    KEYS.mkdir(parents=True, exist_ok=True)
    write_gz(INPUTS / "inputs.json.gz", [case for case, _ in records])
    write_gz(INPUTS / "groups.json.gz", groups)
    write_gz(KEYS / "references.json.gz", references)
    labelled = sum(bool(r.get("gold_hops")) for r in references.values())
    manifest = {
        "purpose": "E10 E7 addendum: held-out 2WikiMultiHopQA panel; built before any model read it",
        "generator": "experiments/10-unified/analysis/make_e10_e7.py", "generator_sha256": sha256(Path(__file__)),
        "converter_sha256": sha256(HERE / "make_e7.py"), "draft_primary_sha256": PRIMARY_SHA, "raw_dev_sha256": RAW_SHA,
        "questions": len(records), "by_kind": Counter(r["kind"] for r in references.values()),
        "groups": len(set(groups.values())), "gold_hops_labelled": labelled,
        "oracle_rejections": Counter(b["reason"] for b in bad), "audit": audit,
        "files": {"inputs": sha256(INPUTS / "inputs.json.gz"), "groups": sha256(INPUTS / "groups.json.gz"),
                  "references": sha256(KEYS / "references.json.gz")},
        "blindness": "references only in runs/local/e10-keys/e7 (git-ignored, never uploaded)"}
    write_json(INPUTS / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("questions", "by_kind", "groups", "gold_hops_labelled",
                                               "oracle_rejections")}, indent=1))


if __name__ == "__main__":
    main()
