"""E10 evaluation panel for the unified pipeline: inputs (sent to the GPU) and references (kept local until scoring).

Builds `make_u_eval.py`'s format from the held-out sources, then sets each item's reporting group as the
pre-registration fixes it: MathGAP by canonical case (all four renderings), CLUTRR by story, ProofWriter by theory,
MedCalc by source note (questions sharing a note share a group), MuSiQue by the connected group of
`make_e10_musique.py`.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/make_e10_eval.py --output data/e10/panel
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from make_u_eval import prepare  # noqa: E402
from slm_decomposition.common import read_json, write_json  # noqa: E402
from slm_decomposition.panels import write_gz  # noqa: E402

E10 = Path("data/e10")
PANELS = ([("quantity", E10 / "mathgap", f"D{d}-{t}-e10") for d in (8, 16, 32) for t in ("F1", "F2")]
          + [("quantity", E10 / "mathgap-frames", f"D{d}-{t}P-e10") for d in (8, 16, 32) for t in ("F1", "F2")]
          + [("kinship", E10 / "clutrr", "e10"), ("rules", Path("data/proofwriter"), "test"),
             ("calculator", Path("data/medcalc"), "test"), ("hops", E10 / "musique", "primary")])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hop_groups = read_json(E10 / "musique" / "groups.json.gz")
    notes = {r["id"]: r["note"] for r in read_json(Path("data/medcalc/test.inputs.json.gz"))}
    cases, refs, counts = [], {}, Counter()
    for task, folder, stem in PANELS:
        for case, ref in prepare(task, folder, [stem]):
            raw = case["id"].split("/")[2]
            if task == "calculator":
                ref["group"] = "calculator/note-" + hashlib.sha256(notes[raw].encode()).hexdigest()[:16]
            elif task == "hops":
                ref["group"] = hop_groups[raw]
            if case["id"] in refs or len(case["units"]) != len(ref["units"]):
                raise ValueError(f"Duplicate or misaligned item: {case['id']}")
            cases.append(case)
            refs[case["id"]] = ref
            counts[task] += 1
    digests = {name: write_gz(args.output / f"{name}.json.gz", rows) for name, rows in (("inputs", cases), ("references", refs))}
    groups = {t: len({r["group"] for i, r in refs.items() if i.startswith(t + "/")}) for t in counts}
    write_json(args.output / "manifest.json", {"items": dict(counts), "groups": groups, "sha256": digests,
                                               "sources": [[t, str(f), s] for t, f, s in PANELS]})
    print(dict(counts), groups, digests)


if __name__ == "__main__":
    main()
