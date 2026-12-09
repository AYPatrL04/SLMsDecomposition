"""E10 held-out panels for MathGAP and CLUTRR (December 7, 2026; built before any model reads them).

MathGAP (E10_PREREGISTRATION.md, "Reserved panels"): fresh canonical cases nobody has seen, drawn like the phase-2
dev panels (D8 and D16: 128 cases each, D32: 64) and rendered in F1 and F2 with the original held-out wordings
(including "to match"), plus copies of both tiers with every "to match" clause reworded into the E2-d held-out
frames (`polarity.panels`, frames chosen by hash, never trained). Every case already used anywhere is excluded:
training data, ladder panels, phase-2 dev panels and training passages, and the B1 fresh panels. Reporting unit:
the canonical case (all renderings of a case share one group).

CLUTRR: 200 fresh stories per chain length k = 2, 3, 4, 6, 8, 10, 12, 16, 20 from CLUTRR's test templates, built
like the earlier fresh sets with the split name "e10" in the seed; any story used anywhere (train, dev, test,
test2-test6, mined) is dropped. Reporting unit: the story.

ProofWriter (data/proofwriter/test, 482 theories) and MedCalc (data/medcalc/test, the official 1,100 items) are
existing files the unified pipeline never read; MuSiQue's 641-question split is made by `make_e10_musique.py`.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/make_e10_panels.py --output data/e10
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from slm_decomposition import clutrr, fuzzy, polarity
from slm_decomposition.common import read_json, sha256, write_json
from slm_decomposition.panels import existing_signatures, signatures, write_gz

MATHGAP = {"D8": ((8, 8), 128), "D16": ((16, 16), 128), "D32": ((32, 32), 64)}
TIERS = ("F1", "F2")
PREFIX = "e10|{panel}|heldout1"
CLUTRR_SPLIT = "e10"
CLUTRR_USED = ("dev", "test", "test2", "test3", "test4", "test5", "test6")


def mathgap(output):
    exclude = [Path("data/train.json.gz"), Path("data/inputs.json.gz"),
               *sorted(Path("data/ladder").glob("[!.]*.inputs.json.gz"))]
    taken = existing_signatures(exclude)
    rendered_refs = [*sorted(Path("data/phase2").glob("[!.]*-dev.references.json.gz")),
                     *sorted(Path("data/b1-fresh").glob("[!.]*.references.json.gz"))]
    for path in rendered_refs:
        for reference in read_json(path).values():
            taken.update(k for k in signatures(reference["canonical"]) if k is not None)
    for row in read_json(Path("data/phase2/train.json.gz")):
        taken.update(k for k in signatures(row["reference"]["canonical"]) if k is not None)
    before = len(taken)
    files, stems = {}, []
    for panel, (depths, n) in MATHGAP.items():
        cases = fuzzy.draw_cases(PREFIX.format(panel=panel), n, depths, taken)
        for tier in TIERS:
            rendered = [fuzzy.render(case, reference, tier) for case, reference in cases]
            for public, reference in rendered:
                fuzzy.validate(public, reference)
            stem = f"{panel}-{tier}-e10"
            stems.append(stem)
            for kind, data in (("inputs", [p for p, _ in rendered]), ("references", {p["id"]: r for p, r in rendered})):
                files[f"{stem}.{kind}.json.gz"] = write_gz(output / "mathgap" / f"{stem}.{kind}.json.gz", data)
            print(stem, n, flush=True)
    # Reworded copies: polarity.panels reads PANEL_STEMS from a phase-2 style folder.
    polarity.PANEL_STEMS = stems
    polarity.panels(output / "mathgap", output / "mathgap-frames")
    frames = read_json(output / "mathgap-frames" / "manifest.json")
    return {"prefix": PREFIX, "panels": {k: list(v) for k, v in MATHGAP.items()}, "tiers": list(TIERS),
            "exclude": [str(p) for p in exclude + rendered_refs] + ["data/phase2/train.json.gz"],
            "signatures_excluded": before, "files": files, "held_out_frames": frames}


def clutrr_panel(output):
    rules, names, pools, _ = clutrr.load_source()
    rows = clutrr.build(CLUTRR_SPLIT, 0, rules, names, pools, spec=clutrr.SPLITS["test"])
    seen = {r["document"] for split in CLUTRR_USED for r in read_json(Path(f"data/clutrr/{split}.inputs.json.gz"))}
    seen |= {r["document"] for r in read_json(Path("data/clutrr/train.json.gz"))}
    seen |= {r["document"] for r in read_json(Path("data/verify/clutrr-mine.inputs.json.gz"))}
    used_ids = {r["id"] for split in CLUTRR_USED for r in read_json(Path(f"data/clutrr/{split}.inputs.json.gz"))}
    kept = [r for r in rows if r["document"] not in seen]
    if used_ids & {r["id"] for r in kept}:
        raise AssertionError("an E10 story shares an id with an earlier split")
    inputs = [{"id": r["id"], "k": r["k"], "document": r["document"], "question": r["question"]} for r in kept]
    references = {r["id"]: dict(r["reference"], k=r["k"]) for r in kept}
    files = {"clutrr/e10.inputs.json.gz": write_gz(output / "clutrr" / "e10.inputs.json.gz", inputs),
             "clutrr/e10.references.json.gz": write_gz(output / "clutrr" / "e10.references.json.gz", references)}
    print(f"CLUTRR e10: {len(kept)} stories ({len(rows) - len(kept)} dropped as seen)", flush=True)
    return {"spec": {"pool": "test", "lengths": list(clutrr.SPLITS["test"][1]), "per_length": clutrr.SPLITS["test"][2],
                     "seed": f"clutrr|{CLUTRR_SPLIT}|0|k|i"},
            "excluded_splits": [*CLUTRR_USED, "train", "verify/clutrr-mine"], "stories": len(kept),
            "dropped_as_seen": len(rows) - len(kept), "per_length": dict(Counter(str(r["k"]) for r in kept)),
            "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = {"purpose": "E10 held-out panels (docs/E10_PREREGISTRATION.md); built December 7, 2026, before any "
                           "model read them",
                "generator": "experiments/10-unified/analysis/make_e10_panels.py",
                "generator_sha256": sha256(Path(__file__)),
                "mathgap": mathgap(args.output), "clutrr": clutrr_panel(args.output),
                "existing": {p: sha256(Path(p)) for p in (
                    "data/proofwriter/test.inputs.json.gz", "data/proofwriter/test.references.json.gz",
                    "data/medcalc/test.inputs.json.gz", "data/medcalc/test.references.json.gz")}}
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k in ("existing",)}, indent=1))


if __name__ == "__main__":
    main()
