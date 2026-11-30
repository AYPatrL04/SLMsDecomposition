"""Build the Section 39 (SB) test panels D8-B and D16-B: fresh two-chain cases from the ladder generator.

Run only after Section 39 is frozen. Seeds are new ("ladder|D8|sb|..."); every case is disjoint, by both
duplicate keys of `panels.signatures`, from the study panel, the training parents, every ladder panel, and
the canonical cases behind every Phase 2 panel and training passage. Answer signs are balanced.

    python -m slm_decomposition.sb_panels --output data/sb
"""

import argparse
import json
from pathlib import Path

from .common import read_json, sha256
from .panels import SIGNS, generate, signatures, write_gz

PANELS = {"D8-B": (8, 8), "D16-B": (16, 16)}
SIZE = 512


def exclusions(root):
    """Signature keys of every earlier MathGAP case in the repository."""
    sources = [root / "data" / "inputs.json.gz", root / "data" / "train.json.gz",
               *sorted(p for p in (root / "data" / "ladder").glob("*.inputs.json.gz") if not p.name.startswith("._"))]
    cases = [row for path in sources for row in read_json(path)]
    for path in sorted(p for p in (root / "data" / "phase2").glob("*.references.json.gz") if not p.name.startswith("._")):
        cases += [ref["canonical"] for ref in read_json(path).values() if "canonical" in ref]
    cases += [row["reference"]["canonical"] for row in read_json(root / "data" / "phase2" / "train.json.gz")]
    taken = set()
    for row in cases:
        taken.update(k for k in signatures({k: row[k] for k in ("id", "document", "question")}) if k is not None)
    return taken, {str(p.relative_to(root)): sha256(p) for p in sources}, len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sb"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    if any(args.output.glob("*.json.gz")):
        raise FileExistsError(f"{args.output} already holds panels; they are built once")
    taken, sources, excluded = exclusions(args.root)
    manifest = {"excluded_cases": excluded, "sources": sources, "panels": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, depths in PANELS.items():
        cases, references = generate(name.split("-")[0], "sb", SIZE, depths, taken)
        manifest["panels"][name] = {
            "depths": list(depths), "n": SIZE,
            "inputs_sha256": write_gz(args.output / f"{name}.inputs.json.gz", cases),
            "references_sha256": write_gz(args.output / f"{name}.references.json.gz", references),
            "signs": {s: sum(r["sign"] == s for r in references.values()) for s in SIGNS}}
        print(f"{name}: {SIZE} cases", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
