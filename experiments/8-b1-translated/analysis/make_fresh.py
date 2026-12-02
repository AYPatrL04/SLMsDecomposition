"""Plan Section 43 (B1 on translated graphs): fresh MathGAP panels nobody has seen, rendered exactly as the
phase-2 dev panels (fuzzy.render, held-out wordings in F1 and F2), excluding every case already used anywhere
(training data, ladder panels, phase-2 dev panels, sentence test and training passages).

    python experiments/8-b1-translated/analysis/make_fresh.py --output data/b1-fresh
"""
import argparse
from pathlib import Path

from slm_decomposition import fuzzy
from slm_decomposition.common import read_json
from slm_decomposition.panels import existing_signatures, signatures, write_gz

PANELS = {"D16": ((16, 16), 256), "D32": ((32, 32), 128)}
TIERS = ("F1", "F2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/b1-fresh"))
    args = parser.parse_args()
    exclude = [Path("data/train.json.gz"), Path("data/inputs.json.gz"),
               *sorted(Path("data/ladder").glob("[!.]*.inputs.json.gz"))]
    taken = existing_signatures(exclude)
    phase2 = sorted(Path("data/phase2").glob("[!.]*-dev.references.json.gz"))
    for path in phase2:  # rendered panels: exclude their canonical cases
        for reference in read_json(path).values():
            taken.update(k for k in signatures(reference["canonical"]) if k is not None)
    for row in read_json(Path("data/phase2/train.json.gz")):
        taken.update(k for k in signatures(row["reference"]["canonical"]) if k is not None)
    exclude += phase2 + [Path("data/phase2/train.json.gz")]
    files = {}
    for panel, (depths, n) in PANELS.items():
        cases = fuzzy.draw_cases(f"b1|{panel}|fresh1", n, depths, taken)
        for tier in TIERS:
            rendered = [fuzzy.render(case, reference, tier) for case, reference in cases]
            for public, reference in rendered:
                fuzzy.validate(public, reference)
            stem = f"{panel}-{tier}-test"
            files[f"{stem}.inputs.json.gz"] = write_gz(args.output / f"{stem}.inputs.json.gz", [p for p, _ in rendered])
            files[f"{stem}.references.json.gz"] = write_gz(args.output / f"{stem}.references.json.gz",
                                                           {p["id"]: r for p, r in rendered})
            print(stem, n, flush=True)
    import json
    (args.output / "manifest.json").write_text(json.dumps(
        {"generator": "experiments/8-b1-translated/analysis/make_fresh.py", "prefix": "b1|<panel>|fresh1",
         "exclude": [str(p) for p in exclude], "sha256_of_decompressed_json": files}, indent=1) + "\n")


if __name__ == "__main__":
    main()
