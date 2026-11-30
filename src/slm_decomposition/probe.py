"""Base-model probe for T1a: is the "to match" failure there before fine-tuning?

Selects items of the sentence-level test (data/phase2/sentences.*) and writes them as a public input
file to data/probes/; scoring reuses data/phase2/sentences.references.json.gz.

- every statement that contains "to match" ("X would need N more to match Y", gold: X has N fewer),
  in any stratum (to_match, pronoun, implicit_unit, two_facts, ...);
- a control: the first CONTROL items (by ID) of each F1 comparison stratum, the trained wordings and
  the two other held-out ones (lacks, surplus).

    python -m slm_decomposition.probe
"""
import gzip
import hashlib
import json
from pathlib import Path

from . import fuzzy
from .common import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "phase2"
OUT = ROOT / "data" / "probes"
CONTROL = 100


def inverted(text):
    return "to match" in text


def select(inputs, references):
    probe = [row for row in inputs if row["kind"] == "statement" and inverted(row["sentence"])]
    for name in sorted(fuzzy.RELATIONS):
        if name == "to_match" or fuzzy.RELATIONS[name][3] != "F1":
            continue
        rows = sorted((row for row in inputs if references[row["id"]]["stratum"] == f"F1/{name}"),
                      key=lambda row: row["id"])
        probe += [row for row in rows if not inverted(row["sentence"])][:CONTROL]
    return sorted(probe, key=lambda row: row["id"])


def main():
    inputs = read_json(SOURCE / "sentences.inputs.json.gz")
    references = read_json(SOURCE / "sentences.references.json.gz")
    probe = select(inputs, references)
    if len({row["id"] for row in probe}) != len(probe):
        raise ValueError("Duplicate probe items")
    path = OUT / "to-match.inputs.json.gz"
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.dumps(probe, ensure_ascii=False, sort_keys=True).encode()
    with gzip.GzipFile(path, "wb", mtime=0) as handle:
        handle.write(data)
    counts = {}
    for row in probe:
        stratum = references[row["id"]]["stratum"]
        key = "to match" if inverted(row["sentence"]) else stratum
        counts[key] = counts.get(key, 0) + 1
    write_json(OUT / "manifest.json", {
        "purpose": __doc__.strip().splitlines()[0],
        "source": {name: sha256(SOURCE / name) for name in ("sentences.inputs.json.gz", "sentences.references.json.gz")},
        "references": "data/phase2/sentences.references.json.gz",
        "files": {path.name: sha256(path)}, "items": len(probe), "counts": counts,
        "shots_sha256": hashlib.sha256(json.dumps(fuzzy.SHOTS).encode()).hexdigest(),
    })
    print(f"Wrote {len(probe)} items to {path}: {counts}")


if __name__ == "__main__":
    main()
