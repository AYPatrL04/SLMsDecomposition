"""Restore the excluded MathGAP translator rows while preserving the original mixture."""
import argparse
from collections import defaultdict
from pathlib import Path

import yaml

from slm_decomposition.common import load_config, read_json, sha256, write_json

from make_u1 import ROOT, cap, quantity_translations, write


def build(source, output):
    mixture = defaultdict(list)
    original = read_json(source)
    for row in original:
        mixture[row["task"]].append({k: v for k, v in row.items() if k != "task"})
    quantity = quantity_translations()
    key = lambda row: row["id"]
    if sorted(mixture["quantity"], key=key) != sorted(cap(quantity, "tr|quantity"), key=key):
        raise ValueError("The original MathGAP mixture does not match the hash-capped training corpus")
    if len({r["id"] for r in quantity}) != len(quantity):
        raise ValueError("Duplicate MathGAP translator IDs")

    output.mkdir(parents=True, exist_ok=True)
    mixture["quantity"] = quantity
    data = output / "translator.json.gz"
    counts, digest = write(data, mixture)
    variant = read_json(data)
    if [r for r in original if r["task"] != "quantity"] != [r for r in variant if r["task"] != "quantity"]:
        raise ValueError("The variant changed examples from another task")

    config = load_config(ROOT / "configs/unified-translator.yaml")
    config.pop("_path", None)
    config["data"] = {"train": data.name}
    config["training"]["parents"] = len(variant)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(output / "mixture.json", {
        "original_sha256": sha256(source), "variant_rows_sha256": digest,
        "original_examples": len(original), "variant_examples": len(variant),
        "added_mathgap_examples": len(variant) - len(original), "variant_tasks": counts,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/local/u1/translator.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
