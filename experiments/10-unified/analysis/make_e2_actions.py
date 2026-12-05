"""Replace only the capped MathGAP statement targets and prompts for E2-a."""
import argparse
from pathlib import Path

from slm_decomposition import action_fields, fuzzy, unified
from slm_decomposition.common import read_json, sha256, write_json
from slm_decomposition.panels import write_gz

from make_u1 import ROOT


def build(source, output):
    parents = read_json(ROOT / "data/phase2/train.json.gz")
    replacements = {}
    for parent in parents:
        ref = parent["reference"]
        for index, (sentence, example) in enumerate(zip(ref["sentences"], fuzzy.translation_examples(ref)[:-1], strict=True)):
            key = f"{parent['id']}/s{index}"
            actions = action_fields.gold_actions(sentence, training=True)
            prompt = unified.translation_prompt("quantity", action_fields.prompt(example["prompt"]))
            target = "\n".join(action.target() for action in actions) or "None"
            replacements[key] = (unified.translation_prompt("quantity", example["prompt"]), example["target"], prompt, target)
    rows = read_json(source)
    changed = 0
    for row in rows:
        if row["task"] == "quantity" and not row["id"].endswith("/question"):
            old_prompt, old_target, prompt, target = replacements[row["id"]]
            if (row["prompt"], row["target"]) != (old_prompt, old_target):
                raise ValueError(f"MathGAP training provenance mismatch: {row['id']}")
            row.update(prompt=prompt, target=target)
            changed += 1
    write_gz(output / "translator.json.gz", rows)
    write_json(output / "manifest.json", {"source": sha256(source), "changed_mathgap_rows": changed,
                                         "examples": len(rows), "sha256": sha256(output / "translator.json.gz")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/local/u1/translator.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
