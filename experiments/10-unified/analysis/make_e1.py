"""Build uncapped MuSiQue training sets and pin the E1 fit and assessment IDs."""
import argparse
import math
from pathlib import Path

import yaml

from slm_decomposition import musique, unified
from slm_decomposition.common import load_config, sha256, write_json
from slm_decomposition.panels import write_gz

from make_u1 import ROOT, h, hop_steps, musique_rows
from make_u_eval import prepare


SEEDS = (17, 2)


def build(source, output):
    output.mkdir(parents=True, exist_ok=True)
    training = [row for row in musique_rows(source) if row["answerable"]]
    items = list(prepare("hops", ROOT / "data/musique-d0", ["dev500"]))
    if len(items) != 500 or len({ref["group"] for _, ref in items}) != 500:
        raise ValueError("Expected the locked 500 MuSiQue development groups")
    if {row["id"] for row in training} & {case["id"].split("/", 2)[2] for case, _ in items}:
        raise ValueError("MuSiQue train overlaps development")
    index = sorted((ref["group"], case["id"]) for case, ref in items)
    index.sort(key=lambda entry: h("e1-dev-v1|" + entry[0]))
    fit = [id_ for _, id_ in index[:250]]
    assessment = [id_ for _, id_ in index[250:]]
    roles = {
        "reader": hop_steps(training),
        "decomposer": [
            {"id": row["id"], "prompt": unified.translation_prompt("hops", unified.hops_body(row["question"])),
             "target": "\n".join(unified.hop_line(i, hop["question"])
                                 for i, hop in enumerate(row["question_decomposition"], 1))}
            for row in training
        ],
        "whole": [
            {"id": row["id"], "prompt": musique.prompt(row, row["question"], "direct"),
             "target": f"Answer: {row['answer']}"}
            for row in training
        ],
    }
    config = load_config(ROOT / "configs/unified-translator.yaml")
    config.pop("_path", None)
    config["training"]["targets"] += ["gate_proj", "up_proj", "down_proj"]
    config["training"]["epochs"] = 2
    accumulation = config["training"]["accumulation"]
    combined_budget = 2 * sum(math.ceil(len(roles[role]) / accumulation) for role in ("reader", "decomposer"))
    records = {}
    for role, rows in roles.items():
        rows.sort(key=lambda row: h(f"e1-{role}|{row['id']}"))
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Invalid E1 {role} example IDs")
        path = output / f"{role}.json.gz"
        write_gz(path, [dict(row, task="hops") for row in rows])
        updates_per_epoch = math.ceil(len(rows) / accumulation)
        settings = dict(config["training"], parents=len(rows))
        # Match the sum of reader and decomposer updates for one seed.
        if role == "whole":
            settings["epochs"] = math.ceil(combined_budget / updates_per_epoch)
            settings["max_sequence_tokens"] = 8192
        config_path = output / f"{role}.yaml"
        config_path.write_text(yaml.safe_dump(dict(config, training=settings, data={"train": path.name}), sort_keys=False))
        total = combined_budget if role == "whole" else 2 * updates_per_epoch
        records[role] = {"examples": len(rows), "updates": total, "midpoint": total // 2,
                         "data_sha256": sha256(path), "config_sha256": sha256(config_path)}
    write_gz(output / "inputs.json.gz", [case for case, _ in items])
    write_gz(output / "references.json.gz", {case["id"]: ref for case, ref in items})
    write_json(output / "manifest.json", {
        "training_source_sha256": sha256(source), "inputs_sha256": sha256(output / "inputs.json.gz"),
        "references_sha256": sha256(output / "references.json.gz"), "seeds": SEEDS,
        "fit": fit, "assessment": assessment, "roles": records,
    })
    print(records, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--musique", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.musique, args.output)
