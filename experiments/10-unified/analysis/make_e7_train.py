"""E7 training data with U1's MuSiQue budget: 8,000 decomposition examples and 8,000 hop reads, chosen by hash from
the prepared 2WikiMultiHopQA training split (make_e7.py), with U1's translator and solver configs (rank-16 LoRA on
attention, one epoch, 1,000 updates each). Examples longer than the 4,096-token training limit (prompt and target,
0.8B tokenizer) are left out before the hash draw, and their number is recorded; evaluation prompts are not limited.

    HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/make_e7_train.py \
        --prepared runs/local/future-e7/prepared --output runs/local/future-e7/train-u1budget
"""
import argparse
import hashlib
from pathlib import Path

import yaml

from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.panels import write_gz

ROOT = Path(__file__).resolve().parents[3]
BUDGET = 8000
ROLES = {"decomposer": "configs/unified-translator.yaml", "reader": "configs/unified-solver.yaml"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from slm_decomposition.model import encode_chat
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"budget": BUDGET, "source": {}, "roles": {}}
    tokenizer = None
    for role, config_path in ROLES.items():
        source = args.prepared / "train" / f"{role}.json.gz"
        rows = read_json(source)
        base = load_config(ROOT / config_path)
        base.pop("_path", None)
        if tokenizer is None:
            model = select_model(base, "0.8b")["model"]
            tokenizer = AutoTokenizer.from_pretrained(model["checkpoint"], revision=model["revision"], local_files_only=True)
        limit = base["training"]["max_sequence_tokens"]
        ranked = sorted(rows, key=lambda r: hashlib.sha256(f"e7-u1budget|{role}|{r['id']}".encode()).digest())
        chosen, lengths, too_long = [], [], 0
        for r in ranked:
            n = len(encode_chat(tokenizer, r["prompt"])) + len(tokenizer.encode(r["target"], add_special_tokens=False)) + 1
            if n > limit:
                too_long += 1
                continue
            chosen.append(r)
            lengths.append(n)
            if len(chosen) == BUDGET:
                break
        order = sorted(range(len(chosen)), key=lambda i: hashlib.sha256(f"e7-order|{chosen[i]['id']}".encode()).digest())
        chosen, lengths = [chosen[i] for i in order], [lengths[i] for i in order]
        data, cfg = args.output / f"{role}.json.gz", args.output / f"{role}.yaml"
        write_gz(data, chosen)
        training = dict(base["training"], parents=len(chosen))
        cfg.write_text(yaml.safe_dump(dict(base, training=training, data={"train": data.name}), sort_keys=False))
        manifest["source"][role] = {"rows": len(rows), "sha256": sha256(source)}
        manifest["roles"][role] = {"examples": len(chosen), "skipped_over_limit_before_budget_filled": too_long, "updates": -(-len(chosen) // training["accumulation"]),
                                   "tokens_max": max(lengths), "tokens_mean": sum(lengths) / len(lengths),
                                   "data_sha256": sha256(data), "config_sha256": sha256(cfg),
                                   "comparison_targets": sum("relevant values in order" in r["target"] for r in chosen)}
    write_json(args.output / "manifest.json", manifest)
    print(manifest["roles"])


if __name__ == "__main__":
    main()
