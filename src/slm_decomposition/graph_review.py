"""Plan Section 40.1 (G1): score fixed candidate translations under a translator, for the neural half of the
graph review. A model never reviews its own work here: it only gives the probability of texts that code wrote
or that a translator already produced.

Each unit file (from experiments/5-graph-construction/analysis/make_g1.py) maps a key to {context, sentence,
text}. The prompt is T1a's translation prompt (`fuzzy.translation_prompt`, with `--shots` worked examples for an
untuned model); the score is the mean token log-probability of `text` plus the end of text.

    python -m slm_decomposition.graph_review --config configs/translate.yaml --model 4b --adapter PATH|none \
        --shots 0 --units U1.json.gz [U2.json.gz ...] --output DIR [--label a3-4b] [--shard 1/2] [--limit N]

Writes DIR/<unit file stem>-<label>.json (key -> score) per unit file, skipping files already written, and
DIR/receipt-<label>.json.
"""
import argparse
from pathlib import Path
import time

from . import fuzzy
from .common import load_config, read_json, select_model, sha256, write_json


def stem(path):
    return Path(path).name.replace(".json.gz", "").replace(".json", "")


def score(config_path, size, adapter, shots, unit_files, output, label, shard=None, limit=None, budget=24576):
    import torch
    from .model import encode_chat, load_adapter, load_model
    from .verify import _forward
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = select_model(load_config(config_path), size)
    wrapper, tok = load_model(config["model"])
    if adapter:
        load_adapter(wrapper, adapter)
    part = f".part{shard[0]}of{shard[1]}" if shard else ""
    for path in unit_files:
        target_file = output / f"{stem(path)}{part}-{label}.json"
        if target_file.exists():
            print(f"{target_file.name}: already written", flush=True)
            continue
        rows = read_json(path)
        keys = sorted(rows)
        if shard:
            keys = keys[shard[0] - 1::shard[1]]
        if limit:
            keys = keys[:limit]
        sequences, positions, targets = [], [], []
        for k in keys:
            row = rows[k]
            prefix = encode_chat(tok, fuzzy.translation_prompt(row["context"], row["sentence"], shots))
            target = tok.encode(row["text"], add_special_tokens=False) + [tok.eos_token_id]
            sequences.append(prefix + target[:-1])
            positions.append(list(range(len(prefix) - 1, len(prefix) + len(target) - 1)))
            targets.append(target)
        started = time.perf_counter()

        def mean_logprob(i, logits):
            lp = torch.log_softmax(logits, -1)
            return float(lp[torch.arange(len(targets[i])), torch.tensor(targets[i], device=lp.device)].mean())

        scores = _forward(wrapper, tok, sequences, positions, budget, mean_logprob)
        write_json(target_file, dict(zip(keys, scores)))
        print(f"{target_file.name}: {len(keys)} candidates in {time.perf_counter() - started:.0f} s", flush=True)
    write_json(output / f"receipt-{label}.json", {
        "model": size, "adapter": sha256(adapter) if adapter else None, "shots": shots,
        "units": {stem(p): sha256(p) for p in unit_files}, "config": sha256(config_path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/translate.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True, help="adapter path, or 'none' for the untuned model")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--units", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--shard", help="i/n: score every n-th candidate from the i-th")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--budget", type=int, default=24576, help="tokens per forward batch")
    args = parser.parse_args()
    shard = tuple(map(int, args.shard.split("/"))) if args.shard else None
    score(args.config, args.model, None if args.adapter == "none" else args.adapter, args.shots, args.units,
          args.output, args.label, shard, args.limit, args.budget)


if __name__ == "__main__":
    main()
