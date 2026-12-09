"""2a data: whole-passage training examples, the training config and the output cap (December 8, 2026; development).

Training passages and wordings match the final version's translator on the two tasks 2a starts with:
- MathGAP: all 1,024 phase-2 training passages (data/phase2/train.json.gz; the sentence mixture's 8,000 MathGAP
  examples are drawn from these), with the final version's 400 polarity rewordings applied to the same sentences
  (runs/local/future-e2d/manifest.json "changes"); held-out frames are checked absent, as in polarity.training.
- CLUTRR: the 2,000 training stories behind the sentence mixture's kinship examples (xtasks.clutrr_gold).
One example per passage: whole_passage.prompt -> whole_passage.target (every sentence's gold lines, "[n] None" for
sentences with none, then MathGAP's question).

Budget, declared before training (FUTURE_EXPERIMENTS.md 2a): the sentence translator's update share for these two
tasks. The final version trains 10,000 updates on a balanced five-task mixture (2,000 per task); 2a trains 4,000
updates on a balanced two-task mixture, otherwise the final version's recipe (rank 32 on attention and MLP, learning
rate 6e-5, accumulation 8, 4,096-token limit). Checkpoints at 500 (about one pass, roughly the sentence model's
supervised target tokens), 1,000, 2,000 and 3,000 updates and the final adapter; the final version's rule chooses
among them (unified_metrics select-checkpoint: macro accuracy on the development panels). Supervised target tokens
are reported for both systems.

Output cap: 1.25 x the longest gold whole-passage target on the development panels, rounded up to 64 tokens;
truncation is counted by depth.

    PYTHONPATH=src .venv/bin/python -I experiments/10-unified/analysis/make_e2a_whole.py --output runs/local/future-e2a
"""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import yaml

from slm_decomposition import polarity, xtasks
from slm_decomposition.common import read_json, sha256, write_json
from slm_decomposition.panels import write_gz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("whole_passage", HERE.parent / "e2a/whole_passage.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

DEV = ROOT / "runs/a6000/e3e5-e2d-a6000-1/out/panels"
E2D = ROOT / "runs/local/future-e2d/manifest.json"
UPDATES, CHECKPOINTS, MAX_TOKENS = 4000, (500, 1000, 2000, 3000), 4096


def mathgap():
    changes = {c["id"]: c for c in read_json(E2D)["changes"] if c["frame"] != "q_behind"}
    rows, applied = [], 0
    for r in read_json(ROOT / "data/phase2/train.json.gz"):
        ref = r["reference"]
        sentences = []
        for i, s in enumerate(ref["sentences"]):
            change = changes.get(f"{r['id']}/s{i}")
            if change:
                if change["old"] != s["text"]:
                    raise ValueError(f"{r['id']}/s{i}: rewording does not match the sentence")
                applied += 1
            sentences.append(change["new"] if change else s["text"])
        rows.append({"id": f"{r['id']}/whole", "task": "quantity",
                     "prompt": W.prompt("quantity", sentences, ref["question_gold"]["text"]),
                     "target": W.target([s["gold"] for s in ref["sentences"]], ref["question_gold"]["gold"])})
    if applied != len(changes):
        raise ValueError(f"applied {applied} of {len(changes)} rewordings")
    trained, held = polarity.split()
    if any(p in row["prompt"] for row in rows for p in ("to match", "lacks", *(polarity.KEYS[f] for f in held))):
        raise ValueError("A held-out wording reached the training prompts")
    return rows, applied


def clutrr():
    rows = []
    for r in read_json(ROOT / "data/clutrr/train.json.gz"):
        sentences, gold = xtasks.clutrr_gold(r["document"], r["reference"])
        rows.append({"id": f"{r['id']}/whole", "task": "kinship", "prompt": W.prompt("kinship", sentences),
                     "target": W.target(gold)})
    return rows


def dev_targets():
    """Gold whole-passage targets for the development panels (MathGAP and CLUTRR), with the MathGAP depth."""
    cases, refs = read_json(DEV / "inputs.json.gz"), read_json(DEV / "references.json.gz")
    out = []
    for case in cases:
        if case["task"] not in W.INSTRUCTION:
            continue
        ref = refs[case["id"]]
        gold = [g for item, g in zip(case["units"], ref["units"], strict=True) if item["kind"] == "line"]
        question = next((g[0] for item, g in zip(case["units"], ref["units"], strict=True)
                         if item["kind"] == "question"), None)
        depth = case["id"].split("/")[1] if case["task"] == "quantity" else "clutrr"
        out.append((case["task"], depth, W.case_prompt(case), W.target(gold, question)))
    return out


def tokens(texts):
    from transformers import AutoTokenizer
    cfg = yaml.safe_load((ROOT / "configs/e2-capacity.yaml").read_text())["model"]
    tok = AutoTokenizer.from_pretrained(cfg["checkpoint"], revision=cfg["revision"], local_files_only=True)
    return [len(tok.encode(t, add_special_tokens=False)) for t in texts]


def stats(values):
    a = np.array(values)
    return {"n": len(a), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p99_5": float(np.percentile(a, 99.5)), "max": int(a.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quantity, applied = mathgap()
    rows = quantity + clutrr()
    prompt_tokens = tokens([r["prompt"] for r in rows])
    target_tokens = tokens([r["target"] for r in rows])
    longest = max(p + t for p, t in zip(prompt_tokens, target_tokens))
    if longest + 32 > MAX_TOKENS:  # chat template and special tokens
        raise ValueError(f"a training example needs {longest} tokens")
    dev = dev_targets()
    dev_target = tokens([d[3] for d in dev])
    dev_prompt = tokens([d[2] for d in dev])
    cap = int(math.ceil(1.25 * max(dev_target) / 64) * 64)
    by_depth = defaultdict(list)
    for (task, depth, _, _), n in zip(dev, dev_target):
        by_depth[f"{task}/{depth}"].append(n)
    sentence = read_json(ROOT / "runs/local/future-e2d/translator.json.gz")
    sentence_targets = {t: tokens([r["target"] for r in sentence if r["task"] == t]) for t in ("quantity", "kinship")}

    config = yaml.safe_load((ROOT / "configs/e2-capacity.yaml").read_text())
    counts = Counter(r["task"] for r in rows)
    per_epoch = math.ceil(max(counts.values()) * len(counts) / config["training"]["accumulation"])
    config["data"]["train"] = "whole.json.gz"
    config["training"].update(parents=len(rows), epochs=math.ceil(UPDATES / per_epoch), planned_updates=UPDATES,
                              balance_tasks=True)
    args.output.mkdir(parents=True, exist_ok=True)
    digest = write_gz(args.output / "whole.json.gz", rows)
    (args.output / "whole.yaml").write_text(
        "# 2a whole-passage translator (make_e2a_whole.py): configs/e2-capacity.yaml (the final version's recipe) with\n"
        "# the whole-passage data, a balanced two-task mixture and 4,000 planned updates.\n" +
        yaml.safe_dump(config, sort_keys=False))
    supervised = {
        "whole_passage": {t: {"examples": counts[t], "target_tokens_per_pass": int(sum(
            n for r, n in zip(rows, target_tokens) if r["task"] == t))} for t in counts},
        "sentence_mixture": {t: {"examples": len(v), "target_tokens_per_pass": int(sum(v))}
                             for t, v in sentence_targets.items()},
        "note": ("the final version draws each task's examples about 2,000 x 8 / its example count times over its "
                 "10,000 updates (balanced five-task mixture, two epochs of the largest task); 2a draws its passages "
                 "about 4,000 x 8 / 2 / count times by the final adapter")}
    manifest = {
        "version": W.VERSION, "builder_sha256": sha256(Path(__file__)), "whole_passage_sha256": sha256(HERE.parent /
                                                                                                      "e2a/whole_passage.py"),
        "rows": dict(counts), "rewordings_applied": applied, "data_sha256": digest,
        "config_sha256": sha256(args.output / "whole.yaml"),
        "budget": {"planned_updates": UPDATES, "checkpoints": list(CHECKPOINTS), "epochs": config["training"]["epochs"],
                   "updates_per_epoch": per_epoch, "seeds": [17, 2],
                   "selection": "unified_metrics select-checkpoint (macro accuracy, development panels)"},
        "lengths": {"train_prompt": stats(prompt_tokens), "train_target": stats(target_tokens),
                    "longest_train_example": longest, "dev_prompt": stats(dev_prompt), "dev_target": stats(dev_target),
                    "dev_target_by_depth": {k: stats(v) for k, v in sorted(by_depth.items())}},
        "cap": cap, "cap_rule": "1.25 x the longest development target, rounded up to 64 tokens",
        "supervised_tokens": supervised}
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("rows", "rewordings_applied", "budget", "cap")}, indent=1))
    print(json.dumps(manifest["lengths"], indent=1))
    print(json.dumps(supervised, indent=1))


if __name__ == "__main__":
    main()
