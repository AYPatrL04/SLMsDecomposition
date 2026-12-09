"""E1-d-CoT: the matched reasoning-trained whole-question 0.8B for MuSiQue (FUTURE_EXPERIMENTS E1, December 5: "a
structural claim against reasoning-trained models would also require a matched 0.8B trained on MuSiQue gold hop
traces before the answer").

Built from E1's prepared sets (`make_e1.py` output), so it uses exactly E1-d's 19,938 answerable training questions,
prompts and training configuration (`whole.yaml`: rank 16 on attention and MLP, 16,640 updates), with two changes:

  prompt  E1-d's prompt with its last line replaced by the reasoning-first instruction (`musique.prompt(..., "cot")`;
          the two prompts differ only in that line, checked for every row)
  target  the gold hops in order, each "<hop question>? <gold hop answer>." ("?" added where MuSiQue omits it),
          earlier answers substituted for "#k"
          (hop questions from E1's decomposer targets, answers from E1's reader targets), then "Answer: <answer>"

    HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/make_e1_cot.py \
        --e1 runs/local/future-e1 --output runs/local/future-e1-cot
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]

import yaml  # noqa: E402

from slm_decomposition import musique, unified as u  # noqa: E402
from slm_decomposition.common import read_json, sha256, write_json  # noqa: E402
from slm_decomposition.panels import write_gz  # noqa: E402

COT_TAIL = "Think step by step, then end with 'Answer: <answer>', a short phrase taken from the paragraphs."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--e1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    whole = read_json(args.e1 / "whole.json.gz")
    hops = {r["id"]: r["target"] for r in read_json(args.e1 / "decomposer.json.gz")}
    reads = defaultdict(dict)
    for r in read_json(args.e1 / "reader.json.gz"):
        qid, k = r["id"].rsplit("/#", 1)
        if not r["target"].startswith("Value: "):
            raise ValueError(f"{r['id']}: unexpected reader target")
        reads[qid][int(k)] = r["target"][len("Value: "):]
    rows, targets = [], []
    for r in whole:
        if not r["prompt"].endswith("\n" + musique.INSTRUCT):
            raise ValueError(f"{r['id']}: E1-d prompt does not end with the direct instruction")
        prompt = r["prompt"][: -len(musique.INSTRUCT)] + COT_TAIL
        lines, answers = [], {}
        templates = hops[r["id"]].split("\n")
        for k, line in enumerate(templates, 1):
            if not line.startswith(f"#{k}: "):
                raise ValueError(f"{r['id']}: hop line {k} malformed")
            answers[k] = reads[r["id"]][k]
            question = u.substitute(line.split(": ", 1)[1], {j: a for j, a in answers.items() if j < k}).strip()
            question = question if question.endswith("?") else question + "?"
            lines.append(f"{question} {answers[k]}.")
        if set(reads[r["id"]]) != set(range(1, len(templates) + 1)):
            raise ValueError(f"{r['id']}: hop answers do not match hop lines")
        target = "\n".join(lines) + "\n" + r["target"]
        rows.append(dict(r, prompt=prompt, target=target))
        targets.append(target)
    config = yaml.safe_load((args.e1 / "whole.yaml").read_text())
    config["data"] = {"train": "whole-cot.json.gz"}
    data, cfg = args.output / "whole-cot.json.gz", args.output / "whole-cot.yaml"
    write_gz(data, rows)
    cfg.write_text(yaml.safe_dump(config, sort_keys=False))
    lengths = sorted(len(t) for t in targets)
    write_json(args.output / "manifest.json", {
        "e1_whole_sha256": sha256(args.e1 / "whole.json.gz"), "e1_whole_yaml_sha256": sha256(args.e1 / "whole.yaml"),
        "examples": len(rows), "data_sha256": sha256(data), "config_sha256": sha256(cfg),
        "target_chars": {"median": lengths[len(lengths) // 2], "max": lengths[-1]}, "code_sha256": sha256(Path(__file__))})
    print(json.dumps({"examples": len(rows), "target_chars_median": lengths[len(lengths) // 2], "max": lengths[-1]}))
    print(rows[0]["target"])
    print(rows[0]["prompt"][-200:])


if __name__ == "__main__":
    main()
