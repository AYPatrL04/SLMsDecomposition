"""E7-B3: the matched whole-question 0.8B controls for 2WikiMultiHopQA (teammate review, December 5).

The same 8,000 training questions as the E7 pipeline's decomposer (`make_e7_train.py`), each given whole with its ten
context paragraphs, in the evaluation prompt of the frozen controls (`e4_frozen_dev.prompt`, i.e. `musique.prompt`).
The update budget is the pipeline's combined one: decomposer 1,000 + reader 1,000 = 2,000 updates (two epochs), with
U1's translator config (rank-16 LoRA on attention), as for the formal tasks' B3.

  direct  target "Answer: <gold answer>"                                   (B3)
  cot     the gold hops in order, earlier answers substituted, each with   (B3-CoT)
          its gold answer; a comparison names the two values it compares;
          then "Answer: <gold answer>"

The gold hops come from the same oracle as the pipeline's training data (`make_e7.assemble`), and the build refuses a
question whose rendered final answer differs from the gold answer. Reads the downloaded Parquet, so run it isolated:

    HF_HUB_OFFLINE=1 .venv/bin/python -I experiments/10-unified/analysis/make_e7_whole.py \
        --raw runs/local/future-e7/raw/train.parquet --pipeline runs/local/future-e7/train-u1budget \
        --output runs/local/future-e7/train-whole
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]

import yaml  # noqa: E402

import make_e7  # noqa: E402
from slm_decomposition import musique, unified as u  # noqa: E402
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json  # noqa: E402
from slm_decomposition.panels import write_gz  # noqa: E402

UPDATES = 2000  # the E7 pipeline's decomposer (1,000) plus reader (1,000) updates


def reasoning(row, hops):
    """Gold hops as text: 'Q? A.' per hop, earlier answers substituted; comparisons name both values."""
    answers, lines = {}, []
    for i, hop in enumerate(hops, 1):
        if hop.get("comparison"):
            a, b = [int(x) for x in hop["question"].rsplit("are #", 1)[1].rstrip(".").split(" and #")]
            lines.append(f"{row['question']} Comparing {answers[a]} and {answers[b]}: {hop['answer']}.")
        else:
            lines.append(f"{u.substitute(hop['question'], answers)} {hop['answer']}.")
        answers[i] = hop["answer"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="the pinned 2WikiMultiHopQA train Parquet")
    parser.add_argument("--pipeline", type=Path, required=True, help="make_e7_train.py output (the 8,000 questions)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    order = [r["id"] for r in read_json(args.pipeline / "decomposer.json.gz")]
    wanted = {i.split("/", 1)[1] for i in order}
    built = {}
    for row in make_e7.rows(args.raw):
        if row["_id"] not in wanted:
            continue
        context = json.loads(row["context"])
        case = {"id": "2wiki/" + row["_id"], "task": "hops",
                "units": [{"kind": "decomposition", "source": row["question"], "prompt": u.hops_body(row["question"])}],
                "paragraphs": [{"idx": i, "title": title, "paragraph_text": " ".join(sentences)}
                               for i, (title, sentences) in enumerate(context)]}
        hops, _ = make_e7.assemble(row, context)
        if make_e7.norm(hops[-1]["answer"]) != make_e7.norm(row["answer"]):
            raise ValueError(f"{case['id']}: rendered answer differs from gold")
        built[case["id"]] = (case, row, hops)
    if set(built) != set(order):
        raise ValueError(f"{len(set(order) - set(built))} pipeline questions not found in the raw file")

    from transformers import AutoTokenizer
    from slm_decomposition.model import encode_chat
    base = load_config(ROOT / "configs/unified-translator.yaml")
    base.pop("_path", None)
    model = select_model(base, "0.8b")["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["checkpoint"], revision=model["revision"], local_files_only=True)
    accumulation = base["training"]["accumulation"]
    manifest = {"pipeline_questions_sha256": sha256(args.pipeline / "decomposer.json.gz"), "raw_sha256": sha256(args.raw),
                "updates": UPDATES, "code_sha256": sha256(Path(__file__)), "arms": {}}
    for arm in ("direct", "cot"):
        rows = []
        for id_ in order:
            case, row, hops = built[id_]
            target = f"Answer: {row['answer']}" if arm == "direct" else f"{reasoning(row, hops)}\nAnswer: {row['answer']}"
            rows.append({"id": id_, "task": "hops", "prompt": musique.prompt(case, row["question"], arm), "target": target})
        targets = [len(tokenizer.encode(r["target"], add_special_tokens=False)) + 1 for r in rows]
        totals = [len(encode_chat(tokenizer, r["prompt"])) + t for r, t in zip(rows, targets)]
        settings = dict(base["training"], parents=len(rows), epochs=-(-UPDATES // -(-len(rows) // accumulation)),
                        max_sequence_tokens=8192)
        if max(totals) > settings["max_sequence_tokens"]:
            raise ValueError(f"{arm}: longest example {max(totals)} tokens")
        data, cfg = args.output / f"{arm}.json.gz", args.output / f"{arm}.yaml"
        write_gz(data, rows)
        cfg.write_text(yaml.safe_dump(dict(base, training=settings, data={"train": data.name}), sort_keys=False))
        manifest["arms"][arm] = {"examples": len(rows), "epochs": settings["epochs"],
                                 "updates": settings["epochs"] * -(-len(rows) // accumulation),
                                 "target_tokens_max": max(targets), "target_tokens_mean": sum(targets) / len(targets),
                                 "example_tokens_max": max(totals), "example_tokens_mean": sum(totals) / len(totals),
                                 "eval_cap": max(512, -(-3 * max(targets) // 2)),
                                 "data_sha256": sha256(data), "config_sha256": sha256(cfg)}
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest["arms"], indent=1))
    print("example cot target:\n" + rows[0]["target"])


if __name__ == "__main__":
    main()
