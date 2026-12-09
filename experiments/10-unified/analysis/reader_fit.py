"""MuSiQue hop reader: accuracy on its own training reads against development reads built the same way.

Asked December 6 before any reader-swap test: is the 0.8B child solver for reading hops weak because it cannot fit
its training reads, or because what it learned does not transfer to new questions?

Training rows are sampled from the adapter's own training file (prompt + "Value: <gold hop answer>"). Development
rows are built from the 500 D0 dev questions exactly as `make_u1.hop_steps` built the training rows: the gold hop
question with earlier gold answers substituted, the top KEEP paragraphs by `filter_paragraphs` with the supporting
paragraph swapped in if missing, and the same instruction. So the two sets differ only in whether the reader saw
the item in training. Greedy decoding, cap 64 (as in the pipeline); exact match and token F1 after MuSiQue
normalization; dev final hops also accept the question's answer aliases.

    python experiments/10-unified/analysis/reader_fit.py --adapter W --train TRAIN.json.gz --output OUT.json
"""
import argparse
from collections import Counter, defaultdict
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]

from slm_decomposition import stepsolve, unified as U, unified_eval as infer  # noqa: E402
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json  # noqa: E402
from slm_decomposition.musique import normalize_answer  # noqa: E402

KEEP = 10  # make_u1.KEEP


def dev_rows(inputs, references):
    refs = read_json(references)
    rows = []
    for case in read_json(inputs):
        ref = refs[case["id"]]
        answers = {}
        n = len(case["decomposition"])
        for k, (q, hop) in enumerate(zip(case["decomposition"], ref["hops"], strict=True), 1):
            question = U.substitute(U.hop_line(k, q).split(": ", 1)[1], answers)
            keep = U.filter_paragraphs(case["paragraphs"], question, KEEP)
            if hop["support"] not in keep:
                keep = sorted(keep[:-1] + [hop["support"]])
            gold = [hop["answer"]] + (ref.get("aliases", []) if k == n else [])
            rows.append({"id": f"{case['id']}/#{k}", "k": k, "n": n, "gold": gold,
                         "prompt": U.child_prompt(None, [U.paragraph_text(case["paragraphs"][i]) for i in keep],
                                                  question, U.READ)})
            answers[k] = hop["answer"]
    return rows


def train_rows(path, count, seed):
    rows = [r for r in read_json(path) if r.get("task", "hops") == "hops" and "/#" in r["id"]]
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:count]:
        qid, k = r["id"].rsplit("/#", 1)
        n = int(qid[0]) if qid[0].isdigit() else None
        out.append({"id": r["id"], "k": int(k), "n": n, "gold": [U.read_value(r["target"])], "prompt": r["prompt"]})
    return out, len(rows)


def f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return float(p == g)
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def summary(rows):
    def part(sel):
        return {"n": len(sel), "exact_match": sum(r["em"] for r in sel) / max(1, len(sel)),
                "f1": sum(r["f1"] for r in sel) / max(1, len(sel)),
                "no_value": sum(r["value"] is None for r in sel)}
    by_k = defaultdict(list)
    for r in rows:
        by_k[r["k"]].append(r)
    return {"all": part(rows), "final_hops": part([r for r in rows if r["n"] and r["k"] == r["n"]]),
            "earlier_hops": part([r for r in rows if r["n"] and r["k"] < r["n"]]),
            "by_hop": {str(k): part(v) for k, v in sorted(by_k.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/musique-d0/dev500.inputs.json.gz")
    parser.add_argument("--references", type=Path, default=ROOT / "data/musique-d0/dev500.references.json.gz")
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/unified-translator.yaml")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train, train_total = train_rows(args.train, args.train_count, args.seed)
    dev = dev_rows(args.inputs, args.references)
    config = select_model(load_config(args.config), "0.8b")
    runner = infer.AdapterRunner(config, {"solver": args.adapter}, args.batch_size)
    report = {"adapter_sha256": sha256(args.adapter), "train_file_sha256": sha256(args.train),
              "train_reads_in_file": train_total, "code_sha256": sha256(Path(__file__))}
    examples = {}
    for name, rows in (("train", train), ("dev", dev)):
        keyed = lambda prompt: (lambda q: dict(q, key=stepsolve.request_key(runner.weights_id, q)))(  # noqa: E731
            infer.req("solver", prompt, 64))
        requests = list({q["key"]: q for q in (keyed(r["prompt"]) for r in rows)}.values())
        by_key = {rec["key"]: rec for rec in runner.generate(requests)}
        for r in rows:
            rec = by_key[keyed(r["prompt"])["key"]]
            value = U.read_value(rec["text"])
            r.update(value=value, em=any(normalize_answer(value or "") == normalize_answer(g) for g in r["gold"]),
                     f1=max(f1(value or "", g) for g in r["gold"]))
        report[name] = summary(rows)
        examples[name] = [{k: r[k] for k in ("id", "k", "n", "gold", "value", "em")} for r in rows]
        print(name, {k: (round(v["exact_match"], 3), round(v["f1"], 3), v["n"]) for k, v in report[name].items()
                     if k != "by_hop"})
    write_json(args.output, {**report, "rows": examples})


if __name__ == "__main__":
    main()
