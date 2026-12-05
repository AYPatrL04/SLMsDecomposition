"""Audit MathGAP translations by wording: which constructions each translator gets wrong.

For every evaluated run, each translated sentence of the loose-wording panels (F1, F2) is compared
with its gold canonical facts (signed, order-insensitive). Accuracy is reported per construction
and tag, along with the question rewrite for the held-out "short of" question form. The run also
counts how many wrong passages would have no on-path error left if only "would need N more to
match Y" were translated correctly.

    python experiments/10-unified/analysis/e2_wording_audit.py \
        --run u1=runs/a6000/e2-capacity-eval-1/out/u1 ... --output experiments/10-unified/results/e2_wording_audit.json
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from slm_decomposition import fuzzy, unified
from slm_decomposition.common import read_json, write_json

GROUPS = ("to_match", "lacks", "pronoun", "implicit_unit", "two_facts")
EXTRA = ("collect_before", "take_for", "only_with_extra")  # E2-d's held-out frames (slm_decomposition.polarity)


def facts(text):
    if text.strip().casefold() in ("none", "none."):
        return []
    out = []
    for value in text.splitlines():
        if not value.strip():
            continue
        line = unified.parse_line(value)
        if line.kind == "quantity":
            out.append(line.data)
        elif line.kind == "action":
            out.append(fuzzy.parse_fact(line.data.canonical()))
        else:
            out.append((line.kind, value))
    return out


def load_references(stem, references, directories):
    if stem not in references:
        path = next(d / f"{stem}.references.json.gz" for d in directories if (d / f"{stem}.references.json.gz").exists())
        references[stem] = read_json(path)
    return references[stem]


def audit(folder, references, directories=(Path("data/phase2"),)):
    rows = [row for row in read_json(folder / "outputs.json") if row["task"] == "quantity"]
    accuracy, sentences, cases = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        _, stem, case_id = row["id"].split("/", 2)
        tier = stem.split("-")[1]
        ref = load_references(stem, references, directories)[case_id]
        sent = ref["sentences"]
        correct = row["answer"] == ref["answer"]
        accuracy[tier]["n"] += 1
        accuracy[tier]["correct"] += correct
        if tier.startswith("F0"):
            continue
        wrong_on_path = Counter()
        for event in row["events"]:
            source = event.get("source")
            if event.get("boundary") != "translation" or source is None or source >= len(sent):
                continue
            sentence = sent[source]
            try:
                ok = Counter(facts(event["text"])) == Counter(fuzzy.parse_fact(g) for g in sentence["gold"])
            except Exception:
                ok = False
            keys = {sentence["construction"]} | set(sentence["tags"])
            if not (set(GROUPS) | set(EXTRA)) & keys:
                keys.add("other")
            for key in keys:
                sentences[key]["n"] += 1
                sentences[key]["correct"] += ok
            if not ok and event.get("on_path"):
                wrong_on_path[sentence["construction"]] += 1
        question = ((row.get("graph") or {}).get("question") or "").strip()
        question_ok = question == ref["question_gold"]["gold"].strip()
        if ref["question_gold"]["construction"] == "q_short":
            sentences["q_short"]["n"] += 1
            sentences["q_short"]["correct"] += question_ok
        c = cases[tier]
        c["n"] += 1
        c["correct"] += correct
        c["clean"] += not wrong_on_path and question_ok
        c["only_to_match"] += bool(wrong_on_path) and set(wrong_on_path) == {"to_match"} and question_ok
        c["with_to_match_error"] += wrong_on_path["to_match"] > 0
        c["graph_error"] += row.get("error") is not None
    return {"accuracy": {t: v["correct"] / v["n"] for t, v in sorted(accuracy.items())},
            "sentence_accuracy": {k: {"n": v["n"], "accuracy": v["correct"] / v["n"]}
                                  for k, v in sorted(sentences.items())},
            "passages": {t: dict(v) for t, v in sorted(cases.items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="label=folder with outputs.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, action="append", default=[],
                        help="Extra folders with <stem>.references.json.gz (searched after data/phase2)")
    args = parser.parse_args()
    references = {}
    result = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        result[label] = audit(Path(path), references, [Path("data/phase2"), *args.references])
        a, s = result[label]["accuracy"], result[label]["sentence_accuracy"]
        print(f"{label:28} " + "  ".join(f"{t} {100 * v:5.1f}" for t, v in a.items() if t != "F0") + "  "
              + "  ".join(f"{k} {100 * s[k]['accuracy']:.0f}%" for k in (*GROUPS, *EXTRA, "q_short", "other") if k in s))
    write_json(args.output, result)
