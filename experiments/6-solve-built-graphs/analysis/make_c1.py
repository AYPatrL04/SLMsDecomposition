"""Plan Section 41, C1-dev: inputs for the step solver on graphs built by code from translated facts.

For every passage of the F0-F2 dev panels at D8, D16 and D32 (data/phase2), one step-solver input per source:
the gold facts (`gold`, the control: structure and values right, wording canonical) and the translations of
the trained T1a translators at 0.8B, 2B and 4B (`t1a-sweep-1`, greedy T0). The document is one canonical line
per fact in the question's unit, in sentence order, so the step solver's code finds each queried person's chain
from the facts exactly as it does on the ladder (`stepsolve.supplied_chains`). Facts in other units (F2's
distractors) are set aside by code, as the graph of the question's unit; a sentence translated as None adds no
line; a line that does not parse is dropped (the K1 check flags it). The question is the
translated one (gold: the gold question). Answers and graph labels stay out of the inputs.

    python experiments/6-solve-built-graphs/analysis/make_c1.py --output runs/local/c1-inputs
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from slm_decomposition.common import read_json
from slm_decomposition.fuzzy import segment
from slm_decomposition.source_check import parse_fact, query
from slm_decomposition.stepsolve import supplied_chains

SOURCES = ("gold", "0.8b", "2b", "4b")
DEPTHS = ("D8", "D16", "D32")
TIERS = ("F0", "F1", "F2")


def case_lines(texts, question):
    """(document lines, sentence index of each line, dropped counts). Code keeps the facts in the question's unit,
    as the graph of the question; lines that do not parse are dropped (K1 flags them) and other units set aside."""
    asked = query({"question": question})
    unit = asked[0] if asked else None
    lines, origin, dropped = [], [], Counter()
    for i, text in enumerate(texts):
        for line in (l.strip() for l in text.strip().splitlines()):
            if not line or line.rstrip(".").casefold() == "none":
                continue
            fact = parse_fact(line)
            if fact is None:
                dropped["unparsed"] += 1
            elif unit is not None and fact.unit != unit:
                dropped["other_unit"] += 1
            else:
                lines.append(line if line.endswith(".") else line + ".")
                origin.append(i)
    return lines, origin, dropped


def build(data, runs, output):
    stats = {}
    for depth in DEPTHS:
        for tier in TIERS:
            panel = f"{depth}-{tier}-dev"
            refs = read_json(data / f"{panel}.references.json.gz")
            publics = read_json(data / f"{panel}.inputs.json.gz")
            for source in SOURCES:
                if source == "gold":
                    outs = {p["id"]: {"sentences": ["\n".join(s["gold"]) or "None" for s in refs[p["id"]]["sentences"]],
                                      "question": refs[p["id"]]["question_gold"]["gold"]} for p in publics}
                else:
                    outs = {o["id"]: o["T0"] for o in read_json(runs / source / f"{depth.lower()}-{tier.lower()}" / "outputs.json")}
                cases, origins, count = [], {}, Counter()
                for p in publics:
                    out = outs[p["id"]]
                    if len(out["sentences"]) != len(segment(p["document"])):
                        raise ValueError(f"{panel} {source} {p['id']}: sentence alignment")
                    lines, origin, dropped = case_lines(out["sentences"], out["question"] or "")
                    count.update(dropped)
                    case = {"id": p["id"], "document": "\n".join(lines), "question": out["question"] or ""}
                    cases.append(case)
                    origins[p["id"]] = origin
                    count["structure" if supplied_chains(case) else "no_structure"] += 1
                folder = output / source
                folder.mkdir(parents=True, exist_ok=True)
                with gzip.open(folder / f"{panel}.inputs.json.gz", "wt") as f:
                    json.dump(cases, f)
                with gzip.open(folder / f"{panel}.origins.json.gz", "wt") as f:
                    json.dump(origins, f)
                stats[f"{source}/{panel}"] = dict(count, n=len(cases))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/phase2"))
    parser.add_argument("--runs", type=Path, default=Path("runs/a6000/t1a-sweep-1/out"))
    parser.add_argument("--output", type=Path, default=Path("runs/local/c1-inputs"))
    args = parser.parse_args()
    stats = build(args.data, args.runs, args.output)
    for key, value in stats.items():
        print(key, value)


if __name__ == "__main__":
    main()
