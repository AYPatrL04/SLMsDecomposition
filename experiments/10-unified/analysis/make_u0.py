"""Plan Section 46, U0: every task's gold data in the one intermediate representation (IR), built into a graph by
the one graph builder and executed by code (reading hops from the gold hop answers). Reports, per task, how often
the gold IR reproduces the gold answer, and writes example graphs for the visualiser.

    python experiments/10-unified/analysis/make_u0.py --output experiments/10-unified/results/u0.json \
        --examples runs/local/u0-examples.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from slm_decomposition import unified as U
from slm_decomposition import xtasks
from slm_decomposition.common import read_json
from slm_decomposition.fuzzy import segment

ROOT = Path(__file__).resolve().parents[3]


def mathgap():
    for d in ("D8", "D16", "D32"):
        for t in ("F0", "F1", "F2"):
            for pid, ref in read_json(ROOT / f"data/phase2/{d}-{t}-dev.references.json.gz").items():
                texts = ["\n".join(s["gold"]) or "None" for s in ref["sentences"]]
                yield f"{d}-{t}/{pid}", "quantity", texts, ref["question_gold"]["gold"], ref["answer"], None


def clutrr():
    refs = read_json(ROOT / "data/clutrr/dev.references.json.gz")
    for row in read_json(ROOT / "data/clutrr/dev.inputs.json.gz"):
        ref = refs[row["id"]]
        _, gold = xtasks.clutrr_gold(row["document"], ref)
        question = re.match(r"^(How is .+? related to .+?\?)", row["question"]).group(1)
        yield row["id"], "kinship", ["\n".join(g) or "None" for g in gold], question, ref["answer"], None


def proofwriter():
    refs = read_json(ROOT / "data/proofwriter/dev.references.json.gz")
    for row in read_json(ROOT / "data/proofwriter/dev.inputs.json.gz"):
        ref = refs[row["id"]]
        texts = ["\n".join(g) or "None" for g in ref["gold"]]
        for q in row["questions"]:
            m = re.match(r"^([A-Z][a-z]+) is (not )?([a-z]+)\.$", q["question"])
            question = f"Is {m.group(1)} {m.group(2) or ''}{m.group(3)}?"
            yield f"{row['id']}/{q['id']}", "rules", texts, question, ref["answers"][q["id"]], None


def musique():
    refs = read_json(ROOT / "data/musique-d0/dev500.references.json.gz")
    for row in read_json(ROOT / "data/musique-d0/dev500.inputs.json.gz"):
        ref = refs[row["id"]]
        lines = [U.hop_line(k, h) for k, h in enumerate(row["decomposition"], 1)]
        oracle = {f"#{k}": h["answer"] for k, h in enumerate(ref["hops"], 1)}
        yield row["id"], "hops", ["\n".join(lines)], f"Answer: #{len(lines)}", ref, oracle


def medcalc():
    refs = read_json(ROOT / "data/medcalc/dev.references.json.gz")
    for row in read_json(ROOT / "data/medcalc/dev.inputs.json.gz"):
        ref = refs[row["id"]]
        lines = [f"Parameter: {k} = {json.dumps(v)}" for k, v in ref["entities"].items()]
        yield row["id"], "calculator", ["\n".join(lines) or "None"], f"Compute: {row['calculator_id']}", ref, None


def correct(task, got, gold):
    if task == "hops":
        return got is not None and got.casefold() in {a.casefold() for a in [gold["answer"], *gold["aliases"]]}
    if task == "calculator":
        return got is not None and xtasks.in_range(got, gold)
    return got == gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    result, examples = {}, {}
    for name, items in (("MathGAP", mathgap), ("CLUTRR", clutrr), ("ProofWriter", proofwriter),
                        ("MuSiQue", musique), ("MedCalc", medcalc)):
        counts, kinds, ops, misses = Counter(), Counter(), Counter(), []
        for item_id, task, texts, question, gold, oracle in items():
            lines = U.parse(texts)
            kinds.update(l.kind for l in lines)
            g = U.build(task, lines, question)
            answer, values = U.execute(g, (lambda s, v, o=oracle: o.get(s["id"])) if oracle else None)
            ok = correct(task, answer, gold)
            counts["n"] += 1
            counts["reproduced"] += ok
            counts[f"error:{g.error}"] += bool(g.error)
            ops.update(s["op"] for s in g.steps)
            if not ok and len(misses) < 5:
                misses.append({"id": item_id, "error": g.error, "answer": str(answer),
                               "gold": str(gold if not isinstance(gold, dict) else gold.get("answer"))})
            if name not in examples and ok and (3 <= len(g.steps) <= 20 or task == "calculator") \
                    and (task != "rules" or any(s["op"] == "apply_rule" for s in g.steps)):
                examples[name] = U.to_json(g, values)
        result[name] = {"items": counts["n"], "reproduced": counts["reproduced"],
                        "share": counts["reproduced"] / counts["n"],
                        "errors": {k[6:]: v for k, v in counts.items() if k.startswith("error:") and v},
                        "line_kinds": dict(kinds), "step_ops": dict(ops), "misses": misses}
        print(f"{name}: {counts['reproduced']} / {counts['n']} reproduced", dict(kinds), result[name]["errors"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    if args.examples:
        args.examples.write_text(json.dumps(examples, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
