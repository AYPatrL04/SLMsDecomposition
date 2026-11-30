"""Why text chunks (L1) and program chunks (L1p) lose different questions on one panel.

Usage:
    python experiments/1-ladder/analysis/diagnose_text_vs_program.py <text-run> <program-run> <inputs.json.gz> <references.json.gz>
    e.g. python experiments/1-ladder/analysis/diagnose_text_vs_program.py \
             runs/a6000/p5x-l1d16-fix-1/out/s3-d16 runs/a6000/p5x-l1p-fix-1/out/s3-d16 \
             data/ladder/D16-confirm.inputs.json.gz data/ladder/D16-confirm.references.json.gz

It prints three tables (source of REPORT.md, Section 7.7, "Why seed 3's program chunks lead at D16"):
1. Wrong answers of each condition by source: the first chunk's amount wrong, a later chunk's amount
   wrong or missing, or the merge wrong although both amounts are right.
2. Each chunk's own failures: only chunks that received the right carry are counted, so an error passed
   on from an earlier chunk is not counted again.
3. How wrong first text chunks went wrong: which local statements they cite. A first chunk must cite
   S1-S5 (the stated amount and four comparisons); "[4, 5]" means it started from S4.

Exploratory: not part of the frozen P5 analysis.
"""

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from diagnose_merge_feedback import chunk_texts  # noqa: E402
from slm_decomposition import ladder_roles as roles, prompts  # noqa: E402

SIZE = 4  # updates per chunk, as in the ladder settings
PROGRAM_LINE = re.compile(r"^\s*\w+\s*=.*#\s*S(\d+)", re.M)


def load(run, condition):
    generations = {}
    for line in open(Path(run) / "generations.jsonl"):
        g = json.loads(line)
        generations[g["id"]] = g
    outputs = {q["id"]: q[condition] for q in json.loads((Path(run) / "outputs.json").read_text())}
    return outputs, generations


def operands(record, reference):
    """(operand, reference child, route with holders) for each person the plan names."""
    children = {child["name"].lower(): child for child in reference["children"]}
    for operand, (owner, _), route in zip(record["operands"], prompts.plan_slots(record["plan"]), record["routes"]):
        child = children.get((owner or "").lower())
        yield operand, child, (dict(route, holders=child["holders"]) if child and route["path"] else None)


def answer_source(record, reference):
    found = list(operands(record, reference))
    if any(child is None or route is None for _, child, route in found):
        return "plan or route missing"
    if all(o["endpoint"] == child["value"] for o, child, _ in found):
        return "merge wrong, both amounts right"
    if any(o["carries"] and o["carries"][0] != child["values"][SIZE] for o, child, _ in found):
        return "first chunk wrong"
    return "later chunk wrong or missing"


def chunk_failures(record, reference, generations, program, counts, shapes):
    for operand, child, route in operands(record, reference):
        if route is None:
            continue
        texts = operand["programs"] if program else chunk_texts(record, generations, child, route, SIZE)
        carries = operand["carries"]
        for m in range(len(roles.chunk_spans(len(route["path"]) - 1, SIZE))):
            if m > 0 and not (m - 1 < len(carries) and carries[m - 1] == child["values"][SIZE * m]):
                break  # a wrong or missing carry came in: later errors are not this chunk's own
            position = "first chunk" if m == 0 else "later chunks"
            counts[(position, "chunks")] += 1
            value = carries[m] if m < len(carries) else None
            if value is None:
                counts[(position, "no amount")] += 1
            elif value != child["values"][SIZE * (m + 1)]:
                counts[(position, "wrong amount")] += 1
                if m == 0 and not program:
                    shapes[str([int(j) for j in roles.prompts_cited(texts[0])])] += 1


def main(text_run, program_run, inputs_path, references_path):
    references = json.load(gzip.open(references_path))
    del inputs_path  # accepted for symmetry with the other scripts; the outputs carry everything needed
    results = {}
    for name, run, condition in (("text (L1)", text_run, "L1"), ("program (L1p)", program_run, "L1p")):
        outputs, generations = load(run, condition)
        sources, counts, shapes = Counter(), Counter(), Counter()
        for qid, record in outputs.items():
            reference = references[qid]
            if record["answer"] != reference["answer"]:
                sources[answer_source(record, reference)] += 1
            chunk_failures(record, reference, generations, condition == "L1p", counts, shapes)
        results[name] = (outputs, sources, counts, shapes)

    (text, text_sources, _, shapes), (program, program_sources, _, _) = results["text (L1)"], results["program (L1p)"]
    pairs = Counter((text[q]["answer"] == references[q]["answer"], program[q]["answer"] == references[q]["answer"])
                    for q in text)
    print(f"Questions: {len(text)}; text right only {pairs[(True, False)]}, program right only {pairs[(False, True)]}")
    print("1. Wrong answers by source:")
    for key in ("first chunk wrong", "later chunk wrong or missing", "merge wrong, both amounts right",
                "plan or route missing"):
        print(f"     {key}: text {text_sources[key]}, program {program_sources[key]}")
    print(f"     total: text {sum(text_sources.values())}, program {sum(program_sources.values())}")
    print("2. Each chunk's own failures (right carry in):")
    for name, (_, _, counts, _) in results.items():
        print(f"     {name}:", {f"{p} {k}": v for (p, k), v in sorted(counts.items())})
    print("3. Wrong first text chunks by the local statements they cite:", dict(shapes.most_common()))


if __name__ == "__main__":
    main(*sys.argv[1:5])
