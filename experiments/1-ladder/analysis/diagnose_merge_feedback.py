"""Why the neural merger fails when both amounts are right: dropped chunk lines and misleading source checks.

Usage:
    python experiments/1-ladder/analysis/diagnose_merge_feedback.py <run-folder> <inputs.json.gz> <references.json.gz> [condition]
    e.g. python experiments/1-ladder/analysis/diagnose_merge_feedback.py \
             runs/a6000/p5-confirm-s3-1/out/s3-d8 \
             data/ladder/D8-confirm.inputs.json.gz data/ladder/D8-confirm.references.json.gz

Background (REPORT.md, Section 7.7). The first chunk's prompt lists "Original source IDs: S1=R6 S2=R2 ...".
Some adapters copy that note into their line labels ("S1=R6: Jackson = 19 knives"). Before the fix of
November 25, 2026, the trace assembler and the source check only read labels like "S1:", so the whole first
chunk was dropped from the trace the merger sees. The source check then reported the person as "not
established", and the compact_feedback merger (L1, L2 and Flat B4, whose single chunk has the same note)
re-solved the chain instead of comparing.

It prints, for one condition's records (L1 by default; any text-chunk condition works):
1. how many chunk outputs use the "S<n>=R<m>:" label;
2. merges where both amounts are right (useful only for conditions with a neural merger), split by whether the merger compared or re-solved the chain;
3. source-check flags against whether the amount was right, and whether the trace lost its first chunk,
   and the wrong answers in questions where a flagged trace lost its first chunk;
4. the same flags after re-assembling the trace from the logged chunk outputs with the label stripped,
   which is what the fixed code does. For program chunks (L1p, L0p) the programs are rendered again, first
   as before and then with '# R<n>' comments mapped to local IDs (the second fix, also November 25).

Section 4 rebuilds the old trace by deleting labelled lines (what the old parser did) and the fixed trace by
stripping the label, so it gives the same result with the code before or after the fix. Sections 2 and 3 read
the stored traces, so for runs made after the fix they show the fixed behaviour. Exploratory: not part of the
frozen P5 analysis.
"""

import gzip
import json
from collections import Counter
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from slm_decomposition import ladder_roles as roles, programs, prompts, source_check  # noqa: E402

SIZE = 4  # updates per chunk; conditions with chunks: false (B4) use one chunk per chain
LABEL = re.compile(r"^(\s*\[?S\d+)\s*=\s*R\d+(\]?\s*:)", re.M)
LABELLED_LINE = re.compile(r"^\s*\[?S\d+\s*=\s*R\d+\]?\s*:.*(?:\n|$)", re.M)


def passed(feedback):
    return feedback.startswith("Cited evidence supports")


def re_solved(merge):
    """The merger rewrote statement lines or several comparisons instead of one comparison."""
    return bool(re.match(r"\s*S\d+:", merge or "")) or (merge or "").count("Compare:") > 1


def chunk_texts(record, generations, child, route, size):
    """The logged chunk outputs of one operand, in chunk order (matched by each chunk's end holder)."""
    outputs = [generations[c]["text"] for c in record["calls"] if generations[c]["role"] in ("chunk", "chunk_retry")]
    texts = []
    for _, end in roles.chunk_spans(len(route["path"]) - 1, size):
        holder = re.escape(child["holders"][end])
        found = [t for t in outputs if re.search(rf"Value:\s*{holder}\s*=", t)]
        texts.append(found[-1] if found else "")
    return texts


def main(run, inputs_path, references_path, condition="L1"):
    whole = condition == "B4"  # Flat: chunks: false in configs/ladder.yaml
    run = Path(run)
    generations = {}
    for line in open(run / "generations.jsonl"):
        g = json.loads(line)
        generations[g["id"]] = g
    outputs = json.loads((run / "outputs.json").read_text())
    cases = {case["id"]: case for case in json.load(gzip.open(inputs_path))}
    references = json.load(gzip.open(references_path))

    labels, merges, flags, refixed, wrong = Counter(), Counter(), Counter(), Counter(), Counter()
    for question in outputs:
        record, reference, case = question[condition], references[question["id"]], cases[question["id"]]
        for c in record["calls"]:
            if generations[c]["role"] == "chunk":
                labels["chunks"] += 1
                labels["with S<n>=R<m> labels"] += bool(LABEL.search(generations[c]["text"]))
        children = {child["name"].lower(): child for child in reference["children"]}
        amounts_right, lost_chunk = True, False
        for operand, (owner, unit), route in zip(record["operands"], prompts.plan_slots(record["plan"]),
                                                 record["routes"]):
            child = children.get((owner or "").lower())
            if child is None or not route["path"]:
                amounts_right = False
                continue
            right = operand["endpoint"] == child["value"]
            amounts_right &= right
            feedback = source_check.inspect_work(case, operand["trace"], owner, unit)["feedback"]
            dropped = not re.search(rf"^S{route['path'][0]}:", operand["trace"], re.M)
            if not passed(feedback):
                lost_chunk |= dropped
                flags[("amount right" if right else "amount wrong",
                       "first chunk dropped" if dropped else "trace complete")] += 1
            size = max(len(route["path"]) - 1, 1) if whole else SIZE
            if operand.get("programs"):  # program chunks: the old and fixed rendering of '# R<n>' comments
                route = dict(route, holders=child["holders"])  # stored routes keep only the path
                holder = lambda m: roles.chunk_owner(route, size, m)
                old = [programs.render(t, holder(m), unit) or "Invalid program"
                       for m, t in enumerate(operand["programs"])]
                new = [programs.render(roles.local_comments(t, route, size, m), holder(m), unit) or "Invalid program"
                       for m, t in enumerate(operand["programs"])]
                if roles.assemble_trace(old, route, size) != operand["trace"]:
                    refixed["not reconstructed"] += 1
                    continue
                fixed = roles.assemble_trace(new, route, size)
            else:
                texts = chunk_texts(record, generations, child, route, size)
                if roles.assemble_trace([LABELLED_LINE.sub("", t) for t in texts], route, size) != operand["trace"]:
                    refixed["not reconstructed"] += 1
                    continue
                fixed = roles.assemble_trace([LABEL.sub(r"\1\2", t) for t in texts], route, size)
            after = source_check.inspect_work(case, fixed, owner, unit)["feedback"]
            refixed[("amount right" if right else "amount wrong",
                     "flag" if not passed(feedback) else "pass", "->", "flag" if not passed(after) else "pass")] += 1
        if record["answer"] != reference["answer"]:
            wrong["first chunk dropped and flagged" if lost_chunk else "other"] += 1
        if amounts_right:
            merges[("re-solved" if re_solved(record["merge"]) else "compared",
                    "right" if record["answer"] == reference["answer"] else "wrong")] += 1

    print(f"1. Chunk outputs: {labels['chunks']}, with S<n>=R<m> labels: {labels['with S<n>=R<m> labels']} "
          f"({100 * labels['with S<n>=R<m> labels'] / max(labels['chunks'], 1):.1f}%)")
    print(f"2. {condition} merges with both amounts right:", dict(sorted(merges.items())))
    print("3. Source-check flags:", dict(sorted(flags.items())))
    print(f"   {condition} wrong answers: {sum(wrong.values())}, by question:", dict(wrong))
    print("4. Flags before -> after stripping the label:")
    for key, n in sorted(refixed.items(), key=str):
        print(f"     {key}: {n}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
