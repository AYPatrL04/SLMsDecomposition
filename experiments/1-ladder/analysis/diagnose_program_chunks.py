"""Diagnose where text chunks (L1, L0) and program chunks (L1p, L0p) fail on one scored panel.

Usage:
    python experiments/1-ladder/analysis/diagnose_program_chunks.py <run-folder> <references.json.gz>
    e.g. python experiments/1-ladder/analysis/diagnose_program_chunks.py \
             runs/a6000/p5-confirm-s17-1/out/s17-d16 data/ladder/D16-confirm.references.json.gz

It prints three tables (source of REPORT.md, Section 7.5):
1. Wrong answers split by source: the merge (both amounts right), a wrong amount, or a missing amount
   (a chunk program that did not run, so no value was carried on).
2. Per-chunk failures by position (first, middle, last chunk of a chain), with the failure kinds of
   program chunks: no carry line, sign flipped, statement ID used as an amount, and so on. Chunks
   that received a wrong carry are skipped, so every error counted is the chunk's own.
3. Missing amounts re-executed with the carried amount pre-bound in the interpreter: how many of the
   programs then give the right value.

Operands are matched to reference people by the names in each pipeline's plan, because the plan's
order need not follow the reference order. Exploratory: not part of the frozen P5 analysis.
"""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from slm_decomposition import programs  # noqa: E402

SIZE = 4  # updates per chunk, as in the ladder settings
CONDITIONS = ("L1", "L1p", "L0", "L0p", "L1m")
LINE = re.compile(r"^\s*(\w+)\s*=\s*(.+?)\s*#\s*S(\d+)\s*$")
BINARY = re.compile(r"^(\w+)\s*([+-])\s*(\d+)$")


def spans(depth):
    return [(m * SIZE, min((m + 1) * SIZE, depth)) for m in range((depth + SIZE - 1) // SIZE)]


def matched(record, reference):
    """(operand, reference child) pairs, matched by the plan's names."""
    by_name = {child["name"].lower(): child for child in reference["children"]}
    names = re.findall(r"Q\d: (.+?) \|", record["plan"])
    return [(o, by_name.get(n.lower())) for o, n in zip(record["operands"], names)]


def answer_sources(outputs, references, condition):
    counts = Counter()
    for question in outputs:
        reference, record = references[question["id"]], question[condition]
        pairs = matched(record, reference)
        right = record["answer"] == reference["answer"]
        if any(child is None for _, child in pairs):
            source = "plan does not name both people"
        elif any(o["endpoint"] is None for o, _ in pairs):
            source = "an amount missing"
        elif any(o["endpoint"] != child["value"] for o, child in pairs):
            source = "an amount wrong"
        else:
            source = "both amounts right"
        counts[(source, right)] += 1
    return counts


def program_failure(text, child, m, carry_in):
    """Kinds of error in one chunk program, or None if it gives the right value."""
    values, path = child["values"], child["path"]
    start, end = spans(len(path) - 1)[m]
    rendered = programs.render(text, child["holders"][end], child["unit"])
    if rendered is not None and int(rendered.rsplit("=", 1)[1].split()[0]) == values[end]:
        return None
    kinds = set()
    if re.search(r"\bR\d+\b", text):
        kinds.add("original ID written as a token")
    parsed = [LINE.match(line) for line in text.splitlines() if line.strip()]
    constants = [p for p in parsed if p and re.fullmatch(r"-?\d+", p.group(2))]
    if m and not constants:
        kinds.add("no carry line")
    elif m and int(constants[0].group(2)) != carry_in:
        kinds.add("carry line has the wrong value")
    for p in parsed:
        binary = p and BINARY.match(p.group(2))
        if not binary:
            continue
        n = int(p.group(3))
        index = start + n - 1 if m else n - 1
        if n < 2 or not 1 <= index <= end:
            continue
        delta = values[index] - values[index - 1]
        written = int(binary.group(3)) * (1 if binary.group(2) == "+" else -1)
        if written == -delta:
            kinds.add("sign flipped")
        elif written != delta:
            kinds.add("statement ID used as amount" if abs(written) in path else "other amount")
    holders = {programs.variable(h) for h in child["holders"][start:end + 1]}
    if any(p and p.group(1) not in holders for p in parsed):
        kinds.add("wrong or misspelt name")
    status = "did not run" if rendered is None else "wrong value"
    return status, sorted(kinds) or ["unclassified"]


def chunk_failures(outputs, references, condition):
    """Own errors per chunk position; chunks with a wrong carry coming in are skipped."""
    per_position, kinds, lost = defaultdict(Counter), defaultdict(Counter), Counter()
    for question in outputs:
        for o, child in matched(question[condition], references[question["id"]]):
            if child is None:
                continue
            chunk_spans = spans(len(child["path"]) - 1)
            gold = [child["values"][end] for _, end in chunk_spans]
            for m in range(len(o["carries"])):
                carry_in = o["carries"][m - 1] if m else None
                if m and carry_in != gold[m - 1]:
                    break
                position = "first" if m == 0 else ("last" if m == len(chunk_spans) - 1 else "middle")
                if o.get("programs"):
                    failure = program_failure(o["programs"][m], child, m, carry_in)
                    status = "correct" if failure is None else failure[0]
                    for kind in (failure or (None, []))[1]:
                        kinds[status][kind] += 1
                else:
                    replaced = [e for e in o["events"] if e.get("chunk") == m and "replaced" in e]
                    first_value = replaced[0]["replaced"][0] if replaced else o["carries"][m]
                    status = "correct" if first_value == gold[m] else "wrong value"
                per_position[position][status] += 1
                if status != "correct" and o["carries"][m] != gold[m]:
                    lost[position] += 1
    return per_position, kinds, lost


def rebound(outputs, references, condition):
    """Re-run programs that did not run, with the carried amount pre-bound."""
    counts = Counter()
    for question in outputs:
        for o, child in matched(question[condition], references[question["id"]]):
            if child is None or o["endpoint"] is not None or not o.get("programs"):
                continue
            m = len(o["carries"]) - 1
            if m == 0:
                counts["first chunk (no carried amount)"] += 1
                continue
            end = spans(len(child["path"]) - 1)[m][1]
            bindings = {programs.variable(child["holders"][m * SIZE]): o["carries"][m - 1]}
            rendered = programs.render(o["programs"][m], child["holders"][end], child["unit"], bindings)
            if rendered is None:
                counts["still does not run"] += 1
            elif int(rendered.rsplit("=", 1)[1].split()[0]) == child["values"][end]:
                counts["right value once the carry is bound"] += 1
            else:
                counts["runs, but wrong value"] += 1
    return counts


def main(run, references_path):
    outputs = json.loads((Path(run) / "outputs.json").read_text())
    references = json.load(gzip.open(references_path))
    present = [c for c in CONDITIONS if c in outputs[0]]

    print("1. Wrong answers by source")
    for condition in present:
        counts = answer_sources(outputs, references, condition)
        wrong = {source: n for (source, right), n in sorted(counts.items()) if not right}
        print(f"  {condition:4s} wrong {sum(wrong.values()):3d}: {wrong}")

    print("\n2. Own errors per chunk (chunks with a wrong incoming carry skipped)")
    for condition in present:
        if condition == "L1m":
            continue
        per_position, kinds, lost = chunk_failures(outputs, references, condition)
        print(f"  {condition}")
        for position in ("first", "middle", "last"):
            c = per_position[position]
            n = sum(c.values())
            if n:
                print(f"    {position:6s} {n:5d} chunks: wrong value {c['wrong value']:3d}, "
                      f"did not run {c['did not run']:3d} ({100 * (n - c['correct']) / n:.1f}%); "
                      f"amounts lost {lost[position]}")
        for status, kind_counts in kinds.items():
            print(f"    {status}: {dict(kind_counts.most_common())}")

    print("\n3. Missing amounts re-run with the carried amount pre-bound")
    for condition in present:
        counts = rebound(outputs, references, condition)
        if counts:
            print(f"  {condition}: {dict(counts)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
