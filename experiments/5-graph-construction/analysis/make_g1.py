"""Plan Section 40.1, G1: the candidate texts to score, from T1a's translations (CPU; public inputs only).

For every sentence of the F1 and F2 dev panels where any of T1a's three translations (0.8B, 2B, 4B) contains a
comparison: each distinct translation, and for each of its comparison lines a copy with that line's direction
flipped (more <-> fewer). One unit file per panel: key -> {context, sentence, text}.

    python experiments/5-graph-construction/analysis/make_g1.py --runs runs/a6000/t1a-sweep-1/out --output runs/local/g1-units
"""
import argparse
import hashlib
from pathlib import Path
import sys

from slm_decomposition.common import read_json
from slm_decomposition.fuzzy import CONTEXT, read_translation, segment
from slm_decomposition.panels import write_gz

SIZES = ("0.8b", "2b", "4b")
PANELS = [f"{d}-{t}-dev" for d in ("D8", "D16", "D32") for t in ("F1", "F2")]


def lines_of(text):
    return [line.strip() for line in text.strip().splitlines() if line.strip()]


def flip_line(line):
    """The same comparison with its direction reversed; None for a line that is not a comparison."""
    for a, b in ((" more than ", " fewer than "), (" fewer than ", " more than "), (" less than ", " more than ")):
        if a in line:
            return line.replace(a, b, 1)
    return None


def candidates(text):
    """(canonical text, [flipped texts]) for a translation with at least one comparison, else None."""
    facts = read_translation(text)
    if not facts or not any(f.other for f in facts):
        return None
    lines = lines_of(text)
    flips = []
    for j, line in enumerate(lines):
        new = flip_line(line)
        if new is not None:
            flips.append("\n".join(lines[:j] + [new] + lines[j + 1:]))
    return "\n".join(lines), flips


def key(pid, i, text):
    return f"{pid}#{i}#{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/a6000/t1a-sweep-1/out"))
    parser.add_argument("--data", type=Path, default=Path("data/phase2"))
    parser.add_argument("--output", type=Path, default=Path("runs/local/g1-units"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    total = 0
    for panel in PANELS:
        depth, tier, _ = panel.split("-")
        outs = {s: {o["id"]: o["T0"] for o in read_json(args.runs / s / f"{depth.lower()}-{tier.lower()}" / "outputs.json")}
                for s in SIZES}
        units = {}
        for public in read_json(args.data / f"{panel}.inputs.json.gz"):
            texts = segment(public["document"])
            for i, sentence in enumerate(texts):
                for size in SIZES:
                    got = candidates(outs[size][public["id"]]["sentences"][i])
                    if got is None:
                        continue
                    for text in (got[0], *got[1]):
                        units[key(public["id"], i, text)] = {
                            "context": texts[max(0, i - CONTEXT):i], "sentence": sentence, "text": text}
        for row in units.values():
            if read_translation(row["text"]) is None:
                sys.exit(f"{panel}: a candidate does not parse: {row['text']!r}")
        write_gz(args.output / f"{panel}.json.gz", units)
        total += len(units)
        print(f"{panel}: {len(units)} candidates")
    print(f"total {total}")


if __name__ == "__main__":
    main()
