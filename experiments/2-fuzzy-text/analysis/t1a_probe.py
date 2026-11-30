"""T1a base-model probe: polarity on "X would need N more to match Y", with and without the adapter.

Conditions per size: base model zero-shot, base model with 8 worked examples (run t1a-base-probe-1),
and the adapter A3 (the same items, taken from the sentence test of run t1a-sweep-1).

Two scores per item:
- strict: the translation equals the gold canonical statements (the T1a sentence score);
- polarity, for the comparison the item is about (for "to match" items, the "would need N" clause):
  among the output lines that parse, find those naming the same two people with the same amount.
  right = one points the gold way and none the other; flipped = the reverse; both; missing = none
  (the model did not produce that comparison in canonical form). Extra lines (for example the
  context sentences translated again) do not count against polarity.

Usage: python experiments/2-fuzzy-text/analysis/t1a_probe.py
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from slm_decomposition import fuzzy  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402
from slm_decomposition.source_check import parse_fact  # noqa: E402

SIZES = ("0.8b", "2b", "4b")
RUNS = ROOT / "runs" / "a6000"
WORDS = {fuzzy.number_words(n): n for n in range(0, 200)}


def key(fact):
    """Orientation-free (name, name, signed amount), ignoring the unit."""
    a, b = sorted((fact.subject, fact.other))
    return a, b, fact.amount if a == fact.subject else -fact.amount


def target(row, gold):
    """The gold comparison the item is about."""
    facts = [parse_fact(g) for g in gold]
    relations = [f for f in facts if f is not None and f.other is not None]
    if "to match" in row["sentence"]:
        found = re.search(r"would need (\S+) more", row["sentence"])
        n = int(found.group(1)) if found.group(1).isdigit() else WORDS[found.group(1)]
        relations = [f for f in relations if abs(f.amount) == n and f.amount < 0] or relations
    return relations[0] if relations else None


def polarity(text, gold_fact):
    want = key(gold_fact)
    flipped = (want[0], want[1], -want[2])
    seen = set()
    for line in text.splitlines():
        fact = parse_fact(line.strip()) if line.strip() else None
        if fact is not None and fact.other is not None:
            seen.add(key(fact))
    right, wrong = want in seen, flipped in seen
    return "both" if right and wrong else "right" if right else "flipped" if wrong else "missing"


def outputs(path, ids):
    return {row["id"]: row["text"] for row in read_json(path) if row["id"] in ids}


def main():
    probe = read_json(ROOT / "data" / "probes" / "to-match.inputs.json.gz")
    references = read_json(ROOT / "data" / "phase2" / "sentences.references.json.gz")
    ids = {row["id"] for row in probe}
    groups = {"to match": [r for r in probe if "to match" in r["sentence"]],
              "control, trained": [r for r in probe if "to match" not in r["sentence"]
                                   and references[r["id"]]["construction"] not in fuzzy.HELD_OUT],
              "control, held out": [r for r in probe if "to match" not in r["sentence"]
                                    and references[r["id"]]["construction"] in fuzzy.HELD_OUT]}
    print(f"Items: " + ", ".join(f"{g} {len(rows)}" for g, rows in groups.items()))
    print(f"\n{'size':5s} {'condition':10s} {'group':18s} {'strict':>7s} {'right':>7s} {'flipped':>8s} {'both':>5s} {'missing':>8s}")
    for size in SIZES:
        conditions = {"adapter": RUNS / "t1a-sweep-1" / "out" / size / "sentences" / "outputs.json"}
        for shots in (0, 8):
            conditions[f"base {shots}-shot"] = RUNS / "t1a-base-probe-1" / "out" / size / f"base-{shots}shot" / "outputs.json"
        for name, path in conditions.items():
            if not path.exists():
                print(f"{size:5s} {name:10s} (not run yet: {path.relative_to(ROOT)})")
                continue
            texts = outputs(path, ids)
            for group, rows in groups.items():
                strict = sum(fuzzy.sentence_correct(texts[r["id"]], references[r["id"]]["gold"]) for r in rows)
                marks = Counter(polarity(texts[r["id"]], target(r, references[r["id"]]["gold"])) for r in rows)
                n = len(rows)
                print(f"{size:5s} {name:10s} {group:18s} {strict / n * 100:6.1f}% {marks['right'] / n * 100:6.1f}%"
                      f" {marks['flipped'] / n * 100:7.1f}% {marks['both'] / n * 100:4.1f}% {marks['missing'] / n * 100:7.1f}%")
        print()
    checkpoints(probe, references, groups, ids)


def checkpoints(probe, references, groups, ids):
    """4B adapter during training (run t1a-4b-checkpoints-1); update 0 is the base model, zero-shot."""
    run = RUNS / "t1a-4b-checkpoints-1" / "out"
    if not run.exists():
        return
    history = read_json(run / "a3-4b" / "adapter-receipt.json")["history"]
    paths = {0: RUNS / "t1a-base-probe-1" / "out" / "4b" / "base-0shot" / "outputs.json"}
    for folder in sorted((run / "probe").iterdir()):
        update = len(history) if folder.name == "update-final" else int(folder.name.split("-")[1])
        paths[update] = folder / "outputs.json"
    print("4B during training (zero-shot prompt; update 0 = base model). 'to match': right / flipped / missing;"
          " controls: strict")
    print(f"{'update':>6s} {'loss':>7s} {'right':>7s} {'flipped':>8s} {'missing':>8s} {'trained':>8s} {'held out':>9s}")
    for update in sorted(paths):
        texts = outputs(paths[update], ids)
        window = [h["loss"] for h in history[max(0, update - 3):update]]
        loss = f"{sum(window) / len(window):7.4f}" if window else "      -"
        marks = Counter(polarity(texts[r["id"]], target(r, references[r["id"]]["gold"])) for r in groups["to match"])
        n = len(groups["to match"])
        strict = {g: sum(fuzzy.sentence_correct(texts[r["id"]], references[r["id"]]["gold"]) for r in groups[g])
                  / len(groups[g]) for g in ("control, trained", "control, held out")}
        print(f"{update:6d} {loss} {marks['right'] / n * 100:6.1f}% {marks['flipped'] / n * 100:7.1f}%"
              f" {(marks['missing'] + marks['both']) / n * 100:7.1f}% {strict['control, trained'] * 100:7.1f}%"
              f" {strict['control, held out'] * 100:8.1f}%")
    earlier = outputs(RUNS / "t1a-sweep-1" / "out" / "4b" / "sentences" / "outputs.json", ids)
    final = outputs(paths[len(history)], ids)
    same = sum(earlier[i] == final[i] for i in ids)
    print(f"Final adapter vs the t1a-sweep-1 4B adapter: identical outputs on {same}/{len(ids)} items")


if __name__ == "__main__":
    main()
