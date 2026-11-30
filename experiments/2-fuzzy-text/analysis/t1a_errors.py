"""T1a error breakdown: sentence-test strata, the "to match" construction, and the passage prediction.

Usage: python experiments/2-fuzzy-text/analysis/t1a_errors.py [runs/a6000/t1a-sweep-1/out]
"""
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "phase2"
SIZES = ("0.8b", "2b", "4b")
PANELS = [(d, t) for d in ("d8", "d16", "d32") for t in ("f0", "f1", "f2")]


def load(path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as handle:
        return json.load(handle)


def inverted(text):
    """The held-out construction whose surface word ("more") is the opposite of its meaning."""
    return "to match" in text


def sentence_strata(base):
    print("Sentence test: strata below 99.5% at any size (accuracy %, error counts)")
    tables = {size: load(base / size / "sentences" / "scores.json") for size in SIZES}
    for size, s in tables.items():
        tiers = {t: round(v["accuracy"] * 100, 2) for t, v in s["tiers"].items()}
        print(f"  {size:4s} tiers {tiers}  errors {dict(Counter(i['error'] for i in s['items'] if not i['correct']))}")
    names = sorted(tables["4b"]["strata"], key=lambda k: min(t["strata"][k]["accuracy"] for t in tables.values()))
    for name in names:
        rows = [tables[size]["strata"][name] for size in SIZES]
        if min(r["accuracy"] for r in rows) >= 0.995:
            continue
        cells = "  ".join(f"{size}:{r['accuracy'] * 100:5.1f} {({e: c for e, c in r['errors'].items() if e != 'correct'})}"
                          for size, r in zip(SIZES, rows))
        print(f"  {name:20s} {cells}")


def inverted_by_unit(base):
    references = load(DATA / "sentences.references.json.gz")
    inputs = {row["id"]: row for row in load(DATA / "sentences.inputs.json.gz")}
    print("\n'X would need N more to match Y' (gold: X has N fewer): accuracy by unit, worst and best")
    for size in SIZES:
        items = {row["id"]: row for row in load(base / size / "sentences" / "scores.json")["items"]}
        units = defaultdict(list)
        for key, ref in references.items():
            if inverted(inputs[key]["sentence"]) and ref["gold"]:
                found = re.search(r"has \d+ (.+?) (fewer|more)", ref["gold"][0])
                if found:
                    units[found.group(1)].append(items[key]["correct"])
        everything = [ok for oks in units.values() for ok in oks]
        ranked = sorted((sum(v) / len(v), u) for u, v in units.items() if len(v) >= 4)
        low = ", ".join(f"{u} {a * 100:.0f}" for a, u in ranked[:3])
        high = ", ".join(f"{u} {a * 100:.0f}" for a, u in ranked[-3:])
        print(f"  {size:4s} overall {sum(everything) / len(everything) * 100:5.1f}%  worst: {low}  best: {high}")


def passages(base):
    print("\nPassages: observed vs the sentence-test product (mean over passages of the product of stratum accuracies)")
    print("  size  panel    obs   pred  [95% band]     fail  only-'to match'  obs if 'to match' were right")
    for size in SIZES:
        accuracy = {k: v["accuracy"] for k, v in load(base / size / "sentences" / "scores.json")["strata"].items()}
        clusters, others = [], Counter()
        for d, t in PANELS:
            scored = load(base / size / f"{d}-{t}" / "scores.json")["passages"]
            references = load(DATA / f"{d.upper()}-{t.upper()}-dev.references.json.gz")
            probabilities, only = [], 0
            for p in scored:
                texts = [s["text"] for s in references[p["id"]]["sentences"]]
                probabilities.append(math.prod(accuracy[s] for s in p["strata"]) * accuracy[p["question_stratum"]])
                wrong = [x for ok, x in zip(p["sentence_correct"], texts) if not ok]
                if not p["correct"] and wrong and p["question_correct"] and all(map(inverted, wrong)):
                    only += 1
                marks = [ok for ok, x in zip(p["sentence_correct"], texts) if inverted(x)]
                if len(marks) >= 2:
                    clusters.append(marks)
                others.update(s for ok, x, s in zip(p["sentence_correct"], texts, p["strata"])
                              if not ok and not inverted(x))
            n = len(scored)
            observed = sum(p["correct"] for p in scored) / n
            predicted = sum(probabilities) / n
            half = 1.96 * math.sqrt(sum(q * (1 - q) for q in probabilities)) / n
            fails = sum(not p["correct"] for p in scored)
            print(f"  {size:4s}  {d}-{t}  {observed * 100:5.1f}  {predicted * 100:5.1f}  "
                  f"[{(predicted - half) * 100:5.1f},{(predicted + half) * 100:5.1f}]  {fails:4d}  {only:4d}"
                  f"             {(observed + only / n) * 100:5.1f}")
        q = sum(map(sum, clusters)) / sum(map(len, clusters))
        print(f"        'to match' within passages (>=2 each, n={len(clusters)}): all right {sum(map(all, clusters))}"
              f" vs {sum(q ** len(m) for m in clusters):.1f} if independent; all wrong"
              f" {sum(not any(m) for m in clusters)} vs {sum((1 - q) ** len(m) for m in clusters):.1f}")
        print(f"        other sentence errors in panels: {others.most_common(6)}")


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "a6000" / "t1a-sweep-1" / "out"
    sentence_strata(base)
    inverted_by_unit(base)
    passages(base)


if __name__ == "__main__":
    main()
