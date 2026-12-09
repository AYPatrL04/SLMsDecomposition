"""MuSiQue: how much of the exact-match gap is surface form? (December 6, CPU, saved outputs, development only.)

Exact match already accepts MuSiQue's answer aliases (`unified_metrics.exact_match`). Each WRONG answer is put in one
class, after MuSiQue normalization, against the gold answer and its aliases:
  surface   one string contains the other ("Jiangsu province" / "Jiangsu"), so the right entity in another form
  partial   token F1 >= 0.5 without containment
  other     a different answer (including no answer)
Question level for every run; hop level for pipeline runs, on reads whose earlier hops were all right and whose hop
count matches the gold decomposition (gold hop answers have no aliases).

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/musique_surface.py \
        --output experiments/10-unified/results/musique_surface.json
"""
import argparse
from collections import Counter
from pathlib import Path

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json
from slm_decomposition.musique import normalize_answer as norm

U1 = Path("runs/v100/u1-v100-eval-1/out")
E1 = Path("runs/v100/e1-cross-dev-2/out")


def kind(answer, golds):
    a = norm(answer or "")
    if not a:
        return "other"
    g = [norm(x) for x in golds if norm(x)]
    if any(a == x for x in g):
        return "right"
    if any(x in a or a in x for x in g):
        return "surface"
    return "partial" if max(metrics.token_f1(answer, x) for x in golds) >= 0.5 else "other"


def question_level(rows, refs):
    c = Counter()
    for r in rows:
        ref = refs[r["id"]]["answer"]
        c[kind(r["answer"], [ref["answer"], *ref["aliases"]])] += 1
    return c


def hop_level(rows, refs):
    c = Counter()
    for r in rows:
        gold = refs[r["id"]]["answer"]["hops"]
        reads = [e for e in r["events"] if e.get("boundary") == "step" and e.get("op") == "read"]
        if len(reads) != len(gold):
            c["hop_count_differs"] += 1
            continue
        for e, g in zip(reads, gold):
            k = kind(e.get("value"), [g["answer"]])
            c[k] += 1
            if k != "right":
                break  # later hops read a wrong substituted question
    return c


def shares(c):
    n = sum(c[k] for k in ("right", "surface", "partial", "other"))
    wrong = n - c["right"]
    return {"n": n, **{k: c[k] for k in ("right", "surface", "partial", "other")}, "exact_match": c["right"] / n,
            "with_surface": (c["right"] + c["surface"]) / n,
            "surface_share_of_wrong": c["surface"] / wrong if wrong else 0.0,
            "partial_share_of_wrong": c["partial"] / wrong if wrong else 0.0,
            **({"hop_count_differs": c["hop_count_differs"]} if "hop_count_differs" in c else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final-version", type=Path, help="A6000 e3e5 run folder with full/ and panels/ (optional)")
    args = parser.parse_args()
    refs = read_json(U1 / "panels" / "references.json.gz")
    hops = lambda path: [r for r in read_json(path / "outputs.json") if r["task"] == "hops"]  # noqa: E731
    runs = {"first version (V100)": hops(U1 / "hybrid"),
            "E1's chosen pipeline (V100)": [r for half in ("fit", "assessment")
                                           for r in read_json(E1 / "arms" / half / "greedy" / "outputs.json")],
            "frozen 4B CoT, 8,192 tokens (V100)": hops(Path("runs/v100/e4-frozen-4b-cot8k-spliced"))}
    if args.final_version:
        runs["final version (A6000)"] = hops(args.final_version / "full")
    report = {}
    for name, rows in runs.items():
        e1_refs = {}
        if name.startswith("E1"):
            for half in ("fit", "assessment"):
                e1_refs.update(read_json(E1 / "panels" / half / "references.json.gz"))
        use = e1_refs or refs
        entry = {"question": shares(question_level(rows, use))}
        if "4B" not in name:
            entry["hop_reads_clean"] = shares(hop_level(rows, use))
        report[name] = entry
        q = entry["question"]
        line = (f"{name:36s} EM {100 * q['exact_match']:.1f} -> {100 * q['with_surface']:.1f} with surface | wrong: "
                f"surface {q['surface']}, partial {q['partial']}, other {q['other']}")
        if "hop_reads_clean" in entry:
            h = entry["hop_reads_clean"]
            line += (f" || clean hop reads {h['n']}: EM {100 * h['exact_match']:.1f} -> {100 * h['with_surface']:.1f}; "
                     f"surface {h['surface']}, partial {h['partial']}, other {h['other']}")
        print(line)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
