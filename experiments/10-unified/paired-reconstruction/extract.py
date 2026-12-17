"""Reduce completed predictions to ordinal measurements. Never used during inference."""
import argparse
import csv
import lzma
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parent / "analysis")]
from e2h_repair import M, U, gold_text, read_json, rerun

FIELDS = "state rank pointer chance bad picked restored random".split()
PANELS = [("dev", 17, 120), ("e10", 17, 3080), ("e10", 2, 3080), ("quantity", 3, 1280)]


def index(records):
    lookup = {x["id"]: x for x in records}
    if len(lookup) != len(records):
        raise ValueError("Repeated example")
    return lookup


def measure(case, ref, raw, signal, inspect):
    path = U.scored_path(case["task"], raw["events"])
    score, pointer = U.ranked_score(path, signal)
    labels = M.event_labels(case, raw, ref)
    units = sorted((e for e in raw["events"] if e["boundary"] == "translation" and "source" in e),
                   key=lambda e: e["source"])
    assert [e["source"] for e in units] == list(range(len(case["units"])))
    texts = [e["text"] for e in units]
    assert rerun(case, texts) == raw["answer"]
    correct = M.correct(case["task"], raw["answer"], ref["answer"])
    state = 2 if correct else int(raw["answer"] is not None)
    errors = sum(not x for x in labels.values())
    eligible = not correct and errors and pointer in labels
    step = 2 - int(labels[pointer]) if eligible else 0
    out = [state, score if state and score is not None else -1, step,
           f"{errors}/{len(labels)}" if eligible else "-"]
    if correct or not inspect:
        return out + ["-"] * 4
    scope = [e for e in units if not state or e in path]
    candidates = [e for e in scope if e["signals"].get("own") is not None]
    picked = restored = 0
    if candidates:
        line = min(candidates, key=lambda e: (e["signals"]["own"], e["source"]))
        picked = 2 - int(labels[line["id"]])
        j = line["source"]
        texts[j] = gold_text(case, ref, j)
        restored = int(M.correct(case["task"], rerun(case, texts), ref["answer"]))
    wrong = lambda events: sum(not labels[e["id"]] for e in events)
    return out + [wrong(units), picked, restored, f"{wrong(scope)}/{max(len(scope), 1)}"]


def panel(inputs, raw, name, seed, n):
    folder = inputs / ("dev" if name == "dev" else "e10")
    cases = index(read_json((inputs / name) / "inputs.json.gz"))
    target = raw / name if seed == 17 else raw / f"seed{seed}"
    if seed == 2:
        target /= "e10"
    left = index(read_json(target / "sentence/outputs.json"))
    right = index(read_json(target / ("peer" if seed == 3 else "whole") / "outputs.json"))
    assert len(cases) == n and left.keys() == right.keys() == cases.keys()
    refs = read_json(folder / "references.json.gz")
    for task in sorted({c["task"] for c in cases.values()}):
        ids = [i for i, c in cases.items() if c["task"] == task]
        # Ordinals preserve the original cluster order for exact finite-bootstrap replay.
        groups = {k: j for j, k in enumerate(sorted({refs[i]["group"] for i in ids}))}
        lengths = {i: sum(u["kind"] == "line" for u in cases[i]["units"]) for i in ids}
        a, b = np.quantile(list(lengths.values()), (1/3, 2/3))
        records = []
        for j, i in enumerate(sorted(ids)):
            x, y = left[i], right[i]
            assert x["task"] == y["task"] == task
            if seed == 3:
                assert all(x[k] == y[k] for k in ("answer", "error", "graph"))
                for e, f in zip(x["events"], y["events"], strict=True):
                    assert e == dict(f, signals={k:v for k,v in f["signals"].items() if k != "cross"})
            if task == "quantity":
                level = re.match(r"quantity/(D[0-9]+)-", i)[1]
            else:
                level = "short" if lengths[i] <= a else "medium" if lengths[i] <= b else "long"
            rewrite = int(bool(re.search(r"-F[12]P-e10/", i)))
            measures = [measure(cases[i], refs[i], z, m, seed != 3)
                        for z, m in [(x, "own"), (y, "cross" if seed == 3 else "own")]]
            records.append([name, seed, task, groups[refs[i]["group"]], j, level, rewrite, *measures])
        for arm in (-2, -1):
            keys = sorted({r[arm][1] for r in records if r[arm][1] >= 0})
            ranks = {score: j+1 for j, score in enumerate(keys)}
            for row in records:
                row[arm][1] = ranks.get(row[arm][1], 0)
        for row in records:
            yield row[:-2] + row[-2] + row[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "raw", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    rows = [r for spec in PANELS for r in panel(args.inputs, args.raw, *spec)]
    with lzma.open(args.output, "xt", newline="", encoding="ascii") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow("panel seed task group case stratum reworded".split()
                        + [a+"_"+k for a in ("a", "b") for k in FIELDS])
        writer.writerows(rows)
