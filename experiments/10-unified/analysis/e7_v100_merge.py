"""Assemble the matched V100 E7 run in the layout `e7_readout.py` reads.

The V100 pipeline arms ran in two evaluation halves (dev-a, dev-b) each; the frozen controls ran once on all 500
(`e7-frozen-dev-1`). This joins each arm's halves in panel order (both halves must share one protocol apart from their
inputs and ids, and together cover the 500 dev questions exactly), and links the frozen controls:

    {output}/panels/{inputs,references}.json.gz       the full dev panels
    {output}/zs, {output}/tr                           merged halves (manifest records each half's outputs hash)
    {output}/frozen/{0.8b-direct,0.8b-cot,4b-cot}      copies of the V100 frozen controls

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e7_v100_merge.py \
        --panels runs/local/future-e7/prepared/dev --runs runs/v100 \
        --frozen runs/local/results-review-20261204/v100/e7-frozen-dev-1/out --output runs/v100/e7-merged
"""
import argparse
import shutil
from pathlib import Path

from slm_decomposition.common import read_json, sha256, write_json


def merge(halves, panels, output):
    order = [r["id"] for r in read_json(panels / "inputs.json.gz")]
    parts = [(read_json(h / "manifest.json"), read_json(h / "outputs.json"), h) for h in halves]
    same = lambda m: {k: v for k, v in m.items() if k not in ("ids", "inputs")}
    if any(same(m) != same(parts[0][0]) for m, _, _ in parts):
        raise ValueError(f"{halves}: halves ran under different protocols")
    rows = {}
    for m, out, h in parts:
        if [r["id"] for r in out] != m["ids"]:
            raise ValueError(f"{h}: incomplete or out of order")
        if set(rows) & set(m["ids"]):
            raise ValueError(f"{h}: overlaps another half")
        rows.update((r["id"], r) for r in out)
    if sorted(rows) != sorted(order):
        raise ValueError(f"{halves}: halves do not cover the panels")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {**same(parts[0][0]), "inputs": sha256(panels / "inputs.json.gz"), "ids": order,
               "parts": [{"folder": str(h), "inputs": m["inputs"], "outputs": sha256(h / "outputs.json")}
                         for m, _, h in parts]})
    write_json(output / "outputs.json", [rows[i] for i in order])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (args.output / "panels").mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json.gz", "references.json.gz"):
        shutil.copyfile(args.panels / name, args.output / "panels" / name)
    for arm in ("zs", "tr"):
        merge([args.runs / f"e7-{arm}-{h}-1" / "out" / "eval" for h in "ab"], args.output / "panels", args.output / arm)
    for arm in ("0.8b-direct", "0.8b-cot", "4b-cot"):
        if read_json(args.frozen / arm / "manifest.json")["inputs"] != sha256(args.output / "panels" / "inputs.json.gz"):
            raise ValueError(f"{arm}: frozen control used other panels")
        shutil.copytree(args.frozen / arm, args.output / "frozen" / arm, dirs_exist_ok=True)
    print("merged into", args.output)


if __name__ == "__main__":
    main()
