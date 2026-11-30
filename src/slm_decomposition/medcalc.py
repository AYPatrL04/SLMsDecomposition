"""MedCalc-Bench Verified: patient notes, a clinical calculator question, and the parameters it needs.

Source (CC-BY-SA 4.0): huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified at revision 58fc3de5
(the CSVs equal github.com/nikhilk7153/MedCalc-Bench-Verified at 801592132, v1.0.7). 55 calculators;
10,538 training and 1,100 test items (20 per calculator). Each item gives the gold parameters
(`Relevant Entities`), the answer and the accepted range (`Lower Limit`, `Upper Limit`).

Splits written to data/medcalc:
- test: the official 1,100 items, unchanged;
- dev: 10 items per calculator (at most half of that calculator's clean notes) from the training
  file, chosen by a seeded hash, from notes that are not in the test file; a note may serve several
  calculators, as in the source;
- train: the remaining training items whose note (by ID or by text) is in neither test nor dev.
  156 of the 1,074 distinct test notes also occur, word for word, in the training file.

    python -m slm_decomposition.medcalc
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

from .common import sha256, write_json
from .panels import write_gz

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = Path(os.environ.get("SLM_EXTERNAL", Path.home() / "SLMsDecomposition-runs" / "external"))
SOURCE = EXTERNAL / "medcalc-verified" / "pinned"
REVISION = "58fc3de568bfc53a68f32327e58f60dc6eaa17f8"
OUT = ROOT / "data" / "medcalc"
DEV_PER_CALCULATOR = 10


def load(path):
    csv.field_size_limit(10**9)
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def convert(row, split):
    ident = "mc-" + hashlib.sha256(f"{split}|{row['Row Number']}|{row['Note ID']}|{row['Calculator ID']}".encode()).hexdigest()[:20]
    public = {"id": ident, "calculator_id": int(row["Calculator ID"]), "calculator": row["Calculator Name"],
              "output_type": row["Output Type"], "note": row["Patient Note"].strip(), "question": row["Question"].strip()}
    reference = {"calculator_id": int(row["Calculator ID"]), "answer": row["Ground Truth Answer"].strip(), "lower": row["Lower Limit"].strip(),
                 "upper": row["Upper Limit"].strip(), "output_type": row["Output Type"],
                 "category": row["Category"], "note_type": row["Note Type"], "note_id": row["Note ID"],
                 "row": int(row["Row Number"]), "entities": ast.literal_eval(row["Relevant Entities"]),
                 "explanation": row["Ground Truth Explanation"]}
    return public, reference


def order(row):
    return hashlib.sha256(f"dev|{row['Row Number']}|{row['Note ID']}".encode()).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    train, test = load(args.source / "train_data.csv"), load(args.source / "test_data.csv")
    seen_ids = {r["Note ID"] for r in test}
    seen_text = {r["Patient Note"].strip() for r in test}
    clean = [r for r in train if r["Note ID"] not in seen_ids and r["Patient Note"].strip() not in seen_text]
    dev, taken_ids, taken_text = [], set(), set()
    for calculator in sorted({r["Calculator ID"] for r in clean}, key=int):
        rows = sorted((r for r in clean if r["Calculator ID"] == calculator), key=order)
        notes = len({r["Note ID"] for r in rows})
        picked = rows[:min(DEV_PER_CALCULATOR, notes // 2)]
        dev += picked
        taken_ids |= {r["Note ID"] for r in picked}
        taken_text |= {r["Patient Note"].strip() for r in picked}
    rest = [r for r in clean if r["Note ID"] not in taken_ids and r["Patient Note"].strip() not in taken_text]
    OUT.mkdir(parents=True, exist_ok=True)
    files, counts = {}, {}
    for split, rows in (("test", test), ("dev", dev), ("train", rest)):
        converted = [convert(r, split) for r in rows]
        if len({p["id"] for p, _ in converted}) != len(converted):
            raise ValueError(f"Duplicate IDs in {split}")
        if split == "train":
            write_gz(OUT / "train.json.gz", [dict(p, reference=r) for p, r in converted])
            names = ["train.json.gz"]
        else:
            write_gz(OUT / f"{split}.inputs.json.gz", [p for p, _ in converted])
            write_gz(OUT / f"{split}.references.json.gz", {p["id"]: r for p, r in converted})
            names = [f"{split}.inputs.json.gz", f"{split}.references.json.gz"]
        files.update({n: sha256(OUT / n) for n in names})
        counts[split] = {"items": len(rows), "notes": len({r["Note ID"] for r in rows}),
                         "output_types": dict(Counter(r["Output Type"] for r in rows)),
                         "calculators": len({r["Calculator ID"] for r in rows})}
    write_json(OUT / "manifest.json", {
        "source": {"dataset": "https://huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified", "revision": REVISION,
                   "code": "https://github.com/nikhilk7153/MedCalc-Bench-Verified", "code_commit": "801592132bfd833f049b517a4e013e00a5fc40fa",
                   "license": "CC-BY-SA 4.0",
                   "files": {n: sha256(args.source / n) for n in ("train_data.csv", "test_data.csv")}},
        "decontamination": {"train_items": len(train), "dropped_for_test_overlap": len(train) - len(clean),
                            "dropped_for_dev_overlap": len(clean) - len(dev) - len(rest)},
        "dev_per_calculator": DEV_PER_CALCULATOR, "counts": counts, "files": files,
    })
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
