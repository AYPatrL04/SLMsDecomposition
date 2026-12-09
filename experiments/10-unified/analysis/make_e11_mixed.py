"""E11, option 3 (user, December 7): one 0.8B trained on both parent problems (E1-d's 19,938 whole MuSiQue questions,
answer only) and the provided gold child problems (E1's 46,613 gold hop reads), each in its original format.

A balanced mixture: the trainer's `balance_tasks` draws parent and child examples in equal numbers in every epoch
(the smaller set is resampled). Budget: the sum of the two models' budgets (E1-d 16,640 + reader 11,654 = 28,294
updates) inside 3 scheduled epochs, i.e. about 5.7 passes over the parent questions and 2.4 over the child reads
(alone they had about 6.7 and 2). Same LoRA recipe as both (rank 16, attention and MLP), sequences up to 8,192.

    python experiments/10-unified/analysis/make_e11_mixed.py --output runs/local/future-e11
"""
import argparse
from pathlib import Path

import yaml

from slm_decomposition.common import read_json, sha256, write_json
from slm_decomposition.panels import write_gz

SOURCE = Path("runs/local/future-e1")
LABELS = {"whole": "parent", "reader": "child"}
PLANNED, EPOCHS = 16640 + 11654, 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [dict(row, task=label) for name, label in LABELS.items() for row in read_json(SOURCE / f"{name}.json.gz")]
    config = yaml.safe_load((SOURCE / "whole.yaml").read_text())
    config["data"]["train"] = "mixed.json.gz"
    config["training"].update(epochs=EPOCHS, parents=len(rows), planned_updates=PLANNED, balance_tasks=True)
    args.output.mkdir(parents=True, exist_ok=True)
    digest = write_gz(args.output / "mixed.json.gz", rows)
    (args.output / "mixed.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(args.output / "manifest.json", {
        "sources": {n: sha256(SOURCE / f"{n}.json.gz") for n in LABELS}, "labels": LABELS, "rows": len(rows),
        "planned_updates": PLANNED, "epochs": EPOCHS, "data_sha256": digest,
        "config_sha256": sha256(args.output / "mixed.yaml")})
    print(len(rows), "rows;", PLANNED, "planned updates")


if __name__ == "__main__":
    main()
