"""Pointing for the step solver (exploratory, computed December 1, 2026 from the SBD2 and SBD3 outputs): among wrong
answers with at least one step wrong given the value carried in, how often the step with the lowest P is a wrong
one, how often the first step the code check C flags is a wrong one, and chance (the share of wrong steps among
the answer's steps, averaged).

    python experiments/4-step-solving/analysis/pointing_sbd.py --output experiments/4-step-solving/results/pointing_sbd.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
import verify_sb as v  # noqa: E402

RUNS = {"0.8B update 100": "runs/v100/sbd2-ck100-1/out", "0.8B update 300": "runs/v100/sbd2-ck300-1/out",
        "0.8B all weights": ["runs/v100/sbd2-full-k1-1/out", "runs/v100/sbd2-full-k24-1/out"],
        "2B update 100": "runs/v100/sbd3-2b-ck100-1/out", "2B update 600": "runs/v100/sbd3-2b-ck600-1/out"}


def pointing(rows, refs, arm):
    n = hit_p = hit_c = flagged = chance = 0
    for row in rows:
        ref, res = refs[row["id"]], row[arm]
        if res.get("answer") == ref["answer"]:
            continue
        _, nodes, _ = v.score_step(res, ref)
        wrong = [x for x in nodes if not x.get("local", 1)]
        if not nodes or not wrong:
            continue
        n += 1
        chance += len(wrong) / len(nodes)
        scored = [x for x in nodes if x.get("P") is not None]
        hit_p += not min(scored, key=lambda x: x["P"]).get("local", 1)
        flags = [x for x in nodes if x.get("C") == 0]
        flagged += bool(flags)
        hit_c += bool(flags) and not flags[0].get("local", 1)
    return {"n": n, "P_weakest_is_wrong": hit_p / n, "C_first_flag_is_wrong": hit_c / n, "C_flags_any": flagged / n,
            "chance": chance / n} if n else {"n": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    refs = v.read_json(Path("data/ladder/D16-dev.references.json.gz"))
    result = {}
    for label, roots in RUNS.items():
        for root in [roots] if isinstance(roots, str) else roots:
            for folder in sorted(Path(root).glob("*D16-dev*")):
                if not (folder / "outputs.json").exists():
                    continue
                rows = json.loads((folder / "outputs.json").read_text())
                for arm in sorted(a for a in rows[0] if a.startswith("step")):
                    result[f"{label}, k = {arm[4:]}"] = pointing(rows, refs, arm)
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
