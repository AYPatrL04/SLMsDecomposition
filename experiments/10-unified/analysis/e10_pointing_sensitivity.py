"""Post-hoc sensitivity for E10 endpoint 4 (pointing), written December 9 after a review; not a registered test.

The frozen scorer (e10_score.py, as on development data in unified_metrics.pointing) takes the pointer from the scored
answer path but computes the case's chance rate over every labelled event of the question, on or off the path. This
script reruns the frozen scorer unchanged except for one alternative comparator: chance over the labelled events on
the scored path only (a uniformly random path element among those with a label). Every other test and the Holm family
are recomputed with it, so the effect on all 20 decisions is visible.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_pointing_sensitivity.py
"""
import importlib.util
from pathlib import Path

from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e10_score", HERE / "e10_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def path_only_row(row):
    """As e10_score.pointing_row, with chance over the labelled events on the scored path."""
    if row["right"] or not any(not good for good in row["labels"].values()):
        return None
    pointer = row["scores"]["cross"][1]
    if pointer not in row["labels"]:
        return (False, 0.0, 0.0)
    on_path = [row["labels"][e["id"]] for e in row["events"] if e["id"] in row["labels"]]
    chance = sum(not v for v in on_path) / len(on_path)
    return (True, float(not row["labels"][pointer]), chance)


def main():
    receipt = read_json(S.RECEIPT)
    primary = read_json(S.RESULTS / "e10_primary.json")
    src = S.held_out(primary["musique_system"])
    S.pointing_row = path_only_row
    tests = S.score(src, receipt["thresholds"])
    out = {"note": __doc__.split("\n\n")[1].replace("\n", " "),
           "frozen_scorer_sha256": primary["scorer_sha256"], "tests": {}}
    for name, t in tests.items():
        frozen = primary["tests"][name]
        row = {"point": t["point"], "ci95": t.get("ci95"), "margin": t["margin"], "holm_p": t["holm_p"],
               "holds": t["holds"], "frozen": {"point": frozen["point"], "ci95": frozen.get("ci95"),
                                               "holm_p": frozen["holm_p"], "holds": frozen["holds"]}}
        if name.startswith("4:"):
            row["funnel"] = t["funnel"]
            row["frozen"]["funnel_chance"] = {s: f["chance"] for s, f in frozen["funnel"].items()}
        out["tests"][name] = row
        ci = t.get("ci95")
        print(f"{name:14s} frozen {frozen['point']:+.4f} {[round(x, 4) for x in frozen['ci95']] if frozen.get('ci95') else '-'} "
              f"holm {frozen['holm_p']:.4f} | path-only {t['point']:+.4f} {[round(x, 4) for x in ci] if ci else '-'} "
              f"holm {t['holm_p']:.4f} {'HOLDS' if t['holds'] else 'fails'}")
    write_json(S.RESULTS / "e10_pointing_path_chance.json", out)


if __name__ == "__main__":
    main()
