"""E9 read-out: cell accuracy, main effects and interaction, with and without the pilot worlds, and by depth.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e9_readout.py \
        --run runs/a6000/e9-paired-worlds-a6000-1 --pilot runs/local/mac-dev-20261203/e9-metal-pilot-matched2 \
        --output experiments/10-unified/results/e9_readout.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from slm_decomposition import fuzzy, unified_metrics as metrics
from slm_decomposition.common import read_json

CELLS = ("equation-target", "equation-window", "action-target", "action-window")


def table(outputs, refs, ids):
    by = {(r["id"], r["cell"]): r for r in outputs}
    acc = {c: np.array([by[i, c]["answer"] == refs[i]["answer"] for i in ids], dtype=float) for c in CELLS}
    fid = {}
    for c in CELLS:
        fid[c] = np.array([np.mean([cl["equation"] is not None and fuzzy.sentence_correct(cl["equation"], [eq])
                                    for cl, eq in zip(by[i, c]["claims"], refs[i]["equations"], strict=True)])
                           for i in ids])
    return acc, fid


def effects(values, items):
    eq_t, eq_w, ac_t, ac_w = (values[c] for c in CELLS)
    out = {c: round(float(values[c].mean()), 4) for c in CELLS}
    for name, diff in (("action_minus_equation", (ac_t + ac_w - eq_t - eq_w) / 2),
                       ("window_minus_target", (eq_w + ac_w - eq_t - ac_t) / 2),
                       ("interaction", (ac_w - ac_t) - (eq_w - eq_t))):
        ci = metrics.clustered_interval(items, diff, replications=10000)
        out[name] = {"mean": round(float(diff.mean()), 4), "ci95": [round(x, 4) for x in ci] if ci else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True, help="pilot folder whose manifest lists the tuned-on ids")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    refs = read_json(a.run / "out/panels/references.json.gz")
    pilot = set(read_json(a.pilot / "4b/manifest.json")["ids"])
    depth = {c["id"]: c["depth"] for c in read_json(a.run / "out/panels/inputs.json.gz")}
    report = {"pilot_ids": sorted(pilot)}
    for model in ("0.8b", "4b"):
        outputs = read_json(a.run / "out" / model / "outputs.json")
        all_ids = sorted(refs)
        report[model] = {}
        for label, ids in (("all", all_ids), ("without_pilot", [i for i in all_ids if i not in pilot])):
            items = [{"group": refs[i]["group"]} for i in ids]
            acc, fid = table(outputs, refs, ids)
            report[model][label] = {"questions": len(ids), "worlds": len({x["group"] for x in items}),
                                    "accuracy": effects(acc, items), "relation_fidelity": effects(fid, items)}
        acc, _ = table(outputs, refs, all_ids)
        report[model]["accuracy_by_depth"] = {
            str(d): {c: round(float(np.mean([acc[c][k] for k, i in enumerate(all_ids) if depth[i] == d])), 4) for c in CELLS}
            for d in sorted(set(depth.values()))}
    a.output.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
