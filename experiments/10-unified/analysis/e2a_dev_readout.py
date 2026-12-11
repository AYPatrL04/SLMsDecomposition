"""2a development read-out, two seeds (A6000): the whole-passage translator's selected checkpoint per seed (rule as the
final version's: macro accuracy on the development panels; seed 17 chose 1,000 updates, seed 2 2,000) through the
same executor and solver, paired with the final version of the same seed on the same MathGAP and CLUTRR development
questions (the 2a panel is the subset of the final version's panel; ids checked). Accuracy per seed and as two-seed
means, MathGAP by depth and wording, CLUTRR by story length, outputs stopped at the cap and malformed, output tokens,
own-score AURC and seconds per question. Development only.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2a_dev_readout.py
"""
from pathlib import Path
import re

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, write_json

OUT = Path("experiments/10-unified/results/e2a_dev_readout.json")
A6000 = Path("runs/a6000")
SEEDS = (17, 2)
TASKS = ("quantity", "kinship")


def load(folder, panel_dir, task):
    _, items = M.load_run(folder, panel_dir / "inputs.json.gz", panel_dir / "references.json.gz", all_theory=True)
    raw = {r["id"]: r for r in read_json(folder / "outputs.json")}
    return {r["id"]: {**r, "raw": raw[r["id"]]} for r in items if r["task"] == task}


def paired(rows, first, second):
    delta = [np.mean([int(f[r["id"]]["right"]) for f in first]) - np.mean([int(s[r["id"]]["right"]) for s in second])
             for r in rows]
    return {"n": len(rows), "difference": float(np.mean(delta)), "ci95": M.clustered_interval(rows, delta)}


def main():
    e2a_out = {s: A6000 / f"e2a-whole-s{s}-a6000-1/out" for s in SEEDS}
    units = {r["id"]: len(r["units"]) for r in read_json(e2a_out[17] / "panels/inputs.json.gz")}
    report = {"selected": {}, "tasks": {}}
    for s in SEEDS:
        report["selected"][str(s)] = read_json(e2a_out[s] / "selected.json")["selected"]
    pct = lambda d: f"{100 * d['difference']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
    for task in TASKS:
        e2a = {s: load(e2a_out[s] / report["selected"][str(s)], e2a_out[s] / "panels", task) for s in SEEDS}
        final = {s: load(A6000 / f"e2-polarity-s{s}-1/out/final", A6000 / f"e2-polarity-s{s}-1/out/panels", task)
                 for s in SEEDS}
        ids = sorted(e2a[17])
        for s in SEEDS:
            if sorted(e2a[s]) != ids or not set(ids) <= set(final[s]):
                raise ValueError(f"seed {s}: different {task} questions")
        rows = [e2a[17][i] for i in ids]
        if task == "quantity":
            key = lambda i: {"depth": re.search(r"/D(\d+)-", i).group(1), "wording": re.search(r"-(F\d)-", i).group(1)}
        else:
            cuts = np.quantile([units[i] for i in ids], (1 / 3, 2 / 3))
            key = lambda i: {"length": "1short" if units[i] <= cuts[0] else "2medium" if units[i] <= cuts[1] else "3long"}
        r = {"n": len(ids), "per_seed": {}, "two_seed": paired(rows, list(e2a.values()), list(final.values())),
             "by_stratum": {}}
        for s in SEEDS:
            a, f = [e2a[s][i] for i in ids], [final[s][i] for i in ids]
            r["per_seed"][str(s)] = {
                "accuracy": {"e2a": float(np.mean([x["right"] for x in a])), "final": float(np.mean([x["right"] for x in f]))},
                "e2a_minus_final": paired(rows, [e2a[s]], [final[s]]),
                "capped": sum((x["raw"].get("whole") or {}).get("stop") == "cap" for x in a),
                "malformed": sum(bool((x["raw"].get("whole") or {}).get("untagged") or (x["raw"].get("whole") or {}).get("out_of_range")
                                      or (x["raw"].get("whole") or {}).get("units_without_line")) for x in a),
                "errors": {"e2a": M.full_metrics(a)["errors"], "final": M.full_metrics(f)["errors"]},
                "aurc_own": {"e2a": M.aurc(a, "own"), "final": M.aurc(f, "own")},
                "seconds_per_item": {"e2a": float(np.mean([x["cost"].get("batch_seconds_share", 0) for x in a])),
                                     "final": float(np.mean([x["cost"].get("batch_seconds_share", 0) for x in f]))}}
        for dim in key(ids[0]):
            for level in sorted({key(i)[dim] for i in ids}, key=lambda x: (len(x), x)):
                sub = [i for i in ids if key(i)[dim] == level]
                r["by_stratum"][f"{dim}={level}"] = {
                    "n": len(sub),
                    "accuracy": {f"{k}_s{s}": float(np.mean([d[s][i]["right"] for i in sub]))
                                 for k, d in (("e2a", e2a), ("final", final)) for s in SEEDS},
                    "two_seed": paired([e2a[17][i] for i in sub], list(e2a.values()), list(final.values())),
                    "e2a_capped": {str(s): sum((e2a[s][i]["raw"].get("whole") or {}).get("stop") == "cap" for i in sub) for s in SEEDS},
                    "e2a_output_tokens": {str(s): float(np.mean([e2a[s][i]["cost"].get("output_tokens", 0) for i in sub])) for s in SEEDS}}
        report["tasks"][task] = r
        print(f"== {task} (n={r['n']}) two-seed 2a - final {pct(r['two_seed'])}")
        for s, v in r["per_seed"].items():
            print(f"  seed {s}: 2a {100 * v['accuracy']['e2a']:.1f} final {100 * v['accuracy']['final']:.1f} {pct(v['e2a_minus_final'])} "
                  f"cap {v['capped']} malf {v['malformed']} AURC {v['aurc_own']['e2a']:.3f}/{v['aurc_own']['final']:.3f} "
                  f"s/item {v['seconds_per_item']['e2a']:.2f}/{v['seconds_per_item']['final']:.2f} {v['errors']}")
        for k, v in r["by_stratum"].items():
            print(f"  {k:16s} n={v['n']:4d} {[round(100 * x, 1) for x in v['accuracy'].values()]} {pct(v['two_seed'])} "
                  f"cap {v['e2a_capped']} tok {[round(x) for x in v['e2a_output_tokens'].values()]}")
    write_json(OUT, report)


if __name__ == "__main__":
    main()
