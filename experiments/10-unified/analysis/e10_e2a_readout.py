"""2a (whole-passage translator, same executor) on the E10 held-out MathGAP and CLUTRR panels: amendment 7(a)'s
descriptive comparison, recorded in specs/e10-descriptive-2026-12-09.json (seed 17) and
specs/e10-descriptive-e2a-s2-2026-12-10.json (seed 2) before the outputs existed. Held-out, V100, descriptive.

Each 2a seed is paired with the final version's held-out output of the same seed (both seeds' final-version runs are
E10's; the solver is the same u1 solver). Reported per seed and, when both are in, as two-seed means:
  - accuracy by task; MathGAP by depth (8/16/32), wording (F1/F2) and comparison frames (base, or the "P" passages
    reworded into the three held-out polarity frames, data/e10/mathgap-frames); CLUTRR by story length
    (number of sentences, terciles);
  - generations stopped at the output cap and malformed outputs (untagged or out-of-range lines, sentences without a
    line), by depth or length, with output tokens;
  - AURC of each system's own score (2a: its whole-output line scores; final version: the producing adapter's own
    probability, the primary score), both over all questions;
  - correct pointers per total failure with each system's own score (unified_metrics.pointing), and for the final
    version also with its frozen cross-scored pointer;
  - generation seconds per question.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_e2a_readout.py [--seeds 17 2]
"""
import argparse
from collections import defaultdict
import importlib.util
from pathlib import Path
import re
import sys

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent
OUT = Path("experiments/10-unified/results/e10_e2a_readout.json")
V100 = Path("runs/v100")
PANEL = (Path("data/e10/panel/inputs.json.gz"), Path("runs/local/e10-keys/panel/references.json.gz"))
TASKS = ("quantity", "kinship")


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = module("e10_score")


def load(folder, task):
    _, items = M.load_run(folder, *PANEL, all_theory=True)
    raw = {r["id"]: r for r in read_json(folder / "outputs.json")}
    out = {}
    for r in items:
        if r["task"] == task:
            r["raw"] = raw[r["id"]]
            out[r["id"]] = r
    return out


def strata(task, ids, units):
    if task == "quantity":
        def key(i):
            m = re.match(r"quantity/D(\d+)-(F\d)(P?)-e10/", i)
            return {"depth": f"D{m.group(1)}", "wording": m.group(2), "frames": "held-out" if m.group(3) else "base"}
        return {i: key(i) for i in ids}
    cuts = np.quantile([units[i] for i in ids], (1 / 3, 2 / 3))
    return {i: {"length": "short" if units[i] <= cuts[0] else "medium" if units[i] <= cuts[1] else "long"}
            for i in ids}


def malformed(row):
    w = row["raw"].get("whole") or {}
    return bool(w.get("untagged") or w.get("out_of_range") or w.get("units_without_line"))


def capped(row):
    return (row["raw"].get("whole") or {}).get("stop") == "cap"


def paired(rows, first, second):
    delta = [np.mean([int(f[r["id"]]["right"]) for f in first]) - np.mean([int(s[r["id"]]["right"]) for s in second])
             for r in rows]
    return {"n": len(rows), "difference": float(np.mean(delta)), "ci95": M.clustered_interval(rows, delta)}


def pointers_per_failure(rows, method=None):
    failures = [r for r in rows if not r["right"]]
    if method is None:  # the final version's frozen pointer (cross), E10's pointing rule
        marks = [S.pointing_row(r) for r in rows]
        hits = sum(int(m[1]) for m in marks if m and m[0])
        eligible = sum(1 for m in marks if m and m[0])
    else:
        p = M.pointing(rows, method)
        eligible, hits = p["eligible"], round(p["hit"] * p["eligible"]) if p["hit"] is not None else 0
    return {"failures": len(failures), "eligible": eligible, "correct_pointers": hits,
            "per_total_failure": hits / len(failures) if failures else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    args = parser.parse_args()
    units = {r["id"]: len(r["units"]) for r in read_json(PANEL[0])}
    final_src = S.held_out("final")["pipeline"]
    report = {"seeds": args.seeds, "tasks": {}}
    for task in TASKS:
        e2a = {s: load(V100 / f"e10-e2a-s{s}-{task}/out/e2a/{task}", task) for s in args.seeds}
        final = {s: load(final_src[(task, s)][0], task) for s in args.seeds}
        ids = sorted(final[args.seeds[0]])
        for s in args.seeds:
            if sorted(e2a[s]) != ids or sorted(final[s]) != ids:
                raise ValueError(f"seed {s}: 2a and the final version cover different {task} questions")
        rows = [final[args.seeds[0]][i] for i in ids]
        st = strata(task, ids, units)
        r = {"n": len(ids), "per_seed": {}, "by_stratum": {}}
        for s in args.seeds:
            a, f = [e2a[s][i] for i in ids], [final[s][i] for i in ids]
            r["per_seed"][str(s)] = {
                "accuracy": {"e2a": float(np.mean([x["right"] for x in a])), "final": float(np.mean([x["right"] for x in f]))},
                "e2a_minus_final": paired(rows, [e2a[s]], [final[s]]),
                "capped": sum(map(capped, a)), "malformed": sum(map(malformed, a)),
                "errors": {"e2a": dict(M.full_metrics(a)["errors"]), "final": dict(M.full_metrics(f)["errors"])},
                "aurc_own": {"e2a": M.aurc(a, "own"), "final": M.aurc(f, "own")},
                "pointers": {"e2a_own": pointers_per_failure(a, "own"), "final_own": pointers_per_failure(f, "own"),
                             "final_cross_frozen": pointers_per_failure(f)},
                "seconds_per_item": {"e2a": float(np.mean([x["cost"].get("batch_seconds_share", 0) for x in a])),
                                     "final": float(np.mean([x["cost"].get("batch_seconds_share", 0) for x in f]))},
                "output_tokens_per_item": {"e2a": float(np.mean([x["cost"].get("output_tokens", 0) for x in a])),
                                           "final": float(np.mean([x["cost"].get("output_tokens", 0) for x in f]))}}
        if len(args.seeds) > 1:
            r["mean_e2a_minus_mean_final"] = paired(rows, [e2a[s] for s in args.seeds], [final[s] for s in args.seeds])
        for dim in next(iter(st.values())):
            for level in sorted({v[dim] for v in st.values()}, key=lambda x: (len(x), x)):
                sub = [i for i in ids if st[i][dim] == level]
                srows = [final[args.seeds[0]][i] for i in sub]
                r["by_stratum"][f"{dim}={level}"] = {
                    "n": len(sub),
                    "accuracy": {f"{k}_s{s}": float(np.mean([d[s][i]["right"] for i in sub]))
                                 for k, d in (("e2a", e2a), ("final", final)) for s in args.seeds},
                    "e2a_minus_final": paired(srows, [e2a[s] for s in args.seeds], [final[s] for s in args.seeds]),
                    "e2a_capped": {str(s): sum(capped(e2a[s][i]) for i in sub) for s in args.seeds},
                    "e2a_malformed": {str(s): sum(malformed(e2a[s][i]) for i in sub) for s in args.seeds},
                    "e2a_output_tokens": {str(s): float(np.mean([e2a[s][i]["cost"].get("output_tokens", 0) for i in sub]))
                                          for s in args.seeds}}
        report["tasks"][task] = r
    out = OUT if args.seeds == [17] else OUT.with_name(f"e10_e2a_readout_s{'-'.join(map(str, args.seeds))}.json")
    write_json(out, report)
    pct = lambda d: f"{100 * d['difference']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
    for task, r in report["tasks"].items():
        print(f"== {task} (n={r['n']})")
        for s, v in r["per_seed"].items():
            print(f"  seed {s}: 2a {100 * v['accuracy']['e2a']:.1f} final {100 * v['accuracy']['final']:.1f} "
                  f"diff {pct(v['e2a_minus_final'])} capped {v['capped']} malformed {v['malformed']} "
                  f"AURC {v['aurc_own']['e2a']:.3f}/{v['aurc_own']['final']:.3f} errors {v['errors']}")
            print("    pointers:", {k: (p["correct_pointers"], p["failures"], p["per_total_failure"] and round(p["per_total_failure"], 3))
                                    for k, p in v["pointers"].items()},
                  "s/item", {k: round(x, 2) for k, x in v["seconds_per_item"].items()},
                  "out tok", {k: round(x) for k, x in v["output_tokens_per_item"].items()})
        if "mean_e2a_minus_mean_final" in r:
            print("  two-seed:", pct(r["mean_e2a_minus_mean_final"]))
        for k, v in r["by_stratum"].items():
            print(f"  {k:14s} n={v['n']:4d} {[round(100 * x, 1) for x in v['accuracy'].values()]} diff {pct(v['e2a_minus_final'])} "
                  f"cap {v['e2a_capped']} malf {v['e2a_malformed']} tok {[round(x) for x in v['e2a_output_tokens'].values()]}")


if __name__ == "__main__":
    main()
