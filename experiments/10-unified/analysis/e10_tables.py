"""E10's first results table (amendment 7(d); December 8, 2026, before any formal held-out outcome was read).

Format fixed by the second review (NEXT_STEP_FEEDBACK_DRAFT.md 2b and Phase 1). Descriptive except where it repeats
the scorer's frozen tests (e10_primary.json). Three panels, per task and per seed, plus the two-seed mean where a
statistic has one:

A  Localization funnel (formal tasks, MuSiQue's final version, 2WikiMultiHopQA): questions -> wrong or refused ->
   with a labelled error on the scored path -> the frozen pointer on a labelled element (E10's pointing eligibility)
   -> correct pointers; hit rate and case-specific chance; hits per eligible failure and per total failure; what the
   pointer names on failures (translated line, step, graph-shape check, nothing); and, if the 2h repair readout
   exists (e2h_repair.py --e10), repairs per total failure for the mapped pointer and the weakest translated line.
B  Selective answering (formal tasks): at the frozen own-score cutoff: target, accepted / total, errors among
   accepted, risk, upper 95% group-bootstrap bound (as the scorer); beside it, structural refusal alone (the frozen
   code-only control, e10_code_only_control.code_only: keep the answer only if every on-path event ran in code):
   accepted, errors, risk, bound; at descriptive 1% and 2% targets, cutoffs fixed beforehand on V100 development data
   (results/e10_strict_cutoffs.json; empirical, not certified): attained risk and coverage, "unattainable" when no
   development cutoff exists; and the coverage the own score keeps at the risk structural refusal attains on E10
   (the largest own-score threshold set, among structurally kept answers, whose E10 risk is at most that risk; an
   oracle on held-out data, labelled so).
C  Cost and stability: per question, generation seconds (batch share, the second adapter's pass excluded), the
   second adapter's scoring seconds (needed by the frozen pointer, not by the own score), 8-sample self-consistency's
   added seconds (its costs.json); pointing minus chance with own and with cross (two-seed mean) and the gain;
   endpoint 3's frozen result beside the times; per-seed pointing.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_tables.py --dev       # code test, V100 dev
    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_tables.py --e10       # after e10_score.py
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent
RESULTS = Path("experiments/10-unified/results")
FORMAL = ("quantity", "kinship", "rules", "calculator")
SEEDS = (17, 2)
TARGET = {"quantity": 0.2, "kinship": 0.1, "rules": 0.2, "calculator": 0.2}


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = module("e10_score")
C = module("e10_code_only_control")


def sources(mode):
    if mode == "e10":
        src = S.held_out("final")
        return {k: v for k, v in src["pipeline"].items()}, src["sc"]
    root = Path("runs/v100/e2d-v100-eval-1/out")
    p = (root / "panels/inputs.json.gz", root / "panels/references.json.gz")
    return {(t, s): (root / ("full" if s == 17 else "full-s2"), *p) for t in (*FORMAL, "hops") for s in SEEDS}, {}


def load(source, task):
    folder, inputs, refs = source
    _, items = M.load_run(folder, inputs, refs, all_theory=True)
    raw = {r["id"]: r for r in read_json(folder / "outputs.json")}
    items = [r for r in items if task == "e7" or r["task"] == task]
    for r in items:
        r["raw_events"] = raw[r["id"]]["events"]
    return items


# ---------------------------------------------------------------- A

def pointer_kind(row):
    pointer = row["scores"]["cross"][1]
    if pointer is None:
        return "nothing"
    if pointer == "graph":
        return "graph_check"
    if str(pointer).startswith("line:"):
        return "translated_line"
    return "step"


def funnel(by_seed, repair):
    out = {}
    for s, rows in by_seed.items():
        marks = [S.pointing_row(r) for r in rows]
        eligible = [m for m in marks if m and m[0]]
        failures = [r for r in rows if not r["right"]]
        f = {"questions": len(rows), "wrong_or_refused": len(failures),
             "with_labelled_error_on_path": sum(m is not None for m in marks),
             "pointer_on_labelled_element": len(eligible), "correct_pointers": int(sum(m[1] for m in eligible)),
             "hit": float(np.mean([m[1] for m in eligible])) if eligible else None,
             "chance": float(np.mean([m[2] for m in eligible])) if eligible else None,
             "pointer_names_on_failures": dict(Counter(pointer_kind(r) for r in failures))}
        f["hits_per_eligible"] = f["hit"]
        f["hits_per_total_failure"] = f["correct_pointers"] / len(failures) if failures else None
        if repair:
            x = repair.get(f"seed{s}", {})
            f["repair_per_total_failure"] = {"mapped_pointer": x.get("flagged_repairs_per_total_failure"),
                                             "weakest_line": x.get("weakest_line_repairs_per_total_failure"),
                                             "random_line": x.get("random_repairs_per_total_failure")}
        out[f"seed{s}"] = f
    return out


# ---------------------------------------------------------------- B

def bound(rows, accepted):
    columns = {"wrong": [float(a and not r["right"]) for a, r in zip(accepted, rows)],
               "accepted": [float(a) for a in accepted]}
    sums, full = S.clustered_draws([r["group"] for r in rows], columns)
    if not full["accepted"]:
        return None, None
    draws = S.ratio_draws(sums, "wrong", "accepted")
    upper = float(np.quantile(draws[~np.isnan(draws)], 0.975)) if draws is not None else None
    return full["wrong"] / full["accepted"], upper


def policy(rows, accepted):
    risk, upper = bound(rows, accepted)
    n = int(sum(accepted))
    return {"accepted": n, "total": len(rows), "coverage": n / len(rows),
            "errors_accepted": int(sum(a and not r["right"] for a, r in zip(accepted, rows))),
            "risk": risk, "risk_upper95": upper}


def coverage_at_risk(rows, kept, risk):
    """Largest coverage of an own-score threshold among structurally kept answers with E10 risk <= risk (oracle)."""
    scored = sorted(((M.score_of(r, "own"), r["right"]) for r, k in zip(rows, kept) if k), reverse=True)
    best, wrong = 0, 0
    for i, (_, right) in enumerate(scored, 1):
        wrong += not right
        if i == len(scored) or scored[i][0] != scored[i - 1][0]:
            if wrong / i <= risk + 1e-12:
                best = i
    return best / len(rows)


def selective(task, by_seed, thresholds, strict):
    out = {}
    for s, rows in by_seed.items():
        cutoff = thresholds[f"seed{s}"][task]["cutoff"]
        frozen = [M.selected(r, "own", cutoff) for r in rows]
        structural = [C.code_only(r)[1] for r in rows]
        row = {"target": TARGET[task], "frozen_cutoff": cutoff, "scored": policy(rows, frozen),
               "structural_refusal_alone": policy(rows, structural), "strict_targets": {}}
        for t in ("0.01", "0.02"):
            c = strict["cutoffs"][f"seed{s}/{task}/{float(t)}"]["cutoff"]
            row["strict_targets"][t] = ("unattainable on development data" if c is None else
                                        dict(policy(rows, [M.selected(r, "own", c) for r in rows]), cutoff=c))
        r_s = row["structural_refusal_alone"]["risk"]
        row["own_coverage_at_structural_risk"] = {
            "risk": r_s, "coverage": coverage_at_risk(rows, structural, r_s) if r_s is not None else None,
            "structural_coverage": row["structural_refusal_alone"]["coverage"],
            "note": "oracle on held-out data (descriptive)"}
        out[f"seed{s}"] = row
    return out


# ---------------------------------------------------------------- C

def costs(by_seed, sc_files, primary, task, name):
    out = {}
    for s, rows in by_seed.items():
        gen = np.mean([r["cost"].get("batch_seconds_share", 0) - r["cost"].get("cross_batch_seconds_share", 0)
                       for r in rows])
        cross = np.mean([r["cost"].get("cross_batch_seconds_share", 0) for r in rows])
        sc = None
        files = sc_files.get((task, s), [])
        if files:
            parts = [read_json(p.parent / "costs.json") for p in files]
            n = [len(read_json(p)) for p in files]
            sc = float(sum(c["incremental_cost_per_item"]["self_consistency"]["batch_seconds_share"] * k
                           for c, k in zip(parts, n)) / sum(n))
        out[f"seed{s}"] = {"generation_seconds": float(gen), "second_adapter_seconds": float(cross),
                           "self_consistency_added_seconds": sc}
    pointing = {}
    for signal in ("own", "cross"):
        values = []
        for rows in by_seed.values():
            hits, chance = [], []
            for r in rows:
                if r["right"] or not any(not g for g in r["labels"].values()):
                    continue
                p = r["scores"][signal][1]
                if p in r["labels"]:
                    hits.append(not r["labels"][p])
                    chance.append(sum(not v for v in r["labels"].values()) / len(r["labels"]))
            values.append(float(np.mean(hits) - np.mean(chance)) if hits else None)
        pointing[signal] = {"per_seed": values, "two_seed_mean": float(np.mean(values)) if None not in values else None}
    gain = (pointing["cross"]["two_seed_mean"] - pointing["own"]["two_seed_mean"]
            if None not in (pointing["cross"]["two_seed_mean"], pointing["own"]["two_seed_mean"]) else None)
    out["pointing_minus_chance"] = dict(pointing, cross_gain=gain)
    if primary:
        t = primary["tests"].get(f"3:{name}")
        if t:
            out["endpoint3"] = {k: t.get(k) for k in ("point", "ci95", "margin", "holm_p", "holds")}
    return out


# ---------------------------------------------------------------- output

def markdown(report):
    lines = ["# E10 first results table", "", f"*{report['mode']}*", ""]
    lines += ["## A. Localization funnel (seed 17 / seed 2)", "",
              "| Task | Questions | Wrong or refused | Labelled error on path | Pointer on labelled element | Correct pointers | "
              "Hit − chance | Hits per total failure | Pointer names (failures) |", "|---|---|---|---|---|---|---|---|---|"]
    for task, t in report["A"].items():
        cells = []
        for key in ("questions", "wrong_or_refused", "with_labelled_error_on_path", "pointer_on_labelled_element",
                    "correct_pointers"):
            cells.append(" / ".join(str(t[f"seed{s}"][key]) for s in SEEDS))
        diff = " / ".join(f"{t[f'seed{s}']['hit'] - t[f'seed{s}']['chance']:+.2f}" if t[f"seed{s}"]["hit"] is not None
                          else "–" for s in SEEDS)
        per = " / ".join(f"{t[f'seed{s}']['hits_per_total_failure']:.2f}" if t[f"seed{s}"]["hits_per_total_failure"]
                         is not None else "–" for s in SEEDS)
        names = "; ".join(f"{k} {v}" for k, v in sorted(t["seed17"]["pointer_names_on_failures"].items()))
        lines.append(f"| {task} | " + " | ".join(cells) + f" | {diff} | {per} | {names} (s17) |")
    lines += ["", "## B. Selective answering", "",
              "| Task | Seed | Target | Scored: accepted / total, errors, risk (upper) | Structural refusal: accepted, errors, "
              "risk (upper) | 2% target: risk, coverage | 1% target: risk, coverage | Own coverage at structural risk |",
              "|---|---|---|---|---|---|---|---|"]
    fmt = lambda p: (f"{p['accepted']}/{p['total']}, {p['errors_accepted']}, {p['risk']:.3f} ({p['risk_upper95']:.3f})"
                     if p["risk"] is not None else f"0/{p['total']}")
    strict = lambda p: p if isinstance(p, str) else (f"{p['risk']:.3f}, {p['coverage']:.2f}" if p["risk"] is not None
                                                     else f"none accepted")
    for task, t in report["B"].items():
        for s in SEEDS:
            x = t[f"seed{s}"]
            o = x["own_coverage_at_structural_risk"]
            lines.append(f"| {task} | {s} | {x['target']} | {fmt(x['scored'])} | {fmt(x['structural_refusal_alone'])} | "
                         f"{strict(x['strict_targets']['0.02'])} | {strict(x['strict_targets']['0.01'])} | "
                         f"{o['coverage']:.2f} vs {o['structural_coverage']:.2f} |")
    lines += ["", "## C. Cost and stability", "",
              "| Task | Generation s/question | Second adapter s/question | Self-consistency added s/question | "
              "Pointing − chance: own / cross (gain) | Endpoint 3 |", "|---|---|---|---|---|---|"]
    for task, t in report["C"].items():
        g = np.mean([t[f"seed{s}"]["generation_seconds"] for s in SEEDS])
        c = np.mean([t[f"seed{s}"]["second_adapter_seconds"] for s in SEEDS])
        scs = [t[f"seed{s}"]["self_consistency_added_seconds"] for s in SEEDS]
        sc = f"{np.mean(scs):.2f}" if None not in scs else "–"
        p = t["pointing_minus_chance"]
        pt = (f"{p['own']['two_seed_mean']:+.2f} / {p['cross']['two_seed_mean']:+.2f} ({p['cross_gain']:+.2f})"
              if p["cross_gain"] is not None else "–")
        e3 = t.get("endpoint3")
        e3s = f"{e3['point']:+.4f} [{e3['ci95'][0]:+.4f}, {e3['ci95'][1]:+.4f}]" if e3 and e3["ci95"] else "–"
        lines.append(f"| {task} | {g:.2f} | {c:.2f} | {sc} | {pt} | {e3s} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--e10", action="store_true")
    args = parser.parse_args()
    primary = None
    if args.e10:
        path = RESULTS / "e10_primary.json"
        if not path.exists():
            raise SystemExit("E10's primary scoring has not run; the table reads E10's keys only afterwards")
        primary = read_json(path)
    receipt = read_json(Path("experiments/10-unified/e10/freeze.json"))
    strict = read_json(RESULTS / "e10_strict_cutoffs.json")
    pipeline, sc = sources("e10" if args.e10 else "dev")
    report = {"mode": "E10 held-out" if args.e10 else "development code test (V100 dev; not E10)", "A": {}, "B": {},
              "C": {}}
    names = {t: t for t in FORMAL} | {"hops": "musique", "e7": "e7"}
    for task in (*FORMAL, "hops", "e7"):
        if (task, 17) not in pipeline:
            continue
        by_seed = {s: load(pipeline[(task, s)], task) for s in SEEDS}
        repair_file = RESULTS / "e2h_repair_e10_cross.json"
        repair = read_json(repair_file)["tasks"].get(task) if args.e10 and repair_file.exists() else None
        report["A"][names[task]] = funnel(by_seed, repair)
        if task in FORMAL:
            report["B"][task] = selective(task, by_seed, receipt["thresholds"], strict)
        report["C"][names[task]] = costs(by_seed, sc, primary, task, names[task])
    stem = "e10_tables" if args.e10 else "e10_tables_devtest"
    write_json(RESULTS / f"{stem}.json", report)
    (RESULTS / f"{stem}.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
