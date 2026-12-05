"""E1 (e1-cross-dev-2) verification on CPU from the saved outputs: every answer score, not only "final" and "cross".

`evaluate_e1.py report` computed AURC and operating points for "final" (the last hop's own probability) and "cross"
(the weakest two-seed score over decomposition lines and reading hops together). This adds "own", "combined" (weakest
decomposition line times weakest hop, as in U2), and the cross/own minima restricted to the reading hops ("step") or
to the decomposition lines ("translation"); paired group-bootstrap intervals against "final"; fit-half operating
points; and pointing (the share of wrong answers whose weakest path element is a wrong one, against chance).

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e1_verification_readout.py \
        --run runs/v100/e1-cross-dev-2/out --output experiments/10-unified/results/e1_verification_readout.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import write_json

ARMS = ("greedy", "two-candidate", "u1")
BASE = ("final", "own", "cross", "combined")


def restricted(row, signal, boundary):
    """Weakest `signal` among path events at one boundary, with the element it names."""
    if any(e["code"] is False for e in row["events"]):
        return 0.0, next(e["id"] for e in row["events"] if e["code"] is False)
    values = [(e["signals"].get(signal), e["id"]) for e in row["events"] if e["boundary"] == boundary]
    valid = [(p, eid) for p, eid in values if p is not None]
    return min(valid) if valid else (None, None)


def add_scores(rows):
    for row in rows:
        for signal in ("own", "cross"):
            for boundary in ("step", "translation"):
                row["scores"][f"{signal}_{boundary}"] = restricted(row, signal, boundary)
    return rows


def methods_of(rows):
    has_cross = "cross" in rows[0]["scores"]  # the U1 arm was run without a peer, so it has no cross signal
    names = (*BASE, "own_step", "own_translation") + (("cross_step", "cross_translation") if has_cross else ())
    return [m for m in names if m in rows[0]["scores"]]


def step_pointing(rows, method, replications=5000, seed=17):
    """Pointing among reading hops only, with chance computed over the labelled hops of each wrong answer (the
    candidates a hop-only score can name). Answers whose only labelled error is a decomposition line count as misses
    with chance 0. Bootstrap interval of hit minus chance, resampling answers."""
    kind = lambda row, eid: next((e["boundary"] for e in row["events"] if e["id"] == eid), None)
    hits, chance, wrong = [], [], 0
    for row in rows:
        if row["right"] or all(row["labels"].values()):
            continue
        wrong += 1
        hops = {k: v for k, v in row["labels"].items() if kind(row, k) == "step"}
        if not hops or all(hops.values()):
            hits.append(0)
            chance.append(0.0)
            continue
        pointer = row["scores"][method][1]
        if pointer not in hops:
            continue
        hits.append(int(not hops[pointer]))
        chance.append(sum(not v for v in hops.values()) / len(hops))
    diff = np.array(hits) - np.array(chance)
    rng = np.random.default_rng(seed)
    draws = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(replications)]
    return {"wrong_with_labelled_error": wrong, "eligible": len(diff), "hit": float(np.mean(hits)),
            "chance": float(np.mean(chance)), "difference": float(diff.mean()),
            "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def bootstrap(rows, methods, replications=2000, seed=17):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    keys, rng = list(groups), np.random.default_rng(seed)
    point = {m: metrics.aurc(rows, m) for m in methods}
    draws = defaultdict(list)
    for _ in range(replications):
        sample = [r for i in rng.integers(0, len(keys), len(keys)) for r in groups[keys[i]]]
        base = metrics.aurc(sample, "final")
        for m in methods:
            if m != "final":
                draws[m].append(metrics.aurc(sample, m) - base)
    return {m: {"aurc": point[m], **({"minus_final": point[m] - point["final"],
                                       "ci95": np.percentile(draws[m], [2.5, 97.5]).tolist()} if m != "final" else {})}
            for m in methods}


def operating(fit, assessment, method):
    out = {}
    for risk in (0.10, 0.20):
        cutoff = metrics.threshold(fit, method, risk)
        accepted = np.array([metrics.selected(r, method, cutoff) for r in assessment])
        out[str(risk)] = {"cutoff": cutoff, **metrics.operating_point(assessment, accepted)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--u2", type=Path, help="U2 V100 evaluation folder, for the same scores on its MuSiQue half")
    args = parser.parse_args()
    load = lambda folder, half: add_scores(metrics.load_run(
        folder, args.run / "panels" / half / "inputs.json.gz", args.run / "panels" / half / "references.json.gz")[1])
    report = {}
    for arm in ARMS:
        rows = load(args.run / "arms" / "assessment" / arm, "assessment")
        fit_dir = args.run / "arms" / "fit" / arm
        fit = load(fit_dir, "fit") if fit_dir.exists() else None
        methods = methods_of(rows)
        auroc = {m: metrics.auroc([(metrics.score_of(r, m), r["right"]) for r in rows
                                   if r["answered"] and metrics.score_of(r, m) is not None]) for m in methods}
        report[arm] = {
            "n": len(rows), "accuracy": float(np.mean([r["right"] for r in rows])),
            "events_per_answer": {b: float(np.mean([sum(e["boundary"] == b for e in r["events"]) for r in rows]))
                                  for b in ("translation", "step")},
            "aurc": bootstrap(rows, methods), "answer_auroc": auroc,
            "pointing": {m: metrics.pointing(rows, m) for m in methods if m != "final"},
            "pointing_final": metrics.pointing(rows, "final"),
            "pointing_hops_only": {m: step_pointing(rows, m) for m in methods if m.endswith("_step")},
            "operating_points": {m: operating(fit, rows, m) for m in methods} if fit else None,
        }
    if args.u2:
        report["u2_musique_reference"] = u2_reference(args.u2)
    write_json(args.output, report)
    for arm, r in report.items():
        if arm == "u2_musique_reference":
            print("== U2 MuSiQue half:", {k: round(v, 3) for k, v in r["aurc"].items()},
                  {k: (round(v["hit"], 3), round(v["chance"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in r["pointing_hops_only"].items()})
            continue
        print(f"== {arm}: n {r['n']}, accuracy {r['accuracy']:.3f}, events/answer {r['events_per_answer']}")
        for m, v in r["aurc"].items():
            extra = f" (vs final {v['minus_final']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}])" if "ci95" in v else ""
            p = r["pointing"].get(m)
            point = f" | pointing {p['hit']:.3f} vs chance {p['chance']:.3f} (n {p['eligible']} of {p['wrong_with_labelled_error']})" \
                if p and p["hit"] is not None else ""
            print(f"  {m:18s} AURC {v['aurc']:.3f}{extra} | AUROC {r['answer_auroc'][m] or float('nan'):.3f}{point}")
        for m, p in r["pointing_hops_only"].items():
            print(f"  hops-only pointing {m}: {p['hit']:.3f} vs chance {p['chance']:.3f}, {100 * p['difference']:+.1f} "
                  f"[{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] (n {p['eligible']} of {p['wrong_with_labelled_error']})")


def u2_reference(path):
    """The same scores on U2's MuSiQue assessment half (the E3 pilot's split), for comparison."""
    _, items = metrics.load_run(path / "full", path / "panels" / "inputs.json.gz", path / "panels" / "references.json.gz")
    _, test = metrics.dev_split(add_scores([r for r in items if r["task"] == "hops"]))
    methods = methods_of(test)
    return {"n": len(test), "accuracy": float(np.mean([r["right"] for r in test])),
            "aurc": {m: metrics.aurc(test, m) for m in methods},
            "pointing": {m: metrics.pointing(test, m) for m in methods if m != "final"},
            "pointing_hops_only": {m: step_pointing(test, m) for m in methods if m.endswith("_step")}}


if __name__ == "__main__":
    main()
