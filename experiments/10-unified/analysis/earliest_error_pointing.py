"""Stage 1 (CPU, saved outputs only): does the earliest low-confidence element find the root error better than the
weakest element does?

Every path element (translated line, learned step) carries a token probability. Three pointing rules, applied to
wrong answers in production order (translated lines by sentence, then steps in execution order):
  weakest      the element with the lowest score (the current rule);
  first        the first element whose own score falls below tau;
  cumulative   the first element at which the running product of scores falls below tau.
If no element crosses tau, "first" and "cumulative" fall back to the weakest element. tau is chosen on the fit half
(the value on a fixed grid that maximizes root-cause pointing there) and read once on the assessment half.

Each rule is scored two ways, among wrong answers with at least one element labelled wrong, when the named element
carries a label:
  wrong   the named element is labelled wrong (the metric used so far), against the share of labelled path
          elements that are wrong;
  root    the named element is a root error: labelled wrong, with no labelled-wrong ancestor (a step's inputs and the
          lines it rests on, transitively). MuSiQue hops are labelled end to end, so a hop that read a wrong bridge
          from an earlier hop is wrong but not a root. Chance: the share of labelled path elements that are roots.
Intervals: 5,000 bootstrap resamples of problem groups, for rule minus chance and for first/cumulative minus weakest.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/earliest_error_pointing.py \
        --u2 runs/v100/u2-v100-eval-1/out --e1 runs/v100/e1-cross-dev-2/out \
        --output experiments/10-unified/results/earliest_error_pointing.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import write_json

GRID = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
RULES = ("weakest", "first", "cumulative")


def ordered(row):
    """Path elements in production order: translated lines by sentence, then steps as executed."""
    lines = sorted((e for e in row["events"] if e["boundary"] == "translation"), key=lambda e: e.get("source", 0))
    steps = [e for e in row["events"] if e["boundary"] != "translation"]
    return lines + steps


def score(event, signal):
    if event["code"] is False:
        return 0.0
    return event["signals"].get(signal)


def roots(row):
    """Labelled-wrong path elements with no labelled-wrong ancestor."""
    by_id = {e["id"]: e for e in row["events"]}
    line_of = {e.get("source"): e["id"] for e in row["events"] if e["boundary"] == "translation"}
    decomposition = [e["id"] for e in row["events"] if e["boundary"] == "translation"]

    def parents(event):
        if event["boundary"] == "translation":
            return []
        ids = [f"step:{i}" for i in event.get("inputs", [])]
        if row["task"] == "hops":  # every hop rests on the decomposition line(s)
            ids += decomposition
        else:
            ids += [line_of[s] for s in event.get("source_lines", []) if s in line_of]
        return [i for i in ids if i in by_id]

    def ancestors(eid, seen):
        for p in parents(by_id[eid]):
            if p not in seen:
                seen.add(p)
                ancestors(p, seen)
        return seen
    labels = row["labels"]
    return {eid for eid, ok in labels.items() if not ok and eid in by_id
            and not any(labels.get(a) is False for a in ancestors(eid, set()))}


def point(row, rule, tau, signal):
    elements = [(e["id"], score(e, signal)) for e in ordered(row)]
    elements = [(eid, s) for eid, s in elements if s is not None]
    if not elements:
        return None
    weakest = min(elements, key=lambda pair: pair[1])[0]
    if rule == "weakest":
        return weakest
    running = 1.0
    for eid, s in elements:
        running *= s
        if (s if rule == "first" else running) < tau:
            return eid
    return weakest


def eligible(rows):
    return [r for r in rows if not r["right"] and any(v is False for v in r["labels"].values())]


def outcomes(rows, rule, tau, signal):
    """Per eligible answer: (group, hit wrong, chance wrong, hit root, chance root); None when the named element is
    unlabelled."""
    out = []
    for row in eligible(rows):
        pointer = point(row, rule, tau, signal)
        labels = row["labels"]
        if pointer not in labels:
            out.append(None)
            continue
        root = roots(row)
        out.append((row["group"], not labels[pointer], sum(not v for v in labels.values()) / len(labels),
                    pointer in root, len(root) / len(labels)))
    return out


def fit_tau(rows, rule, signal):
    best = None
    for tau in GRID:
        got = [o for o in outcomes(rows, rule, tau, signal) if o]
        rate = float(np.mean([o[3] for o in got])) if got else -1
        if best is None or rate > best[1]:
            best = (tau, rate)
    return best[0]


def summarize(results, replications=5000, seed=17):
    """results: {rule: outcomes}. Rates, rule minus chance, and first/cumulative minus weakest, with group bootstrap."""
    rng = np.random.default_rng(seed)
    groups = sorted({o[0] for outs in results.values() for o in outs if o})
    index = {g: i for i, g in enumerate(groups)}
    table = {}
    arrays = {}
    for rule, outs in results.items():
        got = [o for o in outs if o]
        arrays[rule] = got
        table[rule] = {"eligible_answers": len(outs), "labelled_pointer": len(got),
                       "wrong": float(np.mean([o[1] for o in got])) if got else None,
                       "wrong_chance": float(np.mean([o[2] for o in got])) if got else None,
                       "root": float(np.mean([o[3] for o in got])) if got else None,
                       "root_chance": float(np.mean([o[4] for o in got])) if got else None}
    draws = defaultdict(list)
    for _ in range(replications):
        pick = rng.integers(0, len(groups), len(groups))
        weight = np.bincount(pick, minlength=len(groups))
        means = {}
        for rule, got in arrays.items():
            w = np.array([weight[index[o[0]]] for o in got], float)
            if w.sum() == 0:
                continue
            for k, col in (("wrong", 1), ("wrong_chance", 2), ("root", 3), ("root_chance", 4)):
                means[(rule, k)] = float(np.dot(w, [o[col] for o in got]) / w.sum())
        for rule in arrays:
            if (rule, "root") in means:
                draws[(rule, "root_minus_chance")].append(means[(rule, "root")] - means[(rule, "root_chance")])
                draws[(rule, "wrong_minus_chance")].append(means[(rule, "wrong")] - means[(rule, "wrong_chance")])
                if rule != "weakest" and ("weakest", "root") in means:
                    draws[(rule, "root_minus_weakest")].append(means[(rule, "root")] - means[("weakest", "root")])
    for (rule, key), values in draws.items():
        table[rule][key + "_ci95"] = np.percentile(values, [2.5, 97.5]).tolist()
    return table


def analyse(fit, test, signal):
    taus = {rule: (fit_tau(fit, rule, signal) if rule != "weakest" else None) for rule in RULES}
    results = {rule: outcomes(test, rule, taus[rule], signal) for rule in RULES}
    return {"tau": taus, "rules": summarize(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--u2", type=Path, required=True)
    parser.add_argument("--e1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"grid": GRID, "u2": {}}
    _, items = metrics.load_run(args.u2 / "full", args.u2 / "panels" / "inputs.json.gz", args.u2 / "panels" / "references.json.gz")
    for task, rows in metrics.per_task(items).items():
        fit, test = metrics.dev_split(rows)
        report["u2"][task] = {signal: analyse(fit, test, signal) for signal in ("own", "cross")}
    if args.e1:
        load = lambda arm, half: metrics.load_run(args.e1 / "arms" / half / arm, args.e1 / "panels" / half / "inputs.json.gz",
                                                  args.e1 / "panels" / half / "references.json.gz")[1]
        report["e1_musique_greedy"] = {signal: analyse(load("greedy", "fit"), load("greedy", "assessment"), signal)
                                       for signal in ("own", "cross")}
    write_json(args.output, report)
    blocks = [(f"U2 {t}", v) for t, v in report["u2"].items()] + ([("E1 MuSiQue", report["e1_musique_greedy"])] if args.e1 else [])
    for name, by_signal in blocks:
        for signal, res in by_signal.items():
            print(f"== {name}, {signal} (tau: {res['tau']})")
            for rule, r in res["rules"].items():
                if r["root"] is None:
                    print(f"   {rule:10s} no labelled pointer")
                    continue
                ci = lambda k: "[{:+.1f}, {:+.1f}]".format(*[100 * x for x in r[k]]) if k in r else ""
                print(f"   {rule:10s} n {r['labelled_pointer']:3d}/{r['eligible_answers']:3d} | wrong {100 * r['wrong']:.1f} vs "
                      f"{100 * r['wrong_chance']:.1f} | root {100 * r['root']:.1f} vs {100 * r['root_chance']:.1f} "
                      f"{ci('root_minus_chance_ci95')} | vs weakest {ci('root_minus_weakest_ci95')}")


if __name__ == "__main__":
    main()
