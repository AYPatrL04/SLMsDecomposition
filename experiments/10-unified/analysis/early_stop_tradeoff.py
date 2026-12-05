"""Stop at the first low-confidence step: how many wrong answers does it stop, and how many right ones does it lose?

Policy: execute the graph in production order; after each scored element, stop as soon as its score is below tau and
return "over system reasoning capacity" with the partial graph instead of an answer. An answer is therefore withheld
exactly when the weakest scored element on its path is below tau, so the withheld set equals that of a gate on the
weakest element; stopping early also skips the remaining elements. Scored elements: the reading hops on MuSiQue
(their own or cross score; the decomposition line's score ranks poorly, REPORT 11.34), the translated lines on the
formal tasks (whose steps run in code).

tau is set on the fit half, (a) as the most permissive cutoff whose fit-half error among kept answers is at most 10%,
20% or 30%, and (b) as the cutoff maximizing wrong-stopped minus right-lost on the fit half (balanced); read once on
the assessment half. "final" (the last hop's own probability, known only at the end) is shown as the end-of-run gate.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/early_stop_tradeoff.py \
        --u2 runs/v100/u2-v100-eval-1/out --e1 runs/v100/e1-cross-dev-2/out \
        --output experiments/10-unified/results/early_stop_tradeoff.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import write_json


ALL_EVENTS = {}  # id -> every event of the run, including lines that end up off the answer path


def elements(row, boundary):
    # Translations are scored before the graph exists, so a stop can fire on any line, on the path or not.
    events = ALL_EVENTS.get(row["id"], row["events"]) if boundary == "translation" else row["events"]
    path = [e for e in events if e["boundary"] == boundary]
    if boundary == "translation":
        path.sort(key=lambda e: e.get("source", 0))
    return path


def stop_point(row, signal, boundary, tau):
    """(stopped, index of the element where it stopped, number of scored elements)."""
    scored = [e for e in elements(row, boundary) if e["code"] is False or e["signals"].get(signal) is not None]
    for i, e in enumerate(scored):
        value = 0.0 if e["code"] is False else e["signals"][signal]
        if value < tau:
            return True, i, len(scored)
    return False, None, len(scored)


def weakest(row, signal, boundary):
    values = [0.0 if e["code"] is False else e["signals"].get(signal) for e in elements(row, boundary)]
    values = [v for v in values if v is not None]
    return min(values) if values else None


def final_score(row):
    return metrics.score_of(row, "final")


def outcome(rows, decide):
    """Counts for a stop rule over answered items (unanswered items already give no answer)."""
    answered = [r for r in rows if r["answered"]]
    right = [r for r in answered if r["right"]]
    wrong = [r for r in answered if not r["right"]]
    kept = [r for r in answered if not decide(r)]
    return {"n": len(rows), "answered": len(answered), "right": len(right), "wrong": len(wrong),
            "wrong_stopped": sum(decide(r) for r in wrong), "right_lost": sum(decide(r) for r in right),
            "kept": len(kept), "coverage": len(kept) / len(rows),
            "error_among_kept": (sum(not r["right"] for r in kept) / len(kept)) if kept else None}


def candidates(rows, value):
    return sorted({v for r in rows if r["answered"] and (v := value(r)) is not None})


def pick(fit, value, target=None):
    """Most permissive tau (lowest) with fit error among kept <= target; or the balanced tau when target is None."""
    best = None
    for tau in [0.0] + candidates(fit, value) + [1.0 + 1e-9]:
        o = outcome(fit, lambda r: (value(r) is not None and value(r) < tau))
        if target is None:
            gain = (o["wrong_stopped"] / max(o["wrong"], 1)) - (o["right_lost"] / max(o["right"], 1))
            if best is None or gain > best[1]:
                best = (tau, gain)
        elif o["error_among_kept"] is not None and o["error_among_kept"] <= target:
            return tau
    return best[0] if target is None else None


def analyse(fit, test, signal, boundary):
    value = lambda r: weakest(r, signal, boundary)
    out = {}
    for name, target in (("error<=10%", 0.10), ("error<=20%", 0.20), ("error<=30%", 0.30), ("balanced", None)):
        tau = pick(fit, value, target)
        if tau is None:
            out[name] = {"tau": None}
            continue
        o = outcome(test, lambda r: (value(r) is not None and value(r) < tau))
        stops = [stop_point(r, signal, boundary, tau) for r in test if r["answered"]]
        executed = sum((i + 1) if s else k for s, i, k in stops)
        total = sum(k for _, _, k in stops)
        o.update(tau=tau, scored_elements_skipped=(total - executed) / total if total else 0.0,
                 stopped_at_first=sum(1 for s, i, _ in stops if s and i == 0))
        out[name] = o
    return out


def analyse_final(fit, test):
    out = {}
    for name, target in (("error<=10%", 0.10), ("error<=20%", 0.20), ("error<=30%", 0.30), ("balanced", None)):
        tau = pick(fit, final_score, target)
        out[name] = ({"tau": None} if tau is None else
                     {"tau": tau, **outcome(test, lambda r: (final_score(r) is not None and final_score(r) < tau))})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--u2", type=Path, required=True)
    parser.add_argument("--e1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    ALL_EVENTS.update({r["id"]: r["events"] for r in json.load(open(args.u2 / "full" / "outputs.json"))})
    _, items = metrics.load_run(args.u2 / "full", args.u2 / "panels" / "inputs.json.gz", args.u2 / "panels" / "references.json.gz")
    for task, rows in metrics.per_task(items).items():
        fit, test = metrics.dev_split(rows)
        boundary = "step" if task == "hops" else "translation"
        report[f"U2 {task}"] = {f"stop on {boundary}, {signal}": analyse(fit, test, signal, boundary) for signal in ("own", "cross")}
        report[f"U2 {task}"]["end-of-run gate, final"] = analyse_final(fit, test)
    if args.e1:
        load = lambda half: metrics.load_run(args.e1 / "arms" / half / "greedy", args.e1 / "panels" / half / "inputs.json.gz",
                                             args.e1 / "panels" / half / "references.json.gz")[1]
        fit, test = load("fit"), load("assessment")
        report["E1 MuSiQue (greedy)"] = {f"stop on step, {s}": analyse(fit, test, s, "step") for s in ("own", "cross")}
        report["E1 MuSiQue (greedy)"]["end-of-run gate, final"] = analyse_final(fit, test)
    write_json(args.output, report)
    for block, policies in report.items():
        print(f"== {block}")
        for policy, rules in policies.items():
            for name, o in rules.items():
                if o.get("tau") is None:
                    print(f"   {policy:24s} {name:11s} no cutoff meets the target on the fit half")
                    continue
                err = "–" if o["error_among_kept"] is None else f"{100 * o['error_among_kept']:.1f}%"
                skip = f" | skipped {100 * o['scored_elements_skipped']:.0f}% of elements" if "scored_elements_skipped" in o else ""
                print(f"   {policy:24s} {name:11s} wrong stopped {o['wrong_stopped']:3d}/{o['wrong']:3d} | right lost "
                      f"{o['right_lost']:3d}/{o['right']:3d} | kept {o['kept']:3d}/{o['n']} (coverage {100 * o['coverage']:.1f}%) | "
                      f"error among kept {err}{skip}")


if __name__ == "__main__":
    main()
