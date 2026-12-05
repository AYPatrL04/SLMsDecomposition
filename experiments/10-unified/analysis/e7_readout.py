"""E7 (2WikiMultiHopQA, dev) readout with the rules fixed before the run (FUTURE_EXPERIMENTS E7, "Readout").

Arms: zs (U1's MuSiQue-trained translator and solver, zero-shot), tr (the E7-trained decomposer and reader, seed 17,
with the seed-2 ones as cross-scoring peers), and the frozen controls (0.8B direct, 0.8B reasoning first, 4B reasoning
first), all from one run on one GPU type.

  Accuracy: exact match on all 500, by question type; paired differences with group-bootstrap intervals.
            Goal: tr at least 10 points above the frozen 0.8B reasoning first, paired interval above zero.
  Ranking:  on the group-disjoint 60/40 split (assessment half), AURC of combined (primary), own, cross and
            hops-only cross against final, paired group-bootstrap intervals; goal: combined below final.
  Pointing: weakest path element under "cross", any labelled element, chance = share of labelled elements that are
            wrong (criterion 1 holds in development only if the interval of pointing minus chance is above zero).
            Reported on the assessment half (where ranking is read) and on all 500 (pointing has no fitted part).
  Secondary: the early-stop trade-off of REPORT 11.35 on reading hops.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e7_readout.py \
        --run runs/a6000/e7-a6000-1/out --output experiments/10-unified/results/e7_a6000_readout.json

  --seed2 FOLDER adds the second answering seed (seed-2 adapters answer, seed-17 ones score), from the same GPU type and
  panels, as arm "tr seed 2", with the two-seed mean of the paired differences.
"""
import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verification = _load("e1_verification_readout")
early = _load("early_stop_tradeoff")

FROZEN = {"frozen 0.8B direct": "0.8b-direct", "frozen 0.8B reasoning": "0.8b-cot", "frozen 4B reasoning": "4b-cot"}
KINDS = ("comparison", "bridge_comparison", "compositional", "inference")


def paired(rows, other_by):
    delta = [int(r["right"]) - int(other_by[r["id"]]["right"]) for r in rows]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first_right": delta.count(1), "only_second_right": delta.count(-1)}


def pointing_interval(rows, method, replications=5000, seed=17):
    """Pre-defined pointing (weakest path element, any labelled element) minus chance, group bootstrap."""
    cases = []
    for row in rows:
        if row["right"] or all(row["labels"].values()):
            continue
        pointer = row["scores"][method][1]
        if pointer not in row["labels"]:
            continue
        cases.append((row["group"], float(not row["labels"][pointer]),
                      sum(not v for v in row["labels"].values()) / len(row["labels"])))
    base = metrics.pointing(rows, method)
    if not cases:
        return {**base, "ci95": None}
    groups = sorted({g for g, _, _ in cases})
    index = {g: i for i, g in enumerate(groups)}
    diff = np.array([h - c for _, h, c in cases])
    gid = np.array([index[g] for g, _, _ in cases])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replications):
        weight = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[gid]
        if weight.sum():
            draws.append(float(np.dot(weight, diff) / weight.sum()))
    return {**base, "difference": float(diff.mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def structure(folder, ids):
    """How the decompositions came out: executed operations and error codes."""
    raw = {r["id"]: r for r in read_json(folder / "outputs.json")}
    ops = Counter(e.get("op") for i in ids for e in raw[i]["events"] if e["boundary"] == "step")
    errors = Counter(raw[i]["error"] for i in ids if raw[i].get("error"))
    with_compare = sum(any(e.get("op") == "compare_values" for e in raw[i]["events"]) for i in ids)
    return {"step_ops": dict(ops), "errors": dict(errors), "answers_with_code_comparison": with_compare}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed2", type=Path, help="evaluation folder of the second answering seed")
    args = parser.parse_args()
    inputs, refs_path = args.run / "panels" / "inputs.json.gz", args.run / "panels" / "references.json.gz"
    refs = read_json(refs_path)
    kind = {i: refs[i]["kind"] for i in refs}
    arms = {"zs": args.run / "zs", "tr": args.run / "tr", **{k: args.run / "frozen" / v for k, v in FROZEN.items()}}
    if args.seed2:
        arms["tr seed 2"] = args.seed2
    pipelines = [a for a in ("zs", "tr", "tr seed 2") if a in arms]
    rows = {name: verification.add_scores(metrics.load_run(folder, inputs, refs_path)[1]) for name, folder in arms.items()}
    by_id = {name: {r["id"]: r for r in rs} for name, rs in rows.items()}
    report = {"accuracy": {}, "paired": {}, "structure": {}, "ranking": {}, "pointing": {}, "early_stop": {}}

    for name, rs in rows.items():
        entry = {"all": {"n": len(rs), "accuracy": float(np.mean([r["right"] for r in rs])),
                         "ci95": metrics.clustered_interval(rs, [float(r["right"]) for r in rs])}}
        for k in KINDS:
            sub = [r for r in rs if kind[r["id"]] == k]
            entry[k] = {"n": len(sub), "accuracy": float(np.mean([r["right"] for r in sub]))}
        report["accuracy"][name] = entry
    pairs = [("tr", "frozen 0.8B reasoning"), ("tr", "frozen 4B reasoning"), ("tr", "zs"), ("zs", "frozen 0.8B reasoning")]
    if args.seed2:
        pairs += [("tr seed 2", "frozen 0.8B reasoning"), ("tr seed 2", "frozen 4B reasoning"), ("tr seed 2", "tr")]
    for first, second in pairs:
        key = f"{first} - {second}"
        report["paired"][key] = {"all": paired(rows[first], by_id[second])}
        for k in KINDS:
            sub = [r for r in rows[first] if kind[r["id"]] == k]
            report["paired"][key][k] = paired(sub, by_id[second])
    if args.seed2:
        for other in ("frozen 0.8B reasoning", "frozen 4B reasoning"):
            rs = rows["tr"]
            delta = [(int(r["right"]) + int(by_id["tr seed 2"][r["id"]]["right"])) / 2 - int(by_id[other][r["id"]]["right"])
                     for r in rs]
            report["paired"][f"two-seed mean - {other}"] = {"all": {"difference": float(np.mean(delta)),
                                                                   "ci95": metrics.clustered_interval(rs, delta)},
                                                           **{k: {"difference": float(np.mean([d for r, d in zip(rs, delta)
                                                                                               if kind[r["id"]] == k]))}
                                                              for k in KINDS}}
    goal = report["paired"]["tr - frozen 0.8B reasoning"]["all"]
    report["accuracy_goal_met"] = bool(goal["difference"] >= 0.10 and goal["ci95"] and goal["ci95"][0] > 0)
    for name in pipelines:
        ids = [r["id"] for r in rows[name]]
        report["structure"][name] = {"all": structure(arms[name], ids),
                                     **{k: structure(arms[name], [i for i in ids if kind[i] == k]) for k in KINDS}}

    for name in pipelines:
        fit, test = metrics.dev_split(rows[name])
        methods = [m for m in ("final", "combined", "own", "cross", "cross_step", "own_step") if m in test[0]["scores"]]
        auroc = {m: metrics.auroc([(metrics.score_of(r, m), r["right"]) for r in test
                                   if r["answered"] and metrics.score_of(r, m) is not None]) for m in methods}
        report["ranking"][name] = {"assessment_n": len(test), "fit_n": len(fit),
                                   "aurc": verification.bootstrap(test, methods), "answer_auroc": auroc}
        report["pointing"][name] = {
            "assessment": {m: pointing_interval(test, m) for m in ("cross", "own") if m in test[0]["scores"]},
            "all_500": {m: pointing_interval(rows[name], m) for m in ("cross", "own") if m in rows[name][0]["scores"]},
            "hops_only_assessment": {m: verification.step_pointing(test, m) for m in ("cross_step", "own_step")
                                     if m in test[0]["scores"]}}
        report["early_stop"][name] = {f"stop on step, {s}": early.analyse(fit, test, s, "step") for s in ("own", "cross")}
        report["early_stop"][name]["end-of-run gate, final"] = early.analyse_final(fit, test)
    point = report["pointing"]["tr"]["assessment"].get("cross", {})
    report["criterion_1_on_e7"] = bool(point.get("ci95") and point["ci95"][0] > 0)
    write_json(args.output, report)

    print("== accuracy (all | " + " | ".join(KINDS) + ")")
    for name, e in report["accuracy"].items():
        print(f"  {name:22s} {100 * e['all']['accuracy']:5.1f} | " + " | ".join(f"{100 * e[k]['accuracy']:5.1f}" for k in KINDS))
    for key, e in report["paired"].items():
        a = e["all"]
        print(f"  {key:32s} {100 * a['difference']:+5.1f} [{100 * a['ci95'][0]:+.1f}, {100 * a['ci95'][1]:+.1f}] | "
              + " | ".join(f"{100 * e[k]['difference']:+5.1f}" for k in KINDS))
    if args.seed2:
        point = report["pointing"]["tr seed 2"]["assessment"].get("cross", {})
        report["criterion_1_on_e7_seed2"] = bool(point.get("ci95") and point["ci95"][0] > 0)
    print("  accuracy goal met:", report["accuracy_goal_met"])
    for name, s in report["structure"].items():
        print(f"== structure {name}: {s['all']}")
    for name, r in report["ranking"].items():
        print(f"== ranking {name} (assessment n {r['assessment_n']})")
        for m, v in r["aurc"].items():
            extra = f" vs final {v['minus_final']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" if "ci95" in v else ""
            print(f"  {m:11s} AURC {v['aurc']:.3f}{extra} | AUROC {r['answer_auroc'][m] or float('nan'):.3f}")
        for split, d in report["pointing"][name].items():
            for m, p in d.items():
                if p.get("hit") is None:
                    print(f"  pointing {split} {m}: no labelled pointer")
                    continue
                ci = p.get("ci95")
                print(f"  pointing {split:20s} {m:9s} {100 * p['hit']:.1f} vs {100 * p['chance']:.1f}"
                      + (f" [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if ci else "")
                      + f" (n {p['eligible']} of {p['wrong_with_labelled_error']})")
    print("  criterion 1 on E7 (tr, cross, assessment):", report["criterion_1_on_e7"])
    for name, blocks in report["early_stop"].items():
        for policy, rules in blocks.items():
            for rule, o in rules.items():
                if o.get("tau") is None:
                    continue
                err = "-" if o["error_among_kept"] is None else f"{100 * o['error_among_kept']:.1f}%"
                print(f"  early stop {name} {policy:24s} {rule:11s} wrong stopped {o['wrong_stopped']}/{o['wrong']} | right lost "
                      f"{o['right_lost']}/{o['right']} | coverage {100 * o['coverage']:.1f}% | error among kept {err}")


if __name__ == "__main__":
    main()
