"""2h: does correcting the flagged line fix the answer? (NEXT_STEP_FEEDBACK_DRAFT.md 2h; FUTURE_EXPERIMENTS.md 2h)

On saved outputs, CPU only. For each failure (a wrong or refused answer) of the final version on a formal task:
- eligible: a labelled translation error lies on the answer's scored path (E10's pointing eligibility; the ProofWriter
  all-theory rule; labels from unified_metrics.event_labels);
- flagged: the frozen pointer (cross, weakest path element; --pointer own for the producing adapter's own score),
  mapped to a source line (primary): a pointer at a translated line is that line; a pointer at a step is the
  weakest-scored translated line among the step's own source lines (the lines code built that step from); a pointer
  at the graph-shape check, or a step built from no translated line, has nothing to replace and is counted as such.
  "strict" (also reported) replaces only when the pointer itself is a translated line. "weakest line" (descriptive,
  not the frozen rule) ignores structural flags and takes the least probable labelled translated line on the path,
  so refusals at the graph-shape check also get a line to inspect. The chosen line alone is replaced by its gold
  translation;
- random: each labelled translated line on the path is replaced in turn, one at a time, and the repair outcomes are
  averaged within the question: the exact success rate of a uniformly chosen line;
- rerun: the same parser, graph-shape check and code execution as the hybrid pipeline (unified_eval.parse_units,
  structural_check, active_steps, unified.execute_step); on the formal tasks every step the hybrid pipeline executes
  is code, so the rerun is exact. An unchanged rerun must reproduce each saved answer (checked and reported).
The intervention supplies the correct edit: it measures the value of knowing where to look, not autonomous repair.

Reported per task and seed: failures; eligible failures; pointer on a replaceable line; flagged repairs; the exact
random-line repair rate; repairs per eligible failure and per total failure; the paired difference (flagged minus
random) per eligible failure, two-seed mean, with a group-bootstrap interval resampled as clustered_interval
(default_rng(46)); and the ceiling (failures some single-line replacement repairs).

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2h_repair.py --dev \\
        --output experiments/10-unified/results/e2h_repair_dev.json
    # E10 (descriptive, only after the primary scoring): --e10
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified as u, unified_eval as U, unified_metrics as M
from slm_decomposition.common import read_json, write_json

FORMAL = ("quantity", "kinship", "rules", "calculator")
SEEDS = (17, 2)
REPLICATIONS = 2000


def sources(mode, platform):
    if mode == "e10":
        inputs, refs = Path("data/e10/panel/inputs.json.gz"), Path("runs/local/e10-keys/panel/references.json.gz")
        part = {"quantity": "qh", "kinship": "kc", "calculator": "kc", "rules": "rules"}
        return {(t, s): (Path(f"runs/v100/e10-1g-hybrid-s{s}-{part[t]}/out/hybrid/{t}"), inputs, refs)
                for t in FORMAL for s in SEEDS}
    root = Path("runs/v100/e2d-v100-eval-1/out") if platform == "v100" else Path("runs/a6000/e3e5-e2d-a6000-1/out")
    inputs, refs = root / "panels/inputs.json.gz", root / "panels/references.json.gz"
    return {(t, s): (root / ("full" if s == 17 else "full-s2"), inputs, refs) for t in FORMAL for s in SEEDS}


def rerun(case, texts):
    """The hybrid pipeline's answer for these unit texts, executed in code (None for a refusal)."""
    graph, _ = U.parse_units(case, texts, True)
    if graph.error or not U.structural_check(graph):
        return None
    values = {}
    for step in U.active_steps(graph):
        if any(values.get(i) is None for i in step["inputs"]) or not step["formal"]:
            return None
        values[step["id"]] = u.execute_step(graph, step, values)
        if values[step["id"]] is None:
            return None
    return values.get(graph.answer_step)


def mapped_line(pointer, result, path_lines, method):
    """The translated line a person would be sent to: the pointer itself, or for a step its weakest source line."""
    if any(e["id"] == pointer for e in path_lines):
        return pointer
    step = next((e for e in result["events"] if e["id"] == pointer and e["boundary"] == "step"), None)
    if step is None:
        return None
    graph_lines = result["graph"]["lines"]
    units = {graph_lines[k]["source"] for k in step.get("source_lines", []) if k < len(graph_lines)}
    candidates = [e for e in path_lines if e["source"] in units]
    score = lambda e: e["signals"].get(method, e["signals"].get("own"))
    candidates = [e for e in candidates if score(e) is not None]
    return min(candidates, key=score)["id"] if candidates else None


def gold_text(case, ref, i):
    """The gold translation in the format the translator writes (MedCalc: the tagged parameter line)."""
    item, gold = case["units"][i], ref["units"][i]
    if item["kind"] == "parameter":
        return u.parameter_target(item["name"], gold)
    return "\n".join(gold) or "None"


def analyse(source, task, pointer_method):
    folder, inputs, refs_path = source
    _, items = M.load_run(folder, inputs, refs_path, all_theory=True)
    items = {r["id"]: r for r in items if r["task"] == task}
    cases = {c["id"]: c for c in M.read_json(inputs)}
    refs = read_json(refs_path)
    raw = {r["id"]: r for r in read_json(folder / "outputs.json") if r["task"] == task}
    rows, mismatches = [], 0
    for id_, item in items.items():
        if item["right"]:
            continue
        case, ref, result = cases[id_], refs[id_], raw[id_]
        texts = [""] * len(case["units"])
        for event in result["events"]:
            if event["boundary"] == "translation" and "source" in event:
                texts[event["source"]] = event["text"]
        mismatches += rerun(case, texts) != result["answer"]
        path_lines = [e for e in item["events"] if e["boundary"] == "translation" and "source" in e
                      and e["id"] in item["labels"]]
        eligible = any(not good for good in item["labels"].values()) and bool(path_lines)
        row = {"id": id_, "group": item["group"], "eligible": eligible, "replaceable": False, "flagged": 0.0,
               "strict_replaceable": False, "strict": 0.0, "weakest": 0.0, "random": 0.0, "ceiling": 0.0, "pointer_kind": None,
               "translation_error_on_path": any(not item["labels"][e["id"]] for e in path_lines)}
        if eligible:
            outcome = {}
            for event in path_lines:
                i = event["source"]
                changed = list(texts)
                changed[i] = gold_text(case, ref, i)
                outcome[event["id"]] = float(M.correct(task, rerun(case, changed), ref["answer"]))
            pointer = item["scores"][pointer_method][1]
            line = mapped_line(pointer, result, path_lines, pointer_method)
            row["pointer_kind"] = ("line" if pointer in outcome else "graph" if pointer == "graph"
                                   else "step" if str(pointer).startswith("step:") else "other")
            row["strict_replaceable"], row["strict"] = pointer in outcome, outcome.get(pointer, 0.0)
            row["replaceable"] = line in outcome
            row["flagged"] = outcome.get(line, 0.0)
            scored = [e for e in path_lines if e["signals"].get(pointer_method, e["signals"].get("own")) is not None]
            weakest = min(scored, key=lambda e: e["signals"].get(pointer_method, e["signals"].get("own")))["id"] \
                if scored else None
            row["weakest"] = outcome.get(weakest, 0.0)
            row["random"] = float(np.mean(list(outcome.values())))
            row["ceiling"] = float(max(outcome.values()))
        rows.append(row)
    return rows, mismatches


def draws(groups, columns):
    """Group resampling exactly as unified_metrics.clustered_interval (default_rng(46), blocks of 100)."""
    names = list(columns)
    totals = defaultdict(lambda: np.zeros(len(names)))
    for i, group in enumerate(groups):
        totals[group] += [columns[n][i] for n in names]
    a = np.array([totals[k] for k in sorted(totals)])
    rng = np.random.default_rng(46)
    sampled = np.concatenate([a[rng.integers(len(a), size=(size, len(a)))].sum(axis=1)
                              for size in [min(100, REPLICATIONS - i) for i in range(0, REPLICATIONS, 100)]])
    return {n: sampled[:, j] for j, n in enumerate(names)}


def summarise(per_seed):
    out = {}
    for seed, (rows, mismatches) in per_seed.items():
        eligible = [r for r in rows if r["eligible"]]
        n = len(eligible)
        out[f"seed{seed}"] = {
            "failures": len(rows), "eligible_failures": n, "rerun_mismatches": mismatches,
            "with_translation_error_on_path": sum(r["translation_error_on_path"] for r in eligible),
            "pointer_kind": {k: sum(r["pointer_kind"] == k for r in eligible) for k in ("line", "step", "graph", "other")},
            "pointer_on_replaceable_line": sum(r["replaceable"] for r in eligible),
            "strict_pointer_on_line": sum(r["strict_replaceable"] for r in eligible),
            "strict_repairs": int(sum(r["strict"] for r in eligible)),
            "weakest_line_rate": sum(r["weakest"] for r in eligible) / n if n else None,
            "weakest_line_repairs_per_total_failure": sum(r["weakest"] for r in eligible) / len(rows) if rows else None,
            "flagged_repairs": int(sum(r["flagged"] for r in eligible)),
            "flagged_rate": sum(r["flagged"] for r in eligible) / n if n else None,
            "random_rate": sum(r["random"] for r in eligible) / n if n else None,
            "ceiling_rate": sum(r["ceiling"] for r in eligible) / n if n else None,
            "flagged_repairs_per_total_failure": sum(r["flagged"] for r in eligible) / len(rows) if rows else None,
            "random_repairs_per_total_failure": sum(r["random"] for r in eligible) / len(rows) if rows else None}
    # Paired difference per eligible failure, two-seed mean, one shared resample (failures differ by seed, so each
    # seed's rows are summed within its own groups and the groups are resampled together).
    for variant in ("flagged", "weakest"):
        groups, columns = [], defaultdict(list)
        for seed, (rows, _) in per_seed.items():
            for r in rows:
                groups.append(r["group"])
                for s in per_seed:
                    columns[f"diff_{s}"].append(r[variant] - r["random"] if s == seed and r["eligible"] else 0.0)
                    columns[f"n_{s}"].append(1.0 if s == seed and r["eligible"] else 0.0)
        sums = draws(groups, columns)
        good = np.all([sums[f"n_{s}"] > 0 for s in per_seed], axis=0)
        point = [sum(columns[f"diff_{s}"]) / sum(columns[f"n_{s}"]) for s in per_seed if sum(columns[f"n_{s}"])]
        if len(point) == len(per_seed) and good.mean() >= 0.975:
            boot = np.mean([sums[f"diff_{s}"][good] / sums[f"n_{s}"][good] for s in per_seed], axis=0)
            out[f"{variant}_minus_random_two_seed"] = {"point": float(np.mean(point)),
                                                       "ci95": list(map(float, np.quantile(boot, (0.025, 0.975))))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--e10", action="store_true")
    parser.add_argument("--platform", choices=("v100", "a6000"), default="v100", help="--dev: which saved runs")
    parser.add_argument("--pointer", choices=("cross", "own"), default="cross")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.e10 and not Path("experiments/10-unified/results/e10_primary.json").exists():
        raise SystemExit("E10's primary scoring has not run; 2h reads E10's keys only afterwards")
    src = sources("e10" if args.e10 else "dev", args.platform)
    report = {"mode": "e10 (descriptive)" if args.e10 else f"development ({args.platform})", "pointer": args.pointer,
              "tasks": {}}
    for task in FORMAL:
        report["tasks"][task] = summarise({s: analyse(src[(task, s)], task, args.pointer) for s in SEEDS})
    write_json(args.output, report)
    for task, t in report["tasks"].items():
        d, w = t.get("flagged_minus_random_two_seed"), t.get("weakest_minus_random_two_seed")
        for s in SEEDS:
            x = t[f"seed{s}"]
            print(f"{task:10s} s{s:<2d} failures {x['failures']:4d} eligible {x['eligible_failures']:4d} "
                  f"pointer-on-line {x['pointer_on_replaceable_line']:4d} flagged {x['flagged_rate'] or 0:.3f} "
                  f"random {x['random_rate'] or 0:.3f} ceiling {x['ceiling_rate'] or 0:.3f} "
                  f"weakest-line {x['weakest_line_rate'] or 0:.3f} mismatches {x['rerun_mismatches']}")
        if d:
            print(f"{'':10s} flagged-random (two-seed) {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                  f"   weakest-line-random {w['point']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
