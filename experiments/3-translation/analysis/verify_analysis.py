"""Plan Section 15 analysis: step verifiers (V0, V1, V2) against code checks, two-translation agreement and
translator confidence, for repairing translation steps and for early stopping.

    python experiments/3-translation/analysis/verify_analysis.py --scores runs/a6000/v-verifier-1/out/scores

Writes experiments/3-translation/results/verify_results.json and prints the tables. Thresholds and coverage targets are
chosen on dev and applied unchanged to test.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from slm_decomposition import verify, xtasks
from slm_decomposition.common import read_json

ROOT = Path(__file__).resolve().parents[3]
SIZES = ("0.8b", "4b")
THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
COVERAGES = [0.9, 0.8, 0.7, 0.6]
VERIFIERS = ("v0", "v1", "v2")
_PARAMETERS = None


def training_parameters():
    """xtasks.training_parameters() re-reads the training file on every call; read it once."""
    global _PARAMETERS
    if _PARAMETERS is None:
        _PARAMETERS = xtasks.training_parameters()
    return _PARAMETERS


# ---------------------------------------------------------------- steps

def load_steps(task, split, scores):
    """Per problem: its steps, each with both candidates (text, right?, code flags, scores)."""
    rows = read_json(ROOT / f"data/{task}/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/{task}/{split}.references.json.gz")
    sources = verify.CANDIDATES.get((task, split)) or verify.FRESH[(task, split)]
    outs = {s: {o["id"]: o for o in read_json(ROOT / p)} for s, p in sources.items()}
    names = training_parameters()
    lik = {s: scores["logprob"].get(f"likelihood-{task}-{split}-{s}", {}) for s in SIZES}
    problems = []
    for row in rows:
        ref = refs[row["id"]]
        steps = []
        if task == "clutrr":
            _, gold = xtasks.clutrr_gold(row["document"], ref)
            world = [line for lines in gold for line in lines]
            pieces = verify.clutrr_steps(row)
            sentences = [s for s, _ in pieces]
            story = {s: verify.clutrr_story_flags(outs[s][row["id"]]["texts"]) for s in SIZES}
            for i, ((sentence, premise), g) in enumerate(zip(pieces, gold)):
                step = {}
                prompt = xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], sentence)
                for s in SIZES:
                    text = outs[s][row["id"]]["texts"][i]
                    flags = verify.clutrr_flags(text, sentence, premise, ref["people"]) + (["story"] if i in story[s] else [])
                    statements = verify.clutrr_statements(text)
                    step[s] = {"text": text, "right": xtasks.relations_correct(text, g, world), "flags": flags,
                               "scores": _statement_scores(scores, task, split, premise, statements),
                               "logprob": _lp(lik[s], s, prompt, text)}
                step["agree"] = _clutrr_equivalent(step["0.8b"]["text"], step["4b"]["text"])
                steps.append(step)
        else:
            for name in names[row["calculator_id"]]:
                step = {}
                prompt = xtasks.medcalc_prompt(row, name)
                gold = ref["entities"].get(name)
                for s in SIZES:
                    text = outs[s][row["id"]]["texts"][names[row["calculator_id"]].index(name)]
                    ok, value = xtasks.read_value(text)
                    statements = [verify.medcalc_statement(name, value)] if ok else None
                    step[s] = {"text": text, "right": ok and xtasks.same_value(value, gold),
                               "flags": verify.medcalc_flags(row, name, text),
                               "scores": _statement_scores(scores, task, split, row["note"], statements),
                               "logprob": _lp(lik[s], s, prompt, text)}
                a, b = (xtasks.read_value(step[s]["text"]) for s in SIZES)
                step["agree"] = a[0] and b[0] and xtasks.same_value(a[1], b[1])
                steps.append(step)
        problems.append({"id": row["id"], "row": row, "ref": ref, "steps": steps,
                         "group": f"k={ref['k']}" if task == "clutrr" else ref["category"]})
    return problems


def _statement_scores(scores, task, split, premise, statements):
    """Per verifier: the lowest score of the step's statements; 1.0 for 'None' (code judges it), 0.0 if unparseable."""
    out = {}
    for v in VERIFIERS:
        table = scores[v].get(f"units-{task}-{split}", {})
        if statements is None:
            out[v] = 0.0
        elif not statements:
            out[v] = 1.0
        else:
            found = [table.get(verify.key(premise, st)) for st in statements]
            out[v] = min(found) if all(x is not None for x in found) else math.nan
    return out


def _lp(table, size, prompt, text):
    value = table.get(verify.key(size, prompt, text))
    return math.exp(value) if value is not None else math.nan


def _clutrr_equivalent(t1, t2):
    f1, f2 = xtasks.read_relations(t1), xtasks.read_relations(t2)
    if f1 is None or f2 is None:
        return False
    s1 = [f"{b} is {a}'s {w}." for a, w, b in f1]
    s2 = [f"{b} is {a}'s {w}." for a, w, b in f2]
    return all(xtasks.holds(f, s2) for f in f1) and all(xtasks.holds(f, s1) for f in f2)


# ---------------------------------------------------------------- conditions

def choose(step, condition, rng=None):
    a, b = step["0.8b"], step["4b"]
    if condition == "C0":
        return "0.8b"
    if condition == "C1":
        return "4b" if a["flags"] and not b["flags"] else "0.8b"
    if step["agree"]:
        return "0.8b"
    passing = [s for s in SIZES if not step[s]["flags"]] or list(SIZES)
    if condition == "C2":
        return "0.8b" if (b["flags"] and not a["flags"]) else "4b"
    if condition == "C3":
        return rng.choice(passing)
    if condition == "C4":
        return max(passing, key=lambda s: _nan0(step[s]["logprob"]))
    if condition in ("C5", "C6", "C7"):
        v = {"C5": "v0", "C6": "v1", "C7": "v2"}[condition]
        return max(passing, key=lambda s: _nan0(step[s]["scores"][v]))
    if condition == "C8":
        return next((s for s in SIZES if step[s]["right"]), "0.8b")
    raise ValueError(condition)


def _nan0(x):
    return -1.0 if x is None or (isinstance(x, float) and math.isnan(x)) else x


SOLVE = xtasks.clutrr_solve  # CLUTRR final-answer solver; plan Section 17 swaps it (verify_release.py)


def answer(task, problem, picks):
    texts = [step[s]["text"] for step, s in zip(problem["steps"], picks)]
    ref = problem["ref"]
    if task == "clutrr":
        got, _ = SOLVE(texts, problem["row"]["question"])
        return got in (ref["answer"], xtasks.spell(ref["answer"]))
    names = training_parameters()[problem["row"]["calculator_id"]]
    got, _ = xtasks.medcalc_solve(problem["row"], names, texts)
    got = list(got) if isinstance(got, tuple) else got
    return got is not None and xtasks.in_range(got, ref)


CONDITIONS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]


def run_conditions(task, problems, draws=20):
    results = {}
    for c in CONDITIONS:
        if c == "C3":
            per = [[answer(task, p, [choose(st, c, random.Random(f"{d}|{p['id']}|{j}")) for j, st in enumerate(p["steps"])])
                    for p in problems] for d in range(draws)]
            results[c] = {"correct": per[0], "mean_accuracy": sum(map(sum, per)) / (draws * len(problems))}
        else:
            picks = [[choose(st, c) for st in p["steps"]] for p in problems]
            results[c] = {"correct": [answer(task, p, pk) for p, pk in zip(problems, picks)], "picks": picks}
            results[c]["mean_accuracy"] = sum(results[c]["correct"]) / len(problems)
    return results


def mcnemar(a, b):
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    return {"first_only": n10, "second_only": n01, "p": p}


# ---------------------------------------------------------------- step-level detection

def detection(problems, scorer):
    """AUROC and catch rates at 2% and 5% false alarms over every candidate step that has a score."""
    right, wrong = [], []
    for p in problems:
        for st in p["steps"]:
            for s in SIZES:
                c = st[s]
                x = c["logprob"] if scorer == "logprob" else c["scores"][scorer]
                if x is None or math.isnan(x):
                    continue
                (right if c["right"] else wrong).append(x)
    if not right or not wrong:
        return {}
    ranked = sorted([(x, 0) for x in right] + [(x, 1) for x in wrong])
    # AUROC = P(wrong step scores lower than right step), ties half
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if ranked[k][1] == 0)
        i = j
    auc_right_higher = (rank_sum - len(right) * (len(right) + 1) / 2) / (len(right) * len(wrong))
    out = {"auroc": auc_right_higher, "right_steps": len(right), "wrong_steps": len(wrong)}
    srt = sorted(right)
    for fpr in (0.02, 0.05):
        threshold = srt[int(fpr * len(srt))]
        out[f"catch_at_{int(fpr * 100)}pct_false_alarms"] = sum(x < threshold for x in wrong) / len(wrong)
    return out


# ---------------------------------------------------------------- early stopping

def confidence(problem, picks, scorer):
    vals = []
    for st, s in zip(problem["steps"], picks):
        c = st[s]
        if scorer == "logprob":
            vals.append(_nan0(c["logprob"]))
        elif scorer == "code":
            vals.append(0.0 if c["flags"] else 1.0)
        elif scorer == "agreement":
            vals.append(1.0 if st["agree"] else 0.0)
        elif scorer.endswith("+code"):
            vals.append(0.0 if c["flags"] else _nan0(c["scores"][scorer[:-5]]))
        else:
            vals.append(_nan0(c["scores"][scorer]))
    return min(vals) if vals else 1.0


SCORERS = {"v0": "C5", "v1": "C6", "v2": "C7", "v0+code": "C5", "v1+code": "C6", "v2+code": "C7",
           "logprob": "C4", "code": "C2", "agreement": "C2"}


def selective(conf, correct, threshold):
    kept = [c for x, c in zip(conf, correct) if x >= threshold]
    return {"threshold": threshold, "answered": len(kept) / len(conf),
            "accuracy_answered": sum(kept) / len(kept) if kept else math.nan, "n_answered": len(kept)}


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better), ties broken pessimistically."""
    order = sorted(range(len(conf)), key=lambda i: (-conf[i], correct[i]))
    errors, total = 0, 0.0
    for k, i in enumerate(order, 1):
        errors += not correct[i]
        total += errors / k
    return total / len(order)


def threshold_for(conf, coverage):
    srt = sorted(conf, reverse=True)
    return srt[max(0, min(len(srt) - 1, math.ceil(coverage * len(srt)) - 1))]


def early_stopping(task, problems, conds, dev_thresholds=None):
    out = {}
    for scorer, cond in SCORERS.items():
        picks = conds[cond]["picks"]
        correct = conds[cond]["correct"]
        conf = [confidence(p, pk, scorer) for p, pk in zip(problems, picks)]
        entry = {"condition": cond, "aurc": aurc(conf, correct),
                 "grid": [selective(conf, correct, t) for t in THRESHOLDS] if scorer not in ("code", "agreement") else
                 [selective(conf, correct, 1.0)]}
        if scorer not in ("code", "agreement"):
            targets = {}
            for cov in COVERAGES:
                t = dev_thresholds[scorer][str(cov)] if dev_thresholds else threshold_for(conf, cov)
                targets[str(cov)] = selective(conf, correct, t)
            entry["coverage_targets"] = targets
        entry["conf"], entry["correct"] = conf, correct
        out[scorer] = entry
    rng = random.Random(0)  # random abstention control at each coverage target
    base = conds["C2"]["correct"]
    out["random"] = {"coverage_targets": {str(c): {"answered": c, "accuracy_answered": sum(base) / len(base)}
                                          for c in COVERAGES}}
    _ = rng
    return out


def bootstrap_diff(a_conf, a_correct, b_conf, b_correct, ta, tb, n=2000, seed=0):
    """95% CI of (selective accuracy of A at its threshold) - (B at its), resampling problems."""
    rng = random.Random(seed)
    m = len(a_conf)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        ka = [a_correct[i] for i in idx if a_conf[i] >= ta]
        kb = [b_correct[i] for i in idx if b_conf[i] >= tb]
        if ka and kb:
            diffs.append(sum(ka) / len(ka) - sum(kb) / len(kb))
    diffs.sort()
    return [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]] if diffs else [math.nan, math.nan]


# ---------------------------------------------------------------- main

def load_scores(directory):
    directory = Path(directory)
    scores = {}
    for name in VERIFIERS + ("logprob",):
        scores[name] = {}
        for f in (directory / name).glob("*.json"):
            if not f.name.startswith("receipt"):
                scores[name][f.name[:-5]] = read_json(f)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/3-translation/results/verify_results.json")
    args = parser.parse_args()
    scores = load_scores(args.scores)
    report = {}
    for task in ("clutrr", "medcalc"):
        report[task] = {}
        dev_thresholds = None
        dev_best_scorer = {}  # matched-coverage comparison: verifier scorer chosen on dev, reused on test
        for split in ("dev", "test"):
            problems = load_steps(task, split, scores)
            conds = run_conditions(task, problems)
            stop = early_stopping(task, problems, conds, dev_thresholds)
            if split == "dev":
                dev_thresholds = {s: {str(c): threshold_for(e["conf"], c) for c in COVERAGES}
                                  for s, e in stop.items() if "conf" in e and s not in ("code", "agreement")}
            best_v = max(("C5", "C6", "C7"), key=lambda c: conds[c]["mean_accuracy"])
            best_no_v = max(("C2", "C3", "C4"), key=lambda c: conds[c]["mean_accuracy"])
            c3, c8 = conds["C3"]["mean_accuracy"], conds["C8"]["mean_accuracy"]
            attribution = {
                "best_verifier_condition": best_v, "best_condition_without_verifier": best_no_v,
                "gain_over_best_without_verifier": conds[best_v]["mean_accuracy"] - conds[best_no_v]["mean_accuracy"],
                "paired_test": mcnemar(conds[best_v]["correct"], conds[best_no_v]["correct"]),
                "share_of_available_gain": (conds[best_v]["mean_accuracy"] - c3) / (c8 - c3) if c8 > c3 else math.nan,
                "v1_vs_v0": mcnemar(conds["C6"]["correct"], conds["C5"]["correct"]),
                "v2_vs_v1": mcnemar(conds["C7"]["correct"], conds["C6"]["correct"]),
                "vs_C0": mcnemar(conds[best_v]["correct"], conds["C0"]["correct"]),
            }
            # Early stopping: best verifier scorer vs best non-verifier scorer at 80% coverage (thresholds from dev)
            matched = {}
            for cov in COVERAGES:
                if split == "dev":
                    vs = [s for s in stop if s.startswith("v") and "coverage_targets" in stop[s]]
                    dev_best_scorer[cov] = max(vs, key=lambda s: _nan0(stop[s]["coverage_targets"][str(cov)]["accuracy_answered"]))
                best_vs = dev_best_scorer[cov]
                other = stop["logprob"]
                tv = dev_thresholds[best_vs][str(cov)] if split == "test" else threshold_for(stop[best_vs]["conf"], cov)
                to = dev_thresholds["logprob"][str(cov)] if split == "test" else threshold_for(other["conf"], cov)
                matched[str(cov)] = {"verifier": best_vs,
                                     "verifier_result": stop[best_vs]["coverage_targets"][str(cov)],
                                     "logprob_result": other["coverage_targets"][str(cov)],
                                     "difference_ci95": bootstrap_diff(stop[best_vs]["conf"], stop[best_vs]["correct"],
                                                                       other["conf"], other["correct"], tv, to)}
            groups = defaultdict(lambda: defaultdict(list))
            for c in CONDITIONS:
                for p, ok in zip(problems, conds[c]["correct"]):
                    groups[p["group"]][c].append(ok)
            report[task][split] = {
                "n": len(problems),
                "accuracy": {c: conds[c]["mean_accuracy"] for c in CONDITIONS},
                "by_group": {g: {c: sum(v) / len(v) for c, v in d.items()} for g, d in sorted(groups.items())},
                "attribution": attribution,
                "detection": {s: detection(problems, s) for s in VERIFIERS + ("logprob",)},
                "both_candidates_wrong_steps": sum(not st["0.8b"]["right"] and not st["4b"]["right"]
                                                   for p in problems for st in p["steps"]),
                "steps": sum(len(p["steps"]) for p in problems),
                "early_stopping": {s: {k: v for k, v in e.items() if k not in ("conf", "correct")} for s, e in stop.items()},
                "early_stopping_matched_coverage": matched,
            }
            _print(task, split, report[task][split])
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def _print(task, split, r):
    print(f"\n==== {task} {split} (n={r['n']})")
    print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
    a = r["attribution"]
    print(f"  best verifier {a['best_verifier_condition']} vs best without {a['best_condition_without_verifier']}: "
          f"{a['gain_over_best_without_verifier'] * 100:+.1f} pts, p={a['paired_test']['p']:.3g}; "
          f"share of available gain {a['share_of_available_gain'] * 100:.0f}%")
    for s, d in r["detection"].items():
        if d:
            print(f"  {s:8s} AUROC {d['auroc']:.3f}  catch@2% {d['catch_at_2pct_false_alarms'] * 100:.0f}%  "
                  f"catch@5% {d['catch_at_5pct_false_alarms'] * 100:.0f}%")
    print(f"  steps where both candidates are wrong: {r['both_candidates_wrong_steps']} of {r['steps']}")
    for s, e in r["early_stopping"].items():
        if "grid" in e:
            cells = "  ".join(f"{g['threshold']:.2f}:{g['answered'] * 100:.0f}%/{_pct(g['accuracy_answered'])}" for g in e["grid"])
            print(f"  stop[{s:9s}] AURC {e.get('aurc', math.nan):.3f}  {cells}")


def _pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}"


if __name__ == "__main__":
    main()
