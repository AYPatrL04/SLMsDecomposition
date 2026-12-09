"""Score unified runs, fit dev operating points and replay a frozen policy."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import fuzzy, proofwriter, unified as u, xtasks
from .common import read_json, sha256, write_json
from .musique import normalize_answer as normalize
from .unified_eval import METHODS, code_hashes, ranked_score, scored_path

RISKS = (0.05, 0.10, 0.20)
METHODS_ONLINE = tuple(m for m in METHODS if m != "final")
PROVENANCE_FIELDS = ("arm", "model", "model_revision", "dtype", "accelerator", "dependencies", "batch_size",
                     "code", "config", "keep", "options", "adapters")


def signature(case):
    """Group repeated questions on a single theory and catch exact public inputs on either split."""
    evidence = {k: v for k, v in case.items() if k not in ("id", "question")}
    return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()


def exact_match(answer, reference):
    if not isinstance(answer, str) or not normalize(answer):
        return False
    return normalize(answer) in {normalize(a) for a in [reference["answer"], *reference["aliases"]]}


def token_f1(got, gold):
    p, r = Counter(normalize(got).split()), Counter(normalize(gold).split())
    return 2 * sum((p & r).values()) / (p.total() + r.total()) if p and r else 0.0


def correct(task, answer, gold):
    if answer is None:
        return False
    if task == "hops":
        return exact_match(answer, gold)
    if task == "calculator":
        try:
            return bool(xtasks.in_range(answer, gold))
        except (TypeError, ValueError):
            return False
    return answer == gold or (task == "kinship" and answer == xtasks.spell(gold))


def unit_correct(task, item, text, gold, world):
    if item["kind"] == "question":
        return fuzzy.question_correct(text, gold[0])
    if task == "quantity":
        if any(line.startswith("Action:") for line in text.splitlines()):
            lines = [u.parse_line(line) for line in text.splitlines() if line.strip()]
            text = "\n".join(line.data.canonical() if line.kind == "action" else line.text for line in lines)
        return fuzzy.sentence_correct(text, gold)
    if task == "kinship":
        return xtasks.relations_correct(text, gold, world)
    if task == "rules":
        return proofwriter.lines_correct(text, gold)
    if task == "calculator":
        parsed = u.parse_line(text)
        if parsed.kind == "parameter":
            name, value = parsed.data
            if name != item["name"]:
                return False
        else:
            ok, value = xtasks.read_value(text)
            if not ok:
                return False
        if xtasks.kind(value) == "measurement":
            value = [value[0], xtasks.canonical_unit(value[1])]
        return xtasks.same_value(value, gold)
    # Alternative decompositions might be correct. Label exact matches and invalid syntax only.
    return True if [normalize(line) for line in text.splitlines() if line.strip()] == [normalize(l) for l in gold] else None


def event_labels(case, result, ref):
    world = ["\n".join(lines) or "None" for lines in ref["units"]] if case["task"] == "kinship" else None
    labels = {}
    for event in result["events"]:
        label = None
        if event["boundary"] == "translation" and "source" in event:
            i = event["source"]
            label = unit_correct(case["task"], case["units"][i], event["text"], ref["units"][i], world)
            if event["code"] is False:
                label = False
        elif event.get("op") == "read":
            index = int(event["id"].split("#")[-1]) - 1
            questions = ref.get("hop_questions") or []
            # MuSiQue keeps gold hop answers in answer["hops"]; 2WikiMultiHopQA (E7) in gold_hops.
            gold = ref["answer"].get("hops") or ref.get("gold_hops") or []
            if index < len(questions) and index < len(gold):
                canonical = questions[index].split(": ", 1)[1]
                # An aligned template with a wrong bridge is an end-to-end hop error.
                if normalize(canonical) == normalize(event["question"]):
                    label = token_f1(event["value"] or "", gold[index]["answer"]) >= 0.8
        elif event.get("op") and event["signals"]:
            label = event["code"]
        if label is not None:
            labels[event["id"]] = bool(label)
    return labels


WHOLE_QUESTION_ARMS = ("direct", "cot", "e4-b3-whole-sft", "e4-b3-cot-sft")


def available_methods(manifest):
    if manifest["arm"] in ("direct", "cot"):
        return ("final", "sequence")
    methods = ["final", "code", "own", "lexical", "combined"]
    if manifest["arm"] in WHOLE_QUESTION_ARMS:
        methods.append("sequence")
    options = manifest["options"]
    if "self_review" in options:
        methods.append("self_review")
    if {"peer_translator", "peer_solver"} & set(options):
        methods.append("cross")
    methods.extend(m for m in ("verifier", "verifier_real") if m in options)
    return methods


def load_run(folder, inputs, references, all_theory=False):
    """Load one run's outputs as scored items.

    all_theory=True applies the ProofWriter all-theory rule (`unified_eval.scored_path`) when ranking answers; it is
    the E10 protocol. The default keeps the path used for every result reported before December 5, 9 pm."""
    manifest = read_json(folder / "manifest.json")
    if manifest["inputs"] != sha256(inputs):
        raise ValueError(f"{folder}: inputs do not match the inference receipt")
    cases = {r["id"]: r for r in read_json(inputs)}
    refs = read_json(references)
    if set(cases) != set(refs):
        raise ValueError("Inputs and references have different case IDs")
    results = read_json(folder / "outputs.json")
    if [r["id"] for r in results] != manifest["ids"]:
        raise ValueError(f"{folder}: outputs are incomplete or out of order")
    if len({r["id"] for r in results}) != len(results):
        raise ValueError(f"{folder}: duplicate output IDs")
    methods = available_methods(manifest)
    items = []
    for row in results:
        case, ref = cases[row["id"]], refs[row["id"]]
        if case["task"] != row["task"] or len(case["units"]) != len(ref["units"]):
            raise ValueError(f"{row['id']}: case, result and reference disagree")
        labels = event_labels(case, row, ref)
        path = scored_path(row["task"], row["events"], all_theory)
        scores = {m: ranked_score(path, m) for m in methods}
        items.append(dict(id=row["id"], task=row["task"], group=ref["group"], answered=row["answer"] is not None,
                          right=correct(row["task"], row["answer"], ref["answer"]), scores=scores,
                          events=path, labels=labels, cost=row["cost"], pointer=row.get("pointer"),
                          stop=row.get("stopped"), error=row.get("error"),
                          f1=max(token_f1(row["answer"] or "", a) for a in [ref["answer"]["answer"],
                                 *ref["answer"]["aliases"]]) if row["task"] == "hops" else None))
    return manifest, items


def dev_split(items):
    """Keep every rendering or theory question together during dev calibration and assessment."""
    groups = sorted({r["group"] for r in items},
                    key=lambda k: hashlib.sha256(f"u-calibration-v1|{k}".encode()).digest())
    if len(groups) < 2:
        raise ValueError("At least two independent groups per task are needed to fit and assess")
    cut = max(1, min(len(groups) - 1, round(len(groups) * 0.6)))
    chosen = set(groups[:cut])
    return [r for r in items if r["group"] in chosen], [r for r in items if r["group"] not in chosen]


def score_of(row, method):
    return row["scores"][method][0]


def threshold(rows, method, target):
    """The lowest dev cutoff with empirical error at most target. Tied scores stay together."""
    groups = defaultdict(list)
    for row in rows:
        score = score_of(row, method)
        if row["answered"] and score is not None and (method == "final" or score > 0):
            groups[score].append(row["right"])
    best, n, wrong = None, 0, 0
    for score, good in sorted(groups.items(), reverse=True):
        n += len(good)
        wrong += len(good) - sum(good)
        if wrong / n <= target:
            best = float(score)
    return best


def selected(row, method, cutoff):
    if not row["answered"] or cutoff is None:
        return False
    score = score_of(row, method)
    return score is not None and score >= cutoff and (method == "final" or score > 0)


def clustered_interval(rows, values, denominator=None, replications=2000):
    """Resample independent worlds or theories, retaining every associated row."""
    totals = defaultdict(lambda: np.zeros(2))
    if denominator is None:
        denominator = np.ones(len(rows))
    for row, value, weight in zip(rows, values, denominator, strict=True):
        totals[row["group"]] += value, weight
    if len(totals) < 2:
        return None
    a = np.array([totals[k] for k in sorted(totals)])
    rng = np.random.default_rng(46)
    sampled = np.concatenate([a[rng.integers(len(a), size=(size, len(a)))].sum(axis=1)
                              for size in [min(100, replications - i) for i in range(0, replications, 100)]])
    good = sampled[:, 1] > 0
    if good.mean() < 0.975:
        return None
    return list(map(float, np.quantile(sampled[good, 0] / sampled[good, 1], (0.025, 0.975))))


def operating_point(items, accepted):
    right = np.array([r["right"] for r in items])
    wrong = accepted & ~right
    n = int(accepted.sum())
    return {"answered": n, "coverage": float(accepted.mean()),
            "error": float(wrong.sum() / n) if n else None,
            "error_ci95": clustered_interval(items, wrong, accepted) if n else None}


def aurc(rows, method):
    groups = defaultdict(list)
    for row in rows:
        score = score_of(row, method)
        groups[score if row["answered"] and score is not None else -1].append(not row["right"])
    area, n, errors = 0.0, 0, 0
    for _, group in sorted(groups.items(), reverse=True):
        avg = sum(group) / len(group)
        for j in range(1, len(group) + 1):
            area += (errors + j * avg) / (n + j)
        n += len(group)
        errors += sum(group)
    return area / n


def ece(scored):
    if not scored:
        return None
    bins = defaultdict(list)
    for score, label in scored:
        bins[min(9, int(10 * score))].append((score, label))
    return sum(abs(sum(p - good for p, good in b)) for b in bins.values()) / len(scored)


def auroc(scored):
    bins = defaultdict(lambda: [0, 0])
    for score, label in scored:
        bins[score][int(label)] += 1
    negative = numerator = positives = 0
    for bad, good in (bins[p] for p in sorted(bins)):
        numerator += good * (negative + bad / 2)
        negative += bad
        positives += good
    return numerator / (negative * positives) if negative and positives else None


def pointing(items, method, gated=False):
    hits, chance, attributable = [], [], 0
    for row in items:
        if row["right"] or not any(not good for good in row["labels"].values()):
            continue
        attributable += 1
        pointer = row["pointer"] if gated else row["scores"][method][1]
        if pointer not in row["labels"]:
            continue
        hits.append(not row["labels"][pointer])
        chance.append(sum(not v for v in row["labels"].values()) / len(row["labels"]))
    return {"wrong_with_labelled_error": attributable, "eligible": len(hits),
            "hit": float(np.mean(hits)) if hits else None, "chance": float(np.mean(chance)) if hits else None}


def per_task(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    return groups


def full_metrics(items):
    mean = np.mean([r["right"] for r in items])
    errors = Counter(r["error"] for r in items if r["error"])
    costs = Counter()
    for row in items:
        costs.update(row["cost"])
    fs = [r["f1"] for r in items if r["f1"] is not None]
    return {"n": len(items), "groups": len({r["group"] for r in items}), "accuracy": float(mean),
            "accuracy_ci95": clustered_interval(items, [r["right"] for r in items]),
            "f1": float(np.mean(fs)) if fs else None, "errors": dict(errors),
            "cost_per_item": {k: v / len(items) for k, v in costs.items()}}


def study(items, methods, calibrate=False, policy=None):
    summary = {}
    for task, rows in per_task(items).items():
        cal, test = dev_split(rows) if calibrate else (None, rows)
        task_report = {"full": full_metrics(rows), "arms": {}}
        if policy:
            task_report["online"] = operating_point(rows, np.array([r["answered"] for r in rows]))
            task_report["online"]["pointing"] = pointing(rows, policy["method"], gated=True)
            task_report["online"]["halts"] = dict(Counter(r["stop"] for r in rows if r["stop"]))
            summary[task] = task_report
            continue
        for method in methods:
            values = [(score_of(r, method), r["right"]) for r in test if r["answered"] and score_of(r, method) is not None]
            entry = dict(aurc=aurc(test, method), raw_score_ece=ece(values), pointing=pointing(test, method))
            if cal:
                entry["calibration_n"] = len(cal)
                entry["assessment_n"] = len(test)
                entry["operating_points"] = {}
                for target in RISKS:
                    cutoff = threshold(cal, method, target)
                    accepted = np.array([selected(r, method, cutoff) for r in test])
                    entry["operating_points"][str(target)] = dict(
                        cutoff=cutoff, **operating_point(test, accepted))
            task_report["arms"][method] = entry
        units = {}
        for boundary in ("translation", "step"):
            units[boundary] = {}
            for method in ("code", "lexical", "own", "self_review", "cross", "verifier", "verifier_real"):
                scores = []
                for row in test:
                    for e in row["events"]:
                        if e["boundary"] != boundary or e["id"] not in row["labels"]:
                            continue
                        score = e["code"] if method == "code" else e["signals"].get(method)
                        if score is not None:
                            scores.append((float(score), row["labels"][e["id"]]))
                if scores:
                    units[boundary][method] = {"n": len(scores), "auroc": auroc(scores)}
        task_report["boundary"] = units
        summary[task] = task_report
    return summary


def paired_report(primary, baseline):
    common = {r["id"]: r for r in baseline}
    results = {}
    for task, rows in per_task(primary).items():
        other = per_task(baseline).get(task, [])
        if set(r["id"] for r in rows) != set(r["id"] for r in other):
            continue
        delta = [int(r["right"]) - int(common[r["id"]]["right"]) for r in rows]
        results[task] = {"n": len(rows), "accuracy_difference": float(np.mean(delta)),
                         "difference_ci95": clustered_interval(rows, delta),
                         "primary_only": delta.count(1), "baseline_only": delta.count(-1)}
    return results


def same_protocol(policy, manifest):
    if any(policy["protocol"][k] != manifest[k] for k in PROVENANCE_FIELDS):
        raise ValueError("The inference protocol differs from the calibrated policy")
    if policy["protocol"]["code"] != code_hashes():
        raise ValueError("The frozen protocol code has changed")


def freeze(folder, inputs, refs, holdout, holdout_refs, method, note, risk="0.1"):
    manifest, rows = load_run(folder, inputs, refs)
    public = read_json(inputs)
    if set(manifest["ids"]) != {r["id"] for r in public} or "policy_sha256" in manifest:
        raise ValueError("Calibration requires a complete ungated development run")
    if method not in available_methods(manifest) or method not in METHODS_ONLINE:
        raise ValueError(f"{method} is unavailable for an online policy on this run")
    test = read_json(holdout)
    keys = read_json(holdout_refs)
    if not test or len(test) != len(keys) or {r["id"] for r in test} != set(keys):
        raise ValueError("Holdout inputs and references have different IDs or are empty")
    if {r["id"] for r in public} & set(keys) or {signature(r) for r in public} & {signature(r) for r in test}:
        raise ValueError("The holdout overlaps the development inputs")
    if {r["group"] for r in rows} & {r["group"] for r in keys.values()}:
        raise ValueError("Underlying worlds or theories cross the development/holdout boundary")
    if set(r["task"] for r in test) - set(r["task"] for r in rows):
        raise ValueError("No development calibration data for a holdout task")
    if risk not in {str(r) for r in RISKS}:
        raise ValueError(f"Unknown primary risk: {risk}")
    policy = {"method": method, "risk": risk, "thresholds": {}, "final_thresholds": {}, "protocol": {k: manifest[k] for k in PROVENANCE_FIELDS},
              "development": {"inputs": sha256(inputs), "references": sha256(refs),
                              "predictions": sha256(folder / "outputs.json")},
              "holdout": {"inputs": sha256(holdout), "references": sha256(holdout_refs)},
              "split_provenance": note}
    for task, items in per_task(rows).items():
        policy["thresholds"][task] = {str(r): threshold(items, method, r) for r in RISKS}
        policy["final_thresholds"][task] = {str(r): threshold(items, "final", r) for r in RISKS}
    same_protocol(policy, manifest)
    return policy


def load_policy(path, manifest, inputs):
    policy = read_json(path)
    same_protocol(policy, manifest)
    if policy["holdout"]["inputs"] != sha256(inputs):
        raise ValueError("Inputs differ from the frozen holdout")
    return policy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("score", "freeze", "select-checkpoint"):
        parser = sub.add_parser(name)
        for arg in ("inputs", "references", "output"):
            parser.add_argument(f"--{arg}", required=True, type=Path)
        if name == "score":
            parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
            parser.add_argument("--calibrate", action="store_true")
            parser.add_argument("--policy", type=Path)
            parser.add_argument("--ungated", type=Path, help="Matched full execution on the frozen holdout")
        elif name == "select-checkpoint":
            parser.add_argument("--candidate", action="append", required=True, metavar="NAME=RUN=ADAPTER")
        else:
            for arg in ("run", "holdout-inputs", "holdout-references"):
                parser.add_argument(f"--{arg}", type=Path, required=True)
            parser.add_argument("--method", choices=METHODS_ONLINE, required=True)
            parser.add_argument("--split-provenance", required=True)
            parser.add_argument("--risk", choices=[str(r) for r in RISKS], required=True)
    args = cli.parse_args()
    if args.command == "freeze":
        result = freeze(args.run, args.inputs, args.references, args.holdout_inputs, args.holdout_references,
                        args.method, args.split_provenance, args.risk)
        if args.output.exists():
            raise ValueError("Keep the original freeze receipt. Choose a new output file.")
    elif args.command == "select-checkpoint":
        result = {"candidates": {}}
        expected = set(read_json(args.references))
        weight_paths = {}
        for spec in args.candidate:
            name, folder, weights = spec.split("=", 2)
            folder, weights = Path(folder), Path(weights)
            manifest, rows = load_run(folder, args.inputs, args.references)
            if set(manifest["ids"]) != expected or manifest.get("policy_sha256"):
                raise ValueError(f"{name}: checkpoint selection needs an ungated full development panel")
            if name in weight_paths or sha256(weights) not in manifest["adapters"].values():
                raise ValueError(f"{name}: duplicate candidate or weights differ from the run")
            accuracy = {task: float(np.mean([r["right"] for r in items])) for task, items in per_task(rows).items()}
            result["candidates"][name] = {"task_accuracy": accuracy, "macro_accuracy": float(np.mean(list(accuracy.values()))),
                                           "adapter_sha256": sha256(weights)}
            weight_paths[name] = weights
        winner = max(result["candidates"], key=lambda n: result["candidates"][n]["macro_accuracy"])
        result["selected"] = winner
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weight_paths[winner], args.output.with_suffix(".pt"))
    else:
        result = {"runs": {}, "paired_vs_first": {}}
        if args.ungated and not args.policy:
            raise ValueError("--ungated requires --policy")
        all_rows = {}
        for spec in args.run:
            name, path = spec.split("=", 1)
            if name in all_rows:
                raise ValueError(f"Duplicate arm: {name}")
            manifest, rows = load_run(Path(path), args.inputs, args.references)
            policy = None
            if args.policy:
                policy = load_policy(args.policy, manifest, args.inputs)
                if (policy["holdout"]["references"] != sha256(args.references)
                        or manifest.get("policy_sha256") != sha256(args.policy)
                        or manifest.get("risk") != policy["risk"]):
                    raise ValueError("The predictions and references must match the frozen policy")
                if set(manifest["ids"]) != set(read_json(args.references)):
                    raise ValueError("A confirmatory score requires the complete holdout")
            elif "policy_sha256" in manifest:
                raise ValueError("Provide the policy that produced this gated run")
            all_rows[name] = rows
            by_task = study(rows, available_methods(manifest), args.calibrate, policy)
            runtime = Path(path) / "runtime.json"
            result["runs"][name] = {"tasks": by_task, "macro_accuracy": float(np.mean(
                [entry["full"]["accuracy"] for entry in by_task.values()])), "risk": manifest.get("risk"),
                "runtime": read_json(runtime) if runtime.exists() else None}
            if args.ungated:
                full_manifest, full_rows = load_run(args.ungated, args.inputs, args.references)
                same_protocol(policy, full_manifest)
                if full_manifest["ids"] != manifest["ids"] or "policy_sha256" in full_manifest:
                    raise ValueError("Ungated execution must cover the same holdout without a policy")
                risk, method = manifest["risk"], policy["method"]
                for task, items in per_task(full_rows).items():
                    task_report = by_task[task]
                    task_report["ungated"] = full_metrics(items)
                    task_report["posthoc"] = {
                        m: dict(aurc=aurc(items, m), **operating_point(items, np.array(
                            [selected(r, m, cut) for r in items])))
                        for m, cut in ((method, policy["thresholds"][task][risk]),
                                      ("final", policy["final_thresholds"][task][risk]))
                    }
                    full_costs = task_report["ungated"]["cost_per_item"]
                    online_costs = task_report["full"]["cost_per_item"]
                    task_report["saved_per_item"] = {k: full_costs.get(k, 0) - online_costs.get(k, 0)
                        for k in ("generation_calls", "scoring_calls", "input_tokens", "output_tokens", "scored_tokens")}
                baseline_runtime = args.ungated / "runtime.json"
                result["runs"][name]["ungated_runtime"] = read_json(baseline_runtime) if baseline_runtime.exists() else None
        primary = next(iter(all_rows))
        for name in list(all_rows)[1:]:
            result["paired_vs_first"][f"{primary} - {name}"] = paired_report(all_rows[primary], all_rows[name])
    write_json(args.output, result)


if __name__ == "__main__":
    main()
