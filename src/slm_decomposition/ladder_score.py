"""Score a sealed ladder run, and combine panels for the pre-registered hypothesis tests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from .common import load_config, read_json, sha256, write_json
from .ladder_roles import chunk_spans
from .prompts import plan_slots
from .score import contrast
from .source_check import parse_fact


def load_run(directory):
    directory = Path(directory)
    done = read_json(directory / "completed.json")
    if done["outputs_sha256"] != sha256(directory / "outputs.json"):
        raise ValueError("Output digest does not match the completion receipt")
    if done["manifest_sha256"] != sha256(directory / "manifest.json"):
        raise ValueError("Manifest changed after the run was sealed")
    records = {}
    for line in (directory / "generations.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            records[row["key"]] = row
    return read_json(directory / "manifest.json"), read_json(directory / "outputs.json"), records


LINE = re.compile(r"^S(\d+):\s*([A-Za-z][\w'’-]*)\s*=\s*(.+?)\s*$")
STEP = re.compile(r"^([A-Za-z][\w'’-]*)\s+(-?\d+)\s*([+-])\s*(\d+)\s*=\s*(-?\d+)\b")
BASE = re.compile(r"^(-?\d+)\b")


def classify_trace(case, trace, child):
    """First error type in an original-ID trace, judged against the gold chain; None if correct.

    direction: right statement and size, wrong sign. increment: wrong size. citation: the cited
    statement does not relate the named people. carry: a correct step from a wrong earlier amount.
    arithmetic: a wrong sum. format: a line that is not a step. missing: an uncited chain statement.
    value: correct lines but a wrong final value.
    """
    lines = case["document"].splitlines()
    gold = {h.casefold(): v for h, v in zip(child["holders"], child["values"])}
    cited = set()
    for line in trace.splitlines():
        if line.lower().startswith("value"):
            continue
        m = LINE.match(line.strip())
        if not m:
            return "format"
        index, new, body = int(m[1]), m[2].casefold(), m[3]
        fact = parse_fact(lines[index - 1]) if 1 <= index <= len(lines) else None
        if fact is None:
            return "citation"
        cited.add(index)
        if fact.other is None:
            base = BASE.match(body)
            if not base or new != fact.subject:
                return "citation" if base else "format"
            if int(base[1]) != fact.amount:
                return "increment"
            continue
        step = STEP.match(body)
        if not step:
            return "format"
        old, before, sign, size, after = step[1].casefold(), int(step[2]), step[3], int(step[4]), int(step[5])
        if {new, old} != {fact.subject, fact.other}:
            return "citation"
        true = fact.amount if new == fact.subject else -fact.amount
        delta = size if sign == "+" else -size
        if size != abs(true):
            return "increment"
        if delta != true:
            return "direction"
        if before != gold.get(old):
            return "carry"
        if before + delta != after:
            return "arithmetic"
    if set(child["path"]) - cited:
        return "missing"
    final = re.search(r"Value:\s*\S+\s*=\s*(-?\d+)", trace)
    if not final or int(final[1]) != child["value"]:
        return "value"
    return None


def agreement(rows, references, pair, size):
    """How often text and program versions of the same chunk agree, and how accurate they are then."""
    first, second = pair
    counts = Counter()
    for row in rows:
        reference = references[row["id"]]
        a, b = row.get(first), row.get(second)
        if not a or not b or "operands" not in a or "operands" not in b:
            continue
        for owner, x, y in zip([o for o, _ in plan_slots(a["plan"])], a["operands"], b["operands"]):
            child = child_for(reference, owner)
            if child is None:
                continue
            spans = chunk_spans(len(child["path"]) - 1, size)
            for m, (u, v) in enumerate(zip(x["carries"], y["carries"])):
                if u is None or v is None:
                    counts["one_missing"] += 1
                    continue
                gold = child["values"][spans[m][1]]
                key = "agree" if u == v else "disagree"
                counts[key] += 1
                counts[f"{key}_{first}_correct"] += u == gold
                counts[f"{key}_{second}_correct"] += v == gold
    return dict(counts)


def child_for(reference, owner):
    return next((c for c in reference["children"] if owner and c["name"].casefold() == owner.casefold()), None)


def decomposed_metrics(result, reference, chunk_updates, stats, case=None):
    owners = [owner for owner, _ in plan_slots(result["plan"])]
    exact_all = True
    for owner, route, operand in zip(owners, result["routes"], result["operands"]):
        child = child_for(reference, owner)
        if case is not None and child is not None and route["path"] == child["path"]:
            stats[f"trace_error:{classify_trace(case, operand['trace'], child) or 'none'}"] += 1
        stats["route_operands"] += 1
        if route["error"]:
            stats[f"route_error:{route['error']}"] += 1
        stats["router_calls"] += route["router_calls"]
        exact = child is not None and route["path"] == child["path"]
        stats["route_exact"] += exact
        exact_all &= exact
        stats["endpoints_correct"] += child is not None and operand["endpoint"] == child["value"]
        if not exact:
            continue
        spans = chunk_spans(len(child["path"]) - 1, chunk_updates)
        for m, carry in enumerate(operand["carries"]):
            stats[f"handoff{m + 1}_attempted"] += 1
            stats[f"handoff{m + 1}_correct"] += carry == child["values"][spans[m][1]]
        for event in operand["events"]:
            if "replaced" in event:
                stats["carry_replacements"] += 1
                good = child["values"][spans[event["chunk"]][1]]
                stats["carry_replacements_correct"] += event["replaced"][1] == good
            if "check" not in event:
                continue
            start, end = spans[event["chunk"]]
            local = (child["values"][end] if event["carry_in"] is None
                     else event["carry_in"] + child["values"][end] - child["values"][start])
            wrong = event["first_value"] != local
            check = event["check"]
            if check is None:
                stats["verify_unparsed"] += 1
                continue
            flagged = check[0] != "valid"
            stats["verify_" + {(True, True): "flag_wrong", (True, False): "flag_right",
                               (False, True): "pass_wrong", (False, False): "pass_right"}[(flagged, wrong)]] += 1
            if event["retried"]:
                stats["retries"] += 1
                stats["retry_repairs"] += wrong and event["final_value"] == local
                stats["retry_regressions"] += (not wrong) and event["final_value"] != local
    stats["route_complete_questions"] += exact_all


def summarize(manifest, rows, records, references, settings, cases=None):
    conditions = manifest["conditions"]
    stats = {name: Counter() for name in conditions}
    flags = defaultdict(list)
    accepted = defaultdict(list)
    signs = []
    for row in rows:
        reference = references[row["id"]]
        signs.append(reference["sign"])
        for name in conditions:
            result, bucket = row[name], stats[name]
            condition = settings["conditions"][name]
            correct = result["answer"] == reference["answer"]
            flags[name].append(correct)
            bucket["n"] += 1
            bucket["correct"] += correct
            bucket["valid"] += result["answer"] is not None
            bucket[f"correct_{reference['sign']}"] += correct
            bucket[f"n_{reference['sign']}"] += 1
            if result.get("accepted") is not None:
                accepted[name].append(bool(result["accepted"]))
                bucket["accepted"] += bool(result["accepted"])
                bucket["accepted_correct"] += bool(result["accepted"]) and correct
                bucket["accepted_wrong"] += bool(result["accepted"]) and not correct
            calls = [records[key] for key in result["calls"]]
            bucket["calls"] += len(calls)
            bucket["input_tokens"] += sum(c["input_tokens"] for c in calls)
            bucket["output_tokens"] += sum(c["output_tokens"] for c in calls)
            bucket["batch_seconds"] += sum(c["amortized_seconds"] for c in calls)
            bucket["cap_hits"] += sum(c["stop"] == "cap" for c in calls)
            if "kind" not in condition:
                size = settings["chunk_updates"] if condition.get("chunks", True) else 10 ** 6
                decomposed_metrics(result, reference, size, bucket, (cases or {}).get(row["id"]))
    out = {}
    for name, bucket in stats.items():
        summary = dict(bucket)
        summary["accuracy"] = bucket["correct"] / bucket["n"]
        if name in accepted:
            summary["coverage"] = bucket["accepted"] / bucket["n"]
            summary["selective_accuracy"] = bucket["accepted_correct"] / bucket["accepted"] if bucket["accepted"] else None
        out[name] = summary
    masks = {name: np.array(f, dtype=np.int8) for name, f in flags.items()}
    gates = {name: np.array(a, dtype=np.int8) for name, a in accepted.items()}
    return out, masks, gates, signs


def hypothesis_tests(masks, gates, analysis, panel):
    """Raw results for every hypothesis registered on this panel."""
    n = len(next(iter(masks.values())))
    draws = np.random.default_rng(analysis["bootstrap_seed"]).integers(0, n, size=(analysis["bootstrap_draws"], n))
    results = {}
    for name, h in analysis["hypotheses"].items():
        if h["panel"] != panel:
            continue
        if h["test"] in ("superiority", "noninferiority", "difference"):
            if h["first"] not in masks or h["second"] not in masks:
                continue
            result = contrast(masks[h["first"]], masks[h["second"]], draws)
            if h["test"] == "difference":  # two-sided; the direction is reported either way
                result["p"] = result["exact_p"]
            elif h["test"] == "noninferiority":
                deltas = (masks[h["first"]] - masks[h["second"]])[draws].mean(axis=1) * 100
                result["p"] = float(np.mean(deltas <= h["margin_pp"]))
                result["margin_pp"] = h["margin_pp"]
            else:
                result["p"] = result["exact_p"] if result["delta_pp"] > 0 else 1.0
        else:
            if h["gated"] not in gates or h["reference"] not in masks:
                continue
            gate, right, reference = gates[h["gated"]], masks[h["gated"]], masks[h["reference"]]
            accepted = gate[draws].sum(axis=1)
            selective = np.where(accepted > 0, (gate * right)[draws].sum(axis=1) / np.maximum(accepted, 1), 0)
            differences = (selective - reference[draws].mean(axis=1)) * 100
            coverage = float(gate.mean())
            result = {"coverage": coverage,
                      "selective_accuracy": float((gate * right).sum() / max(gate.sum(), 1)),
                      "reference_accuracy": float(reference.mean()),
                      "delta_pp": float(np.mean(differences)),
                      "ci95_pp": np.quantile(differences, [0.025, 0.975]).tolist(),
                      "p": float(np.mean(differences <= 0)) if coverage >= h["min_coverage"] else 1.0,
                      "min_coverage": h["min_coverage"]}
        result.update(test=h["test"], panel=panel, family=h["family"])
        results[name] = result
    return results


def holm(results, alpha):
    """Holm correction applied separately within each registered family."""
    families = defaultdict(list)
    for name, result in results.items():
        families[result["family"]].append(name)
    for names in families.values():
        ordered = sorted(names, key=lambda name: results[name]["p"])
        running = 0.0
        for rank, name in enumerate(ordered):
            running = max(running, min(1.0, (len(ordered) - rank) * results[name]["p"]))
            results[name]["holm_p"] = running
            results[name]["supported"] = running < alpha
    return results


def score(run_directory, references_path, config_path, panel, inputs_path=None):
    settings = load_config(config_path)["ladder"]
    manifest, rows, records = load_run(run_directory)
    references = read_json(references_path)
    if [row["id"] for row in rows] != manifest["ids"] or not set(manifest["ids"]) <= references.keys():
        raise ValueError("Outputs, manifest and reference key do not cover the same questions")
    cases = None
    if inputs_path is not None:
        if sha256(inputs_path) != manifest["inputs_sha256"]:
            raise ValueError("These public inputs are not the ones the run used")
        cases = {case["id"]: case for case in read_json(inputs_path)}
    summary, masks, gates, _ = summarize(manifest, rows, records, references, settings, cases)
    tests = hypothesis_tests(masks, gates, settings["analysis"], panel)
    pairs = settings["analysis"].get("agreement", [])
    result = {"panel": panel, "n": len(rows), "conditions": summary, "hypotheses_raw": tests,
              "agreement": {f"{a}_vs_{b}": agreement(rows, references, (a, b), settings["chunk_updates"]) for a, b in pairs
                            if a in manifest["conditions"] and b in manifest["conditions"]}}
    write_json(Path(run_directory) / "ladder_scores.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ladder.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="Score one sealed run")
    one.add_argument("--run", type=Path, required=True)
    one.add_argument("--references", type=Path, required=True)
    one.add_argument("--panel", required=True, help="Panel name, e.g. D8 or D16")
    one.add_argument("--inputs", type=Path, help="Public inputs of the run, for error-type classification")
    both = sub.add_parser("combine", help="Holm-adjust the primary hypotheses across scored panels")
    both.add_argument("scores", type=Path, nargs="+")
    both.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = score(args.run, args.references, args.config, args.panel, args.inputs)
        for name, c in result["conditions"].items():
            extra = f"  coverage {c['coverage']:.3f}" if "coverage" in c else ""
            print(f"{name:5s} {c['correct']:4d}/{c['n']}  acc {c['accuracy']:.4f}{extra}")
    else:
        analysis = load_config(args.config)["ladder"]["analysis"]
        tests = {}
        for path in args.scores:
            for name, result in read_json(path)["hypotheses_raw"].items():
                if name in tests:
                    raise ValueError(f"{name} was scored on more than one panel")
                tests[name] = result
        missing = set(analysis["hypotheses"]) - tests.keys()
        write_json(args.output, {"hypotheses": holm(tests, analysis["alpha"]), "missing": sorted(missing)})
        print(json.dumps({k: (v["holm_p"], v["supported"]) for k, v in tests.items()}, indent=1))


if __name__ == "__main__":
    main()
