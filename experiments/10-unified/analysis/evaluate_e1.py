"""Freeze E1 checkpoint and repair choices on 250 fit questions, then score the other 250.

`split` and `select` are the checkpoint screens of the first dispatch (December 2). `combine` is that
dispatch's cross-scored comparison, kept for the record; it fixed the seed-17 decomposer and reader as
primary. The revised evaluation (FUTURE_EXPERIMENTS.md, E1, December 3) replaces it:

- `choose`: the reader is the better of the two seeds' selected readers on the fit half (from their
  selection receipts); then the decomposers U1, E1-b seed 17, E1-b seed 2 and E2-b are scored on the
  fit half with that reader, and the best is kept. Its peer is the other E1-b seed when it is an E1-b
  decomposer, otherwise the second best.
- `frozen`: the frozen 4B, reasoning first, on both halves.
- `arms`: with the chosen pair, on the fit half: greedy, a candidate-recall run (both seeds plus K = 4
  samples at every hop), two-candidate cross-scored selection, and the sampled fallback at thresholds
  0.70 / 0.85 / 0.95 (adopted only with the 2:1 repair rule). Then greedy, two-candidate, the adopted
  sampled fallback and U1 on the assessment half.
- `report`: the comparison, with candidate recall and the frozen 4B on the same questions.
"""
import argparse
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from slm_decomposition import stepsolve, unified, unified_eval as inference, unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json
from slm_decomposition.ladder import parallel
from slm_decomposition.panels import write_gz


def split(source, output):
    manifest = read_json(source / "manifest.json")
    public, refs = source / "inputs.json.gz", source / "references.json.gz"
    if (sha256(public), sha256(refs)) != (manifest["inputs_sha256"], manifest["references_sha256"]):
        raise ValueError("E1 panel no longer matches its receipt")
    cases = {row["id"]: row for row in read_json(public)}
    references = read_json(refs)
    fit, assessment = (set(manifest[name]) for name in ("fit", "assessment"))
    if len(fit) != 250 or len(assessment) != 250 or fit & assessment or fit | assessment != set(cases):
        raise ValueError("E1 fit and assessment allocation changed")
    for name in ("fit", "assessment"):
        ids = manifest[name]
        write_gz(output / name / "inputs.json.gz", [cases[id_] for id_ in ids])
        write_gz(output / name / "references.json.gz", {id_: references[id_] for id_ in ids})


def infer(panel, folder, *, translator=None, solver=None, peer_translator=None, peer_solver=None,
          whole=None, model="0.8b", cot=False, selector=None):
    args = SimpleNamespace(
        inputs=panel / "inputs.json.gz", output=folder, config=Path("configs/unified-translator.yaml"),
        model=model, arm="cot" if cot else ("direct" if whole else "hybrid"),
        translator=translator, solver=solver, whole_adapter=whole, peer_translator=peer_translator,
        peer_solver=peer_solver, verifier=None, verifier_real=None, self_review=False, policy=None, risk=None,
        keep=10, batch_size=8, limit=None, tasks=None, mixed_adapter_layouts=True, reject_caps=True,
    )
    inference.run(args, hop_selector=selector)
    return metrics.load_run(folder, args.inputs, panel / "references.json.gz")[1]


def select(args):
    panel = args.panels / "fit"
    eval_kwargs = {"translator": args.u1_translator, "solver": args.u1_solver}
    key = {"reader": "solver", "decomposer": "translator", "whole": "whole"}[args.role]
    scores = []
    if getattr(args, "cot", False):  # E1-d-CoT: the whole-question model trained on gold hop traces (make_e1_cot.py)
        if args.role != "whole":
            raise ValueError("--cot applies to the whole-question role only")
        eval_kwargs["cot"] = True
    for name, path in (("midpoint", args.midpoint), ("final", args.final)):
        eval_kwargs[key] = path
        rows = infer(panel, args.output / "fit" / name, **eval_kwargs)
        scores.append((name, path, metrics.full_metrics(rows)))
    name, path, _ = max(scores, key=lambda row: row[2]["accuracy"])
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = args.output / "selected.pt"
    shutil.copyfile(path, chosen)
    write_json(args.output / "selection.json", {
        "role": args.role, "selection_panel": sha256(panel / "inputs.json.gz"),
        "selected": name, "adapter_sha256": sha256(chosen),
        "candidates": {label: {**values, "adapter_sha256": sha256(weights)} for label, weights, values in scores},
    })
    eval_kwargs[key] = chosen
    rows = infer(args.panels / "assessment", args.output / "assessment", **eval_kwargs)
    write_json(args.output / "assessment.json", metrics.full_metrics(rows))


class HopSelector:
    def __init__(self, threshold):
        self.protocol = {"threshold": threshold, "k": 4, "code": sha256(Path(__file__))}
        self.log = {}  # read prompt -> candidate texts, for candidate recall

    def __call__(self, prompt, cap):
        def score(rows):
            distinct = {}
            for row in rows:
                if row.get("stop") != "cap" and unified.read_value(row["text"]):
                    distinct.setdefault(row["text"].strip(), row)
            return parallel(*(inference.checks("execution", "solver", prompt, row, {"peer_solver"})
                              for row in distinct.values()))

        pair = yield [inference.req(role, prompt, cap) for role in ("solver", "peer_solver")]
        candidates = yield from score(pair)
        attempts, extra = list(pair), []
        best = max(candidates, key=lambda pair_: pair_[0]["cross"], default=None)
        threshold = self.protocol["threshold"]
        if threshold > 0 and (best is None or best[0]["cross"] < threshold):
            extra = yield [
                stepsolve.request(("solver", "peer_solver")[sample % 2], prompt, cap, sample=sample)
                for sample in range(self.protocol["k"])
            ]
            attempts.extend(extra)
            candidates = yield from score(attempts)
            best = max(candidates, key=lambda pair_: pair_[0]["cross"], default=None)
        for _, trace in candidates:
            attempts.extend(trace)
        chosen = pair[0] if best is None else best[1][0]
        self.log[prompt] = {"pair": [usable(r) for r in pair], "samples": [usable(r) for r in extra],
                            "chosen": usable(chosen)}
        return chosen, attempts


def usable(row):
    return None if row.get("stop") == "cap" else unified.read_value(row["text"])


def hop_changes(candidate, baseline):
    prior = {row["id"]: row["labels"] for row in baseline}
    fixes = harms = paired = 0
    for row in candidate:
        labels = prior[row["id"]]
        for key, right in row["labels"].items():
            if key.startswith("step:") and key in labels:
                paired += 1
                fixes += right and not labels[key]
                harms += not right and labels[key]
    return {"paired_labelled_hops": paired, "repairs": fixes, "damages": harms}


def operating_points(fit, assessment, method):
    points = {}
    for risk in (0.10, 0.20):
        cutoff = metrics.threshold(fit, method, risk)
        accepted = np.array([metrics.selected(row, method, cutoff) for row in assessment])
        points[str(risk)] = {"cutoff": cutoff, **metrics.operating_point(assessment, accepted)}
    return {"aurc": metrics.aurc(assessment, method), "operating_points": points}


def aligned_hops(rows, refs, cases):
    values, retrieved = [], []
    for row in rows:
        reference = refs[row["id"]]
        for event in row["events"]:
            if event.get("op") != "read":
                continue
            index = int(event["id"].split("#")[-1]) - 1
            if index >= len(reference["hop_questions"]):
                continue
            question = reference["hop_questions"][index].split(": ", 1)[1]
            if metrics.normalize(question) != metrics.normalize(event["question"]):
                continue
            hop = reference["answer"]["hops"][index]
            values.append(metrics.token_f1(event["value"] or "", hop["answer"]))
            paragraphs = cases[row["id"]]["paragraphs"]
            retrieved.append(any(paragraphs[i]["idx"] == hop["support"] for i in event["retrieved"]))
    return {"aligned_hops": len(values), "hop_f1": float(np.mean(values)) if values else None,
            "support_recall": float(np.mean(retrieved)) if retrieved else None}


def combine(args):
    best = dict(translator=args.e1_translator, solver=args.e1_solver,
                peer_translator=args.peer_translator, peer_solver=args.peer_solver)
    u1 = dict(translator=args.u1_translator, solver=args.u1_solver)
    fit, assess = args.panels / "fit", args.panels / "assessment"
    base_fit = infer(fit, args.output / "fit" / "trained-greedy", **best)
    tested = {}
    for threshold in (0.0, 0.70, 0.85, 0.95):
        rows = infer(fit, args.output / "fit" / f"cross-{threshold}", selector=HopSelector(threshold), **best)
        tested[threshold] = {"accuracy": metrics.full_metrics(rows)["accuracy"], **hop_changes(rows, base_fit)}
    eligible = [(threshold, value) for threshold, value in tested.items()
                if value["repairs"] > 0 and value["repairs"] >= 2 * value["damages"]]
    chosen = max(eligible, key=lambda pair: (pair[1]["accuracy"], -pair[0]))[0] if eligible else None
    write_json(args.output / "policy.json", {"fit": sha256(fit / "inputs.json.gz"), "threshold": chosen,
                                           "k": 4, "fit_candidates": tested})
    base_assessment = infer(assess, args.output / "assessment" / "trained-greedy", **best)
    fit_4b = infer(fit, args.output / "fit" / "4b", model="4b", cot=True)
    rows = {"u1": infer(assess, args.output / "assessment" / "u1", **u1),
            "4b": infer(assess, args.output / "assessment" / "4b", model="4b", cot=True),
            "trained-greedy": base_assessment}
    if chosen is not None:
        rows["cross-selection"] = infer(assess, args.output / "assessment" / "cross-selection",
                                        selector=HopSelector(chosen), **best)
        base_fit = metrics.load_run(args.output / "fit" / f"cross-{chosen}", fit / "inputs.json.gz",
                                    fit / "references.json.gz")[1]
    primary = rows.get("cross-selection", base_assessment)
    references = read_json(assess / "references.json.gz")
    cases = {row["id"]: row for row in read_json(assess / "inputs.json.gz")}
    changes = hop_changes(primary, base_assessment)
    write_json(args.output / "comparison.json", {
        "arms": {name: {**metrics.full_metrics(values), **aligned_hops(values, references, cases)}
                 for name, values in rows.items()},
        "primary_vs_4b": metrics.paired_report(primary, rows["4b"]),
        "primary_vs_u1": metrics.paired_report(primary, rows["u1"]),
        "hop_changes": changes,
        "repair_guardrail_met": changes["repairs"] > 0 and changes["repairs"] >= 2 * changes["damages"],
        "verification": {method: operating_points(base_fit, primary, method) for method in ("final", "cross")},
        "4b_verification": operating_points(fit_4b, rows["4b"], "final"),
    })


# Revised evaluation (December 3). Every choice below reads only the fit half.
THRESHOLDS = (0.70, 0.85, 0.95)
RECALL = 1.01  # above every cross-score, so each hop also draws the K samples


def fit_accuracy(selection_dir):
    receipt = read_json(selection_dir / "selection.json")
    return receipt["candidates"][receipt["selected"]]["accuracy"]


def choose(args):
    """Pick the reader from the two seeds' selection receipts, then the decomposer on the fit half."""
    readers = [(name, Path(folder)) for name, folder in (spec.split("=", 1) for spec in args.reader_selection)]
    scored = [(fit_accuracy(folder), -i, name, folder) for i, (name, folder) in enumerate(readers)]
    scored.sort(reverse=True)
    reader, peer_reader = scored[0][3] / "selected.pt", scored[1][3] / "selected.pt"
    fit = args.panels / "fit"
    decomposers = [(name, Path(path)) for name, path in (spec.split("=", 1) for spec in args.decomposer)]
    results = []
    for i, (name, path) in enumerate(decomposers):
        rows = infer(fit, args.output / "fit" / f"decomposer-{name}", translator=path, solver=reader)
        results.append((metrics.full_metrics(rows)["accuracy"], -i, name, path))
    results.sort(reverse=True)
    best = results[0]
    pairs = {"e1b-s17": "e1b-s2", "e1b-s2": "e1b-s17"}
    by_name = {name: path for _, _, name, path in results}
    peer = pairs[best[2]] if best[2] in pairs else results[1][2]
    choice = {
        "fit": sha256(fit / "inputs.json.gz"),
        "readers": {name: {"fit_accuracy": acc, "path": str(folder / "selected.pt")} for acc, _, name, folder in scored},
        "reader": str(reader), "peer_reader": str(peer_reader),
        "decomposers": {name: {"fit_accuracy": acc, "path": str(path), "sha256": sha256(path)} for acc, _, name, path in results},
        "decomposer": best[2], "peer_decomposer": peer,
        "translator": str(best[3]), "peer_translator": str(by_name[peer]),
        "reader_sha256": sha256(reader), "peer_reader_sha256": sha256(peer_reader),
    }
    write_json(args.output / "choice.json", choice)
    print(choice["decomposer"], choice["peer_decomposer"], choice["reader"])


def frozen(args):
    for half in ("fit", "assessment"):
        infer(args.panels / half, args.output / half / "4b", model="4b", cot=True)


def read_prompt(event, case, values):
    answers = {int(i[1:]): str(values[i]) for i in event["inputs"]}
    question = unified.substitute(event["question"], answers)
    paragraphs = [case["paragraphs"][i] for i in event["retrieved"]]
    return unified.child_prompt(None, [unified.paragraph_text(p) for p in paragraphs], question, unified.READ)


def candidate_recall(rows, panel, log):
    """For every gold-aligned hop: is the greedy, the chosen, either seed's, or any candidate right (F1 >= 0.8)?"""
    references = read_json(panel / "references.json.gz")
    cases = {row["id"]: row for row in read_json(panel / "inputs.json.gz")}
    counts = dict(hops=0, logged=0, greedy=0, chosen=0, pair_any=0, any=0, candidates=0)
    for row in rows:
        reference, case = references[row["id"]], cases[row["id"]]
        values = {e["id"].split(":", 1)[1]: e.get("value") for e in row["events"] if e["boundary"] == "step"}
        for event in row["events"]:
            if event.get("op") != "read":
                continue
            index = int(event["id"].split("#")[-1]) - 1
            if index >= len(reference["hop_questions"]):
                continue
            if metrics.normalize(reference["hop_questions"][index].split(": ", 1)[1]) != metrics.normalize(event["question"]):
                continue
            counts["hops"] += 1
            entry = log.get(read_prompt(event, case, values))
            if entry is None:
                continue
            gold = reference["answer"]["hops"][index]["answer"]
            right = lambda value: value is not None and metrics.token_f1(value, gold) >= 0.8
            pool = [*entry["pair"], *entry["samples"]]
            counts["logged"] += 1
            counts["greedy"] += right(entry["pair"][0])
            counts["chosen"] += right(entry["chosen"])
            counts["pair_any"] += any(map(right, entry["pair"]))
            counts["any"] += any(map(right, pool))
            counts["candidates"] += len({v for v in pool if v})
    n = max(1, counts["logged"])
    return {**counts, **{f"{k}_rate": counts[k] / n for k in ("greedy", "chosen", "pair_any", "any")},
            "mean_distinct_candidates": counts["candidates"] / n}


def arms(args):
    choice = read_json(args.choice)
    best = dict(translator=Path(choice["translator"]), solver=Path(choice["reader"]),
                peer_translator=Path(choice["peer_translator"]), peer_solver=Path(choice["peer_reader"]))
    fit, assess = args.panels / "fit", args.panels / "assessment"
    greedy_fit = infer(fit, args.output / "fit" / "greedy", **best)
    recall_selector = HopSelector(RECALL)
    recall_rows = infer(fit, args.output / "fit" / "recall", selector=recall_selector, **best)
    two = HopSelector(0.0)
    two_fit = infer(fit, args.output / "fit" / "two-candidate", selector=two, **best)
    sampled = {}
    for threshold in THRESHOLDS:
        selector = HopSelector(threshold)
        rows = infer(fit, args.output / "fit" / f"sampled-{threshold}", selector=selector, **best)
        sampled[threshold] = {"accuracy": metrics.full_metrics(rows)["accuracy"], **hop_changes(rows, greedy_fit),
                              "recall": candidate_recall(rows, fit, selector.log)}
    eligible = [(t, v) for t, v in sampled.items() if v["repairs"] > 0 and v["repairs"] >= 2 * v["damages"]]
    chosen = max(eligible, key=lambda pair: (pair[1]["accuracy"], -pair[0]))[0] if eligible else None
    fit_arms = {"greedy": metrics.full_metrics(greedy_fit)["accuracy"],
                "two-candidate": {"accuracy": metrics.full_metrics(two_fit)["accuracy"], **hop_changes(two_fit, greedy_fit)}}
    write_json(args.output / "policy.json", {
        "fit": sha256(fit / "inputs.json.gz"), "choice": choice, "sampled_threshold": chosen, "k": 4,
        "fit_arms": fit_arms, "fit_sampled": {str(t): v for t, v in sampled.items()},
        "fit_recall": candidate_recall(recall_rows, fit, recall_selector.log),
        "fit_two_candidate_recall": candidate_recall(two_fit, fit, two.log)})
    infer(assess, args.output / "assessment" / "greedy", **best)
    selector = HopSelector(0.0)
    rows = infer(assess, args.output / "assessment" / "two-candidate", selector=selector, **best)
    recalls = {"two-candidate": candidate_recall(rows, assess, selector.log)}
    if chosen is not None:
        selector = HopSelector(chosen)
        rows = infer(assess, args.output / "assessment" / "sampled", selector=selector, **best)
        recalls["sampled"] = candidate_recall(rows, assess, selector.log)
    infer(assess, args.output / "assessment" / "u1", translator=args.u1_translator, solver=args.u1_solver)
    write_json(args.output / "assessment-recall.json", recalls)


def report(args):
    policy = read_json(args.arms / "policy.json")
    fit, assess = args.panels / "fit", args.panels / "assessment"
    load = lambda folder, panel: metrics.load_run(folder, panel / "inputs.json.gz", panel / "references.json.gz")[1]
    rows = {name: load(args.arms / "assessment" / name, assess)
            for name in ("greedy", "two-candidate", "sampled", "u1") if (args.arms / "assessment" / name).exists()}
    rows["4b"] = load(args.frozen / "assessment" / "4b", assess)
    fit_rows = {"greedy": load(args.arms / "fit" / "greedy", fit), "two-candidate": load(args.arms / "fit" / "two-candidate", fit)}
    # Primary arm: the best fit accuracy among the arms that meet the 2:1 repair rule on the fit half (greedy always does).
    options = [("greedy", policy["fit_arms"]["greedy"])]
    two = policy["fit_arms"]["two-candidate"]
    if two["repairs"] > 0 and two["repairs"] >= 2 * two["damages"]:
        options.append(("two-candidate", two["accuracy"]))
    if policy["sampled_threshold"] is not None:
        options.append(("sampled", policy["fit_sampled"][str(policy["sampled_threshold"])]["accuracy"]))
        fit_rows["sampled"] = load(args.arms / "fit" / f"sampled-{policy['sampled_threshold']}", fit)
    primary = max(options, key=lambda pair: pair[1])[0]
    references = read_json(assess / "references.json.gz")
    cases = {row["id"]: row for row in read_json(assess / "inputs.json.gz")}
    learned = [n for n in ("greedy", "two-candidate", "sampled") if n in rows]
    write_json(args.output / "comparison.json", {
        "primary": primary, "primary_rule": "best fit accuracy among arms meeting the 2:1 repair rule on fit",
        "choice": policy["choice"], "fit_arms": policy["fit_arms"], "sampled_threshold": policy["sampled_threshold"],
        "fit_recall": policy["fit_recall"], "assessment_recall": read_json(args.arms / "assessment-recall.json"),
        "arms": {name: {**metrics.full_metrics(values), **aligned_hops(values, references, cases)} for name, values in rows.items()},
        "vs_4b": {name: metrics.paired_report(rows[name], rows["4b"]) for name in learned},
        "vs_u1": {name: metrics.paired_report(rows[name], rows["u1"]) for name in learned},
        "hop_changes_vs_greedy": {name: hop_changes(rows[name], rows["greedy"]) for name in learned if name != "greedy"},
        "verification": {method: operating_points(fit_rows[primary], rows[primary], method) for method in ("final", "cross")},
        "4b_verification": operating_points(load(args.frozen / "fit" / "4b", fit), rows["4b"], "final"),
    })
    print("primary:", primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    panels = sub.add_parser("split")
    panels.add_argument("--source", type=Path, required=True)
    panels.add_argument("--output", type=Path, required=True)
    for name in ("select", "combine"):
        command = sub.add_parser(name)
        for option in ("panels", "output", "u1-translator", "u1-solver"):
            command.add_argument(f"--{option}", type=Path, required=True)
        if name == "select":
            command.add_argument("--role", choices=("reader", "decomposer", "whole"), required=True)
            for option in ("midpoint", "final"):
                command.add_argument(f"--{option}", type=Path, required=True)
            command.add_argument("--cot", action="store_true", help="whole role trained reasoning-first")
        else:
            for option in ("e1-translator", "e1-solver", "peer-translator", "peer-solver"):
                command.add_argument(f"--{option}", type=Path, required=True)
    command = sub.add_parser("choose")
    for option in ("panels", "output"):
        command.add_argument(f"--{option}", type=Path, required=True)
    command.add_argument("--reader-selection", action="append", required=True, metavar="NAME=DIR")
    command.add_argument("--decomposer", action="append", required=True, metavar="NAME=ADAPTER")
    command = sub.add_parser("frozen")
    for option in ("panels", "output"):
        command.add_argument(f"--{option}", type=Path, required=True)
    command = sub.add_parser("arms")
    for option in ("panels", "output", "choice", "u1-translator", "u1-solver"):
        command.add_argument(f"--{option}", type=Path, required=True)
    command = sub.add_parser("report")
    for option in ("panels", "output", "arms", "frozen"):
        command.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    commands = {"select": select, "combine": combine, "choose": choose, "frozen": frozen, "arms": arms, "report": report}
    if args.command == "split":
        split(args.source, args.output)
    else:
        commands[args.command](args)
