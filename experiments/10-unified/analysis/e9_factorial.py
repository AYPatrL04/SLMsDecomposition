"""Independent E9 paired-world panel and matched representation × preceding-context factorial."""
import argparse
from collections import Counter
import gc
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from slm_decomposition import action_fields as action, fuzzy, stepsolve, unified as u, unified_eval as infer
from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger
from slm_decomposition.panels import write_gz


DEPTHS = (8, 12, 16, 24)
CELLS = ("equation-target", "equation-window", "action-target", "action-window")
NAMES = sorted(fuzzy.MALE | fuzzy.FEMALE)
CAP = 128
CHUNK = 16
DEFINITIONS = (
    "'X would need N more units to match Y' and 'X is N units short of Y' mean X has N fewer. "
    "'X has N units more than Y' means X has N more. 'Y has N units fewer than X' means X has N more."
)
ACTION_EXAMPLE = (
    "For 'Mia would need 12 more mugs to match Charlotte.' write "
    'Action: {"subject":"Mia","other":"Charlotte","phrase":"to match","amount":12,"unit":"mugs"}. '
    "Omit the period after the JSON object. Use phrases 'more', 'fewer', 'short of' or 'to match'."
)
# Matched to ACTION_EXAMPLE (December 4): the same worked sentence, the same "only the line after 'Sentence:'"
# scope rule and an explicit one-line output, so the two representations differ only in what they write.
# The 8-item pilot without it failed on format (stray 'None' lines, earlier sentences re-translated), not sign.
# Second pass (same day): the 4B still answered 'None' for sentences already in canonical form and repeated the
# earlier sentence in the window cells, so the scope wording now mirrors the action instruction.
EQUATION_EXAMPLE = (
    "Extract facts only from the line after 'Sentence:'; never repeat facts from the earlier sentences. "
    "A sentence that is already a canonical statement is copied unchanged. "
    "For 'Mia would need 12 more mugs to match Charlotte.' write Mia has 12 mugs fewer than Charlotte. "
    "Write only the canonical statement lines, each ending with a period, with no other text."
)


def render(subject, reference, amount, unit, form):
    if reference is None:
        canonical = fuzzy.canonical_statement(subject, amount, unit, None)
        return canonical, canonical, action.Action(subject, None, None, amount, unit).target()
    size = abs(amount)
    if amount < 0 and form % 3 == 0:
        text, phrase = f"{subject} would need {size} more {unit} to match {reference}.", "to match"
    elif amount < 0 and form % 3 == 1:
        text, phrase = f"{subject} is {size} {unit} short of {reference}.", "short of"
    else:
        phrase = "more" if amount > 0 else "fewer"
        text = f"{subject} has {size} {unit} {phrase} than {reference}."
    canonical = fuzzy.canonical_statement(subject, amount, unit, reference)
    return text, canonical, action.Action(subject, reference, phrase, size, unit).target()


def build(args):
    rng = random.Random(27419)
    inputs, refs = [], {}
    for i in range(128):
        depth = DEPTHS[i % len(DEPTHS)]
        people = rng.sample(NAMES, depth + 2)
        unit = rng.choice(["mugs", "plates", "pencils", "buttons", "cards"])
        start = rng.randint(200, 370)
        deltas = [rng.choice((-1, 1)) * rng.randint(1, 13) for _ in range(depth)]
        switch = rng.randrange(depth)
        forms = [rng.randrange(3) for _ in deltas]
        order = list(range(depth + 2))
        rng.shuffle(order)
        question = fuzzy.canonical_question(unit, people[depth], people[0], 1)
        for v in (0, 1):
            shifts = [(-d if v and j == switch else d) for j, d in enumerate(deltas)]
            units = [render(people[0], None, start, unit, 0)]
            units.extend(render(people[j + 1], people[j], shift, unit, forms[j]) for j, shift in enumerate(shifts))
            units.append(render(people[-1], None, 7, "spoons", 0))
            chosen = [units[j] for j in order]
            id_ = f"e9-{i:03}-{v}"
            public = {"id": id_, "sentences": [r[0] for r in chosen], "question": question, "depth": depth}
            canonical = [r[1] for r in chosen]
            literal = [r[2] for r in chosen]
            if any(action.parse(a).canonical() != g for a, g in zip(literal, canonical, strict=True)):
                raise ValueError(f"Action/canonical interpreter disagreement: {id_}")
            answer = fuzzy.solve_translation(canonical, question)
            if answer is None or int(answer) != sum(shifts):
                raise ValueError(f"Oracle execution mismatch: {id_}: {answer}")
            inputs.append(public)
            refs[id_] = {"group": f"world-{i:03}", "answer": int(answer), "equations": canonical,
                         "actions": literal, "intervention_index": order.index(switch + 1)}
    for i in range(0, len(inputs), 2):
        a, b = inputs[i:i + 2]
        left, right = refs[a["id"]], refs[b["id"]]
        if left["answer"] == right["answer"] or sum(x != y for x, y in zip(a["sentences"], b["sentences"])) != 1:
            raise ValueError("A paired world must change one statement and the correct final answer")
    for name, data in (("inputs", inputs), ("references", refs)):
        write_gz(args.panels / f"{name}.json.gz", data)
    write_json(args.panels / "manifest.json", {"worlds": 128, "items": len(inputs), "seed": 27419,
               "depths": DEPTHS, "inputs_sha256": sha256(args.panels / "inputs.json.gz"),
               "references_sha256": sha256(args.panels / "references.json.gz"),
               "code_sha256": sha256(Path(__file__))})


def prompts(case, cell):
    kind, scope = cell.split("-")
    for i, sentence in enumerate(case["sentences"]):
        preceding = case["sentences"][max(0, i - 1):i] if scope == "window" else []
        canonical = fuzzy.translation_prompt(preceding, sentence)
        body = (action.prompt(canonical) + " " + ACTION_EXAMPLE) if kind == "action" else canonical + " " + EQUATION_EXAMPLE
        yield u.translation_prompt("quantity", body + " " + DEFINITIONS), u.translation_prompt("quantity", canonical)


def translate(case, cell):
    questions = list(prompts(case, cell))
    records = yield [infer.req("producer", prompt, CAP) for prompt, _ in questions]
    claims = []
    for (prompt, canonical_prompt), record in zip(questions, records, strict=True):
        text = record["text"].strip()
        parsed = None
        if record["stop"] != "cap":
            if cell.startswith("action-"):
                obj = action.parse(text)
                parsed = obj.canonical() if obj else None
            else:
                parsed = text if u.parse_line(text).kind == "quantity" else None
        claims.append({"raw": text, "equation": parsed, "prompt": canonical_prompt, "capped": record["stop"] == "cap"})
    answer = None if any(c["equation"] is None for c in claims) else fuzzy.solve_translation(
        [c["equation"] for c in claims], case["question"])
    return {"claims": claims, "answer": int(answer) if answer is not None else None, "generation_cost": infer.resources(records)}


def score_claims(case, produced):
    specs = []
    for i, claim in enumerate(produced["claims"]):
        equation = claim["equation"]
        if equation is not None:
            prompt = ("Use only the evidence sentence to judge the equation. Reply supported, refuted, or insufficient.\n"
                      f"Evidence: {case['sentences'][i]}\nEquation: {equation}")
            specs.append((i, [infer.req(role, claim["prompt"], 0, (equation,)) for role in ("translator", "peer_translator")]
                             + [infer.req("judge", prompt, 0, ("supported", "refuted", "insufficient"))]))
    records = yield [r for _, requests in specs for r in requests]
    for j, (i, _) in enumerate(specs):
        own, peer, judge = records[3 * j:3 * j + 3]
        point = produced["claims"][i]
        point["cross"] = float(np.exp(np.mean([r["choice_logprobs"][0] / r["choice_tokens"][0] for r in (own, peer)])))
        point["discrete"] = ("supported", "refuted", "insufficient")[int(np.argmax(judge["choice_logprobs"]))]
    produced["scoring_cost"] = infer.resources(records)
    return produced


def run_tasks(cases, runner, ledger, program):
    outputs = {}
    for i in range(0, len(cases), CHUNK):
        part = cases[i:i + CHUNK]
        outputs.update(stepsolve.drive({(case["id"], cell): program(case, cell) for case in part for cell in CELLS}, runner, ledger))
        print(f"{min(i + CHUNK, len(cases))}/{len(cases)} items", flush=True)
    return outputs


def summarize(cases, refs, outputs):
    final, fidelity, spans = {}, {}, {}
    cell_report = {}
    for cell in CELLS:
        final[cell], fidelity[cell], spans[cell] = [], [], []
        literal, rank_rows = [], []
        generation_cost, scoring_cost = Counter(), Counter()
        for case in cases:
            id_ = case["id"]
            row, ref = outputs[id_, cell], refs[id_]
            right = row["answer"] == ref["answer"]
            final[cell].append(right)
            generation_cost.update(row["generation_cost"])
            scoring_cost.update(row["scoring_cost"])
            scores = [claim["cross"] for claim in row["claims"] if "cross" in claim]
            all_supported = len(scores) == len(row["claims"]) and all(
                claim.get("discrete") == "supported" for claim in row["claims"])
            rank_rows.append({"group": ref["group"], "answered": row["answer"] is not None, "right": right,
                              "scores": {"cross": (min(scores) if scores else None, None)},
                              "accepted": row["answer"] is not None and all_supported})
            hits = []
            for claim, equation, gold_action in zip(row["claims"], ref["equations"], ref["actions"], strict=True):
                valid = claim["equation"] is not None
                hit = valid and fuzzy.sentence_correct(claim["equation"], [equation])
                hits.append(hit)
                if cell.startswith("action-"):
                    literal.append(valid and action.parse(claim["raw"]) == action.parse(gold_action))
                if valid:
                    spans[cell].append((claim["cross"], hit, claim["discrete"]))
            fidelity[cell].append(float(np.mean(hits)))
        scored = spans[cell]
        claims = sum(len(c["sentences"]) for c in cases)
        values = [(score, hit) for score, hit, _ in scored]
        accepted = [hit for _, hit, verdict in scored if verdict == "supported"]
        cell_report[cell] = {"accuracy": float(np.mean(final[cell])), "mean_relation_fidelity": float(np.mean(fidelity[cell])),
                             "literal_action_fidelity": float(np.mean(literal)) if literal else None,
                             "scored_claims": len(scored), "total_claims": claims,
                             "cross_auroc_on_parseable": metrics.auroc(values), "discrete_accepted": len(accepted),
                             "discrete_false_accepts": len(accepted) - sum(accepted),
                             "discrete_correct_rejected": sum(hit for _, hit, _ in scored) - sum(accepted),
                             "cross_answer_aurc": metrics.aurc(rank_rows, "cross"),
                             "discrete_answer_operating_point": metrics.operating_point(
                                 rank_rows, np.array([r["accepted"] for r in rank_rows])),
                             "generation_cost": dict(generation_cost), "scoring_cost": dict(scoring_cost)}
    items = [{"group": refs[c["id"]]["group"]} for c in cases]
    interactions = {}
    for name, table in (("answer_accuracy", final), ("relation_fidelity", fidelity)):
        eq_t, eq_w, ac_t, ac_w = (np.array(table[k], dtype=float) for k in CELLS)
        diff = (ac_w - ac_t) - (eq_w - eq_t)
        interactions[name] = {"difference_in_differences": float(diff.mean()),
                              "clustered_ci95": metrics.clustered_interval(items, diff, replications=10000)}
    return {"cells": cell_report, "interactions": interactions, "worlds": len({r['group'] for r in items}),
            "depth_counts": dict(Counter(c["depth"] for c in cases))}


def run(args):
    input_path, ref_path = (args.panels / f"{n}.json.gz" for n in ("inputs", "references"))
    cases = read_json(input_path)
    if args.world_limit is not None:
        cases = cases[:2 * args.world_limit]
    settings = load_config(args.config)
    producer = select_model(settings, args.model)
    scorer = select_model(load_config(args.config), "0.8b")
    receipt = {"inputs": sha256(input_path), "references": sha256(ref_path), "model": args.model, "cap": CAP,
               "ids": [c["id"] for c in cases], "scorer_adapters": [sha256(args.adapter), sha256(args.peer)],
               "producer_revision": producer["model"]["revision"], "scorer_revision": scorer["model"]["revision"],
               "accelerator": ("mps" if producer["model"]["device"] == "mps" else
                               torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"),
               "config": sha256(args.config),
               "code": {**infer.code_hashes(), "e9": sha256(Path(__file__))}}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists() and read_json(manifest) != receipt:
        raise ValueError("Existing E9 cache belongs to a different protocol")
    write_json(manifest, receipt)
    runner = infer.AdapterRunner(producer, {"producer": None}, 4)
    generated = run_tasks(cases, runner, Ledger(args.output / "generation.jsonl"), translate)
    del runner
    gc.collect()
    if producer["model"]["device"] == "mps":
        torch.mps.empty_cache()
    else:
        torch.cuda.empty_cache()
    runner = infer.AdapterRunner(scorer, {"translator": args.adapter, "peer_translator": args.peer, "judge": None}, 4)
    outputs = run_tasks(cases, runner, Ledger(args.output / "scoring.jsonl"),
                        lambda case, cell: score_claims(case, generated[case["id"], cell]))
    write_json(args.output / "outputs.json", [{"id": id_, "cell": cell, **row} for (id_, cell), row in outputs.items()])
    report = summarize(cases, read_json(ref_path), outputs)
    write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("build")
    prepare.add_argument("--panels", type=Path, required=True)
    predict = commands.add_parser("run")
    predict.add_argument("--panels", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--model", required=True, choices=("0.8b", "4b"))
    predict.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    predict.add_argument("--adapter", type=Path, required=True)
    predict.add_argument("--peer", type=Path, required=True)
    predict.add_argument("--world-limit", type=int)
    args = parser.parse_args()
    (build if args.command == "build" else run)(args)
