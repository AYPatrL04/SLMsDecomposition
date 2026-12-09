"""2a: the whole-passage translator on the same executor (NEXT_STEP_FEEDBACK_DRAFT.md 2a; FUTURE_EXPERIMENTS.md 2a).

The baseline reads the complete passage in one call and writes the same gold typed lines, in source order, each line
prefixed with its sentence's number in brackets ("[3] Lily has 14 pots more than Nathan."; "[3] None" for a sentence
with nothing to translate; "[Q] ..." for MathGAP's question). The lines are split back into the per-sentence units the
sentence-by-sentence translator would have written and handed, unchanged, to the frozen pipeline
(unified_eval.pipeline: parse_units, the graph check, code execution, the same learned solver for non-formal steps),
so both systems share every tool after translation.

Line scores. The generation keeps each output line's mean token log-probability (stepsolve.line_means, the "whole"
role); a sentence's own score is exp(mean of its lines' means). The bracketed number is part of each line. Each
system ranks and points with its own scores; no second adapter is used.

Refusals. A sentence with no tagged line gets empty text (an invalid unit, as a sentence-level output cut off at its
cap), never "None". With --reject-caps a generation stopped at the output cap leaves every sentence empty. Untagged
or out-of-range lines are dropped and counted.

    PYTHONPATH=src python experiments/10-unified/e2a/whole_passage.py eval --inputs PANEL/inputs.json.gz \\
        --output OUT --whole ADAPTER --solver SOLVER --cap 1024 --tasks quantity kinship --reject-caps
"""
import argparse
import math
from pathlib import Path
import re

from slm_decomposition import unified as u, unified_eval as U
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.panels import write_gz

VERSION = "e2a-whole-passage-v1"
RELATIONS = ("son, daughter, father, mother, husband, wife, brother, sister, grandson, granddaughter, grandfather, "
             "grandmother, son-in-law, daughter-in-law, father-in-law, mother-in-law, nephew, niece, uncle, aunt")
INSTRUCTION = {
    "quantity": (
        "Rewrite every numbered sentence, in order, as canonical statements, one per line, each line starting with "
        "the sentence's number in brackets. For a stated amount write '[n] <name> has <number> <unit>.' For a "
        "comparison write '[n] <name> has <number> <unit> more than <name>.' or '[n] <name> has <number> <unit> "
        "fewer than <name>.' Use digits and write the unit out. Use the other sentences only to resolve pronouns and "
        "missing units. Write '[n] None' if sentence n states no amount. Last, rewrite the question as "
        "'[Q] How many <unit> does <name> have more than <name>?' or '[Q] How many <unit> does <name> have less than "
        "<name>?', keeping its meaning."),
    "kinship": (
        "Rewrite every numbered sentence, in order, as family relations, one per line, each line starting with the "
        "sentence's number in brackets, in the form '[n] <name> is <name>'s <relation>.' Relations: "
        f"{RELATIONS}. Write each relation in both directions (for example '[1] Ann is Bob's mother.' and then "
        "'[1] Bob is Ann's son.'). Use the other sentences only to resolve pronouns and names. Write '[n] None' if "
        "sentence n states no family relation."),
}
TAG = re.compile(r"^\s*\[(\d+|Q)\]\s?(.*)$")


def prompt(task, sentences, question=None):
    """The whole-passage prompt: numbered sentences, MathGAP's question as [Q], the task's instruction."""
    block = [f"[{i}] {text}" for i, text in enumerate(sentences, 1)]
    if question is not None:
        block.append(f"[Q] {question}")
    return u.translation_prompt(task, "Passage:\n" + "\n".join(block) + "\n\n" + INSTRUCTION[task])


def target(gold_units, question_gold=None):
    """Gold lines per sentence (lists; empty means 'None'), then the question line."""
    lines = [f"[{i}] {line}" for i, unit in enumerate(gold_units, 1) for line in (unit or ["None"])]
    if question_gold is not None:
        lines.append(f"[Q] {question_gold}")
    return "\n".join(lines)


def case_prompt(case):
    sentences = [item["source"] for item in case["units"] if item["kind"] == "line"]
    question = next((item["source"] for item in case["units"] if item["kind"] == "question"), None)
    return prompt(case["task"], sentences, question)


def split(case, text, line_logprobs):
    """Per-unit texts and own log-probabilities from one whole-passage output, plus tagging counts."""
    positions = [i for i, item in enumerate(case["units"]) if item["kind"] == "line"]
    question = next((i for i, item in enumerate(case["units"]) if item["kind"] == "question"), None)
    texts = {i: [] for i in range(len(case["units"]))}
    means = {i: [] for i in range(len(case["units"]))}
    scored = iter(line_logprobs or [])
    stats = {"lines": 0, "untagged": 0, "out_of_range": 0}
    for raw in text.splitlines():
        if not raw.strip():
            continue
        stats["lines"] += 1
        value = next(scored, [None, None])[1]
        m = TAG.match(raw)
        if not m:
            stats["untagged"] += 1
            continue
        tag, body = m.groups()
        if tag == "Q":
            index = question
        else:
            n = int(tag)
            index = positions[n - 1] if 1 <= n <= len(positions) else None
        if index is None:
            stats["out_of_range"] += 1
            continue
        texts[index].append(body.strip())
        if value is not None:
            means[index].append(value)
    units = ["\n".join(texts[i]) for i in range(len(case["units"]))]
    own = [sum(means[i]) / len(means[i]) if means[i] else None for i in range(len(case["units"]))]
    stats["units_without_line"] = sum(not t for t in units)
    return units, own, stats


def make_pipeline(cap):
    frozen = U.pipeline

    def whole_pipeline(case, arm, options, keep, gate=None, hop_selector=None):
        if case["task"] not in INSTRUCTION or arm != "hybrid" or gate is not None or hop_selector is not None:
            raise ValueError("2a runs the hybrid arm on MathGAP and CLUTRR only, without gates")
        inner = frozen(case, arm, options, keep)
        unit_requests = next(inner)  # the sentence-level translation requests, replaced below
        (row,) = yield [U.req("whole", case_prompt(case), cap)]
        capped = row.get("stop") == "cap"
        units, own, stats = split(case, "" if capped and "reject_caps" in options else row["text"],
                                  row.get("line_logprobs"))
        fake = [{"text": text, "stop": "cap" if capped else "eos",
                 "mean_logprob": value if value is not None and math.isfinite(value) else None}
                for _, text, value in zip(unit_requests, units, own, strict=True)]
        try:
            request = inner.send(fake)
            while True:
                request = inner.send((yield request))
        except StopIteration as stop:
            result = stop.value
        cost = dict(result["cost"])
        cost["generation_calls"] = cost.get("generation_calls", 0) - len(fake)
        for key, value in U.resources([row]).items():
            cost[key] = cost.get(key, 0) + value
        result["cost"] = cost
        result["whole"] = dict(stats, stop=row.get("stop"), output_tokens=row.get("output_tokens"),
                               input_tokens=row.get("input_tokens"))
        return result

    return whole_pipeline


def evaluate(args):
    cfg = select_model(load_config(args.config), args.model)
    runner = U.MixedAdapterRunner(cfg, {"whole": args.whole, "translator": args.whole, "solver": args.solver},
                                  args.batch_size)
    U.pipeline = make_pipeline(args.cap)
    run_args = argparse.Namespace(
        inputs=args.inputs, output=args.output, config=args.config, model=args.model, translator=args.whole,
        solver=args.solver, peer_translator=None, peer_solver=None, verifier=None, verifier_real=None,
        whole_adapter=None, policy=None, arm="hybrid", self_review=False, action_fields=False,
        mixed_adapter_layouts=True, reject_caps=args.reject_caps, risk=None, keep=10, batch_size=args.batch_size,
        tasks=args.tasks, limit=args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "whole_passage.json", {"version": VERSION, "cap": args.cap, "code": sha256(Path(__file__)),
                                                     "instruction": INSTRUCTION})
    U.run(run_args, runner=runner)


def subset(args):
    """The development panel restricted to 2a's tasks, so select-checkpoint sees a complete panel."""
    cases = [c for c in read_json(args.panels / "inputs.json.gz") if c["task"] in args.tasks]
    refs = read_json(args.panels / "references.json.gz")
    args.output.mkdir(parents=True, exist_ok=True)
    write_gz(args.output / "inputs.json.gz", cases)
    write_gz(args.output / "references.json.gz", {c["id"]: refs[c["id"]] for c in cases})
    print(f"{len(cases)} cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--panels", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--tasks", nargs="+", default=["quantity", "kinship"])
    p = sub.add_parser("eval")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--whole", type=Path, required=True)
    p.add_argument("--solver", type=Path, required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    p.add_argument("--model", default="0.8b")
    p.add_argument("--tasks", nargs="+", default=["quantity", "kinship"], choices=sorted(INSTRUCTION))
    p.add_argument("--reject-caps", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = parser.parse_args()
    (subset if args.command == "subset" else evaluate)(args)


if __name__ == "__main__":
    main()
