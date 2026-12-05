"""E4 B5, matched translator followed by task-specific symbolic solvers and one syntax retry."""
import argparse
import json
from pathlib import Path

from e4_whole_sft import inference_args, protocol, read_cases, save_baseline
from slm_decomposition import fuzzy, proofwriter, unified as u, unified_eval as infer, xtasks
from slm_decomposition.common import load_config, select_model, sha256


def check(task, unit, record):
    if record["stop"] == "cap":
        return None
    text = record["text"].strip()
    if unit["kind"] == "question":
        return text if fuzzy.normalize_question(text) is not None else None
    if unit["kind"] == "parameter":
        line = u.parse_line(text)
        return text if line.kind == "parameter" and line.data[0] == unit["name"] else None
    if task == "rules":
        return text if proofwriter.read_lines(text) is not None else None
    if task == "kinship":
        return text if xtasks.read_relations(text) is not None else None
    if text == "None":
        return text
    lines = text.splitlines()
    return text if lines and all(u.parse_line(line).kind == "quantity" for line in lines) else None


def solve(case, texts):
    task, question = case["task"], case.get("question")
    if any(t is None for t in texts):
        return None, "syntax_failure"
    if task == "quantity":
        question, facts = texts[-1], [t for t in texts[:-1] if t != "None"]
        answer = fuzzy.solve_translation(facts, question)
        return (int(answer), None) if answer is not None else (None, "no_chain")
    if task == "kinship":
        answer, status = xtasks.clutrr_solve_any_order(texts, question)
        return answer, None if answer is not None else status
    if task == "rules":
        name, negated, attribute = u.ASK_PROPERTY.fullmatch(question).groups()
        target = {"id": "q", "question": f"{name} is {negated or ''}{attribute}."}
        answers, _ = proofwriter.solve(texts, [target])
        return answers["q"], None
    names = [unit["name"] for unit in case["units"]]
    values = [json.dumps(u.parse_line(text).data[1]) for text in texts]
    answer, status = xtasks.medcalc_solve({"calculator_id": question.removeprefix("Compute: ")}, names, values)
    return answer, None if answer is not None else status


def pipeline(case):
    task, units = case["task"], case["units"]
    prompts = [infer.unit_prompt(task, unit) for unit in units]
    caps = [infer.CAPS[unit["kind"]] for unit in units]
    initial = yield [infer.req("translator", prompt, cap) for prompt, cap in zip(prompts, caps, strict=True)]
    texts = [check(task, unit, row) for unit, row in zip(units, initial, strict=True)]
    initial_answer, initial_error = solve(case, texts)
    retry_ids = [i for i, text in enumerate(texts) if text is None]
    retries = yield [infer.req("translator", prompts[i] + "\n\nThe last output was rejected by the parser. "
                               "Regenerate only the requested lines in the exact format shown, with no explanation.",
                               caps[i]) for i in retry_ids]
    final = list(initial)
    for i, record in zip(retry_ids, retries, strict=True):
        texts[i] = check(task, units[i], record)
        final[i] = record
    answer, error = solve(case, texts)
    events = [dict(id=f"line:{i}", boundary="translation", source=i, code=text is not None,
                   text=record["text"], signals={"own": infer.probability(record)})
              for i, (text, record) in enumerate(zip(texts, final, strict=True))]
    return {"id": case["id"], "task": task, "answer": answer, "error": error, "events": events,
            "cost": infer.resources([*initial, *retries]), "no_retry_answer": initial_answer,
            "no_retry_error": initial_error, "retry_units": retry_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inference_args(parser)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    args = parser.parse_args()
    if args.task == "hops":
        parser.error("E4 B5 applies only to formal tasks")
    cases, _ = read_cases(args)
    config = select_model(load_config(args.config), args.model)
    receipt = protocol(args, cases, args.config, config, "e4-b5-formal", [])
    receipt["code"]["e4_formal"] = sha256(Path(__file__))
    receipt.update(adapter_sha256=sha256(args.adapter), retries="one per invalid unit, same cap")
    save_baseline(args, cases, receipt, lambda: infer.AdapterRunner(config, {"translator": args.adapter}, 4),
                  pipeline, ("final", "code", "own"))


if __name__ == "__main__":
    main()
