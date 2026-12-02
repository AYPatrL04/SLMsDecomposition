"""Plan Section 44, D0 pilot: frozen models on MuSiQue-Ans multi-hop questions (Trivedi et al., TACL 2022;
CC BY 4.0), answering directly, with step-by-step reasoning, or hop by hop along the gold decomposition.

Arms:
    direct  all paragraphs + the question -> 'Answer: <short answer>'
    cot     the same, reasoning first, then 'Answer: <short answer>'
    step    one call per hop of the gold decomposition: all paragraphs + the hop's question, with '#k' replaced by
            the answer this model gave at hop k -> 'Answer: <short answer>'; the last hop's answer is the answer.
            Each hop records P, the mean log-probability of its greedy output.

Inference reads only public inputs (question, paragraphs, sub-question texts); answers are scored by
experiments/9-musique/analysis/verify_d0.py.

    python -m slm_decomposition.musique --model 2b --inputs data/musique-d0/dev500.inputs.json.gz \
        --output OUT [--arms direct cot step] [--batch-size 4] [--limit N]
"""
import argparse
from pathlib import Path
import re
import string

from .common import load_config, read_json, select_model, write_json

ARMS = ("direct", "cot", "step")
CAPS = {"direct": 32, "cot": 512, "step": 32}
INSTRUCT = "Answer with a short phrase taken from the paragraphs, written as 'Answer: <answer>'."


def context(paragraphs):
    return "\n\n".join(f"Paragraph {p['idx'] + 1}: {p['title']}\n{p['paragraph_text']}" for p in paragraphs)


def hop_text(question, answers):
    """A hop's question with '#k' replaced by earlier answers; 'X >> relation' becomes a plain question."""
    text = re.sub(r"#(\d+)", lambda m: answers[int(m.group(1)) - 1] if int(m.group(1)) <= len(answers) else m.group(0),
                  question)
    if ">>" in text:
        subject, relation = (s.strip() for s in text.split(">>", 1))
        text = f"What is the {relation} of {subject}?"
    return text


def normalize_answer(text):
    text = (text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def read_answer(text):
    match = re.search(r"Answer\s*:\s*(.+)", text)
    line = match.group(1) if match else (text.strip().splitlines() or [""])[0]
    return line.strip().strip(".").strip()


def prompt(case, question, arm):
    tail = ("Think step by step, then end with 'Answer: <answer>', a short phrase taken from the paragraphs."
            if arm == "cot" else INSTRUCT)
    return f"{context(case['paragraphs'])}\n\nQuestion: {question}\n{tail}"


def pipeline(case, arm):
    from .stepsolve import request
    if arm in ("direct", "cot"):
        (record,) = yield [request("node", prompt(case, case["question"], arm), CAPS[arm], None)]
        return {"text": record["text"], "answer": read_answer(record["text"]), "P": record.get("mean_logprob")}
    answers, hops = [], []
    for hop in case["decomposition"]:
        question = hop_text(hop, answers)
        (record,) = yield [request("node", prompt(case, question, "step"), CAPS["step"], None)]
        answers.append(read_answer(record["text"]))
        hops.append({"question": question, "text": record["text"], "answer": answers[-1],
                     "P": record.get("mean_logprob")})
    return {"hops": hops, "answer": answers[-1] if answers else None}


def run(config_path, model, inputs, output, arms, batch_size=None, limit=None):
    from .ladder import Ledger
    from .stepsolve import Runner, drive
    config = select_model(load_config(config_path), model)
    cases = read_json(inputs)[:limit]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runner = Runner(config, None, batch_size or config["stepsolve"]["batch_size"])
    ledger = Ledger(output / "generations.jsonl")
    tasks = {(c["id"], arm): pipeline(c, arm) for c in cases for arm in arms}
    results = drive(tasks, runner, ledger)
    write_json(output / "outputs.json", [dict({"id": c["id"]}, **{arm: results[(c["id"], arm)] for arm in arms})
                                         for c in cases])
    print(f"Complete: {output / 'outputs.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/stepsolve.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.config, args.model, args.inputs, args.output, args.arms, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
