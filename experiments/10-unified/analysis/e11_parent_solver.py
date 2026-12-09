"""E11, option 1 (user, December 7): can a 0.8B trained only on parent problems (whole MuSiQue questions and their
answers) solve the child problems, and serve as the reader's fallback? Development only (E1's 500 questions).

Solvers that already exist, so nothing is trained here:
  reader      E1's seed-17 reader, trained on 46,613 gold child reads (option 2's solver; the pipeline's reader)
  whole       E1-d: trained on 19,938 parent questions, answer only (option 1's solver)
  whole_cot   E1-d-CoT: the same parent questions with the gold hops written before the answer

`unit`: "unit tests" on gold child problems. Every gold hop question of the 500 questions, with the gold answers of
earlier hops substituted, answered by each solver: the reader in its own format (10 paragraphs filtered by word
overlap, 'Value:'), E1-d and E1-d-CoT in their training format (all 20 paragraphs, 'Answer:').

`pipeline`: E1's chosen pipeline (first version decomposer, seed-17 reader, peers as in e1-cross-dev-2) with a hop
policy at every read:
  never       the reader alone (baseline, rerun on this GPU type)
  always      the parent-trained solver answers every hop
  fallback    the reader answers; if its probability is below tau, the parent-trained solver answers too, and its
              answer is taken when its probability is higher than the reader's
Both candidates are logged at every hop. Run on a panel half (`fit` or `assessment`).

    python experiments/10-unified/analysis/e11_parent_solver.py unit --panels <e1 panels> --output <dir> --reader R \\
        --whole W --whole-cot C
    python experiments/10-unified/analysis/e11_parent_solver.py pipeline --panel <e1 panels>/fit --output <dir> \\
        --policy fallback --tau 0.85 --solver-role whole --decomposer D --reader R --peer-decomposer PD \\
        --peer-reader PR --whole W --whole-cot C
"""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace

from slm_decomposition import musique, stepsolve, unified as u, unified_eval as inference
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger

CONFIG = Path("configs/unified-translator.yaml")


def runner_for(adapters):
    cfg = select_model(load_config(CONFIG), "0.8b")
    return inference.MixedAdapterRunner(cfg, adapters, 8)


def parent_prompt(case, question, role):
    return musique.prompt(case, question, "cot" if role == "whole_cot" else "direct")


def parent_cap(role):
    return musique.CAPS["cot" if role == "whole_cot" else "direct"]


def unit(args):
    cases = {}
    for half in ("fit", "assessment"):
        refs = read_json(args.panels / half / "references.json.gz")
        for case in read_json(args.panels / half / "inputs.json.gz"):
            cases[case["id"]] = (case, refs[case["id"]])
    source = {r["id"]: r for r in read_json(Path("data/musique-d0/dev500.inputs.json.gz"))}

    def solve(case_id, k):
        case, ref = cases[case_id]
        raw = source[case_id.split("/")[-1]]
        gold = [h["answer"] for h in ref["answer"]["hops"]]
        question = musique.hop_text(raw["decomposition"][k], gold[:k])
        keep = u.filter_paragraphs(case["paragraphs"], question, 10)
        reader_prompt = u.child_prompt(None, [u.paragraph_text(case["paragraphs"][i]) for i in keep], question, u.READ)
        rows = yield [inference.req("reader", reader_prompt, 64),
                      inference.req("whole", parent_prompt(case, question, "whole"), parent_cap("whole")),
                      inference.req("whole_cot", parent_prompt(case, question, "whole_cot"), parent_cap("whole_cot"))]
        out = {"id": case_id, "hop": k, "hops": len(gold), "question": question, "gold": gold[k]}
        for role, row in zip(("reader", "whole", "whole_cot"), rows):
            text = row["text"]
            value = u.read_value(text) if role == "reader" else musique.read_answer(text)
            out[role] = {"answer": None if row.get("stop") == "cap" else value, "p": inference.probability(row),
                         "text": text}
        return out

    tasks = {(i, k): solve(i, k) for i, (_, ref) in cases.items() for k in range(len(ref["answer"]["hops"]))}
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    runner = runner_for({"reader": args.reader, "whole": args.whole, "whole_cot": args.whole_cot})
    results = stepsolve.drive(tasks, runner, Ledger(args.output / "generations.jsonl"))
    write_json(args.output / "manifest.json", {"adapters": {k: sha256(v) for k, v in (
        ("reader", args.reader), ("whole", args.whole), ("whole_cot", args.whole_cot))},
        "panels": {h: sha256(args.panels / h / "inputs.json.gz") for h in ("fit", "assessment")},
        "code": sha256(Path(__file__)), "seconds": time.perf_counter() - start})
    write_json(args.output / "hops.json", [results[k] for k in sorted(results)])


class ParentFallback:
    """Hop policy at every read (see module docstring). Logs both candidates per read prompt. `for_case` binds the
    policy to one question, so the parent-trained solver sees that question's own 20 paragraphs (MuSiQue questions
    share paragraphs, so a read prompt alone does not identify its question)."""

    def __init__(self, policy, tau, role):
        self.policy, self.tau, self.role = policy, tau, role
        self.protocol = {"e11": "parent-trained fallback", "policy": policy, "tau": tau, "solver_role": role,
                         "code": sha256(Path(__file__))}
        self.log = {}

    def for_case(self, case):
        return lambda prompt, cap: self.choose(case, prompt, cap)

    def choose(self, case, prompt, cap):
        question = prompt.split("\nQuestion: ", 1)[1].split("\n\n", 1)[0]
        attempts = []
        reader_row = None
        if self.policy != "always":
            (reader_row,) = yield [inference.req("solver", prompt, cap)]
            attempts.append(reader_row)
        p_reader = inference.probability(reader_row) if reader_row else None
        parent_row = parent_value = p_parent = None
        if self.policy == "always" or (self.policy == "fallback" and (p_reader is None or p_reader < self.tau)):
            (parent_row,) = yield [inference.req(self.role, parent_prompt(case, question, self.role),
                                                 parent_cap(self.role))]
            attempts.append(parent_row)
            parent_value = None if parent_row.get("stop") == "cap" else musique.read_answer(parent_row["text"])
            p_parent = inference.probability(parent_row)
        take_parent = parent_value is not None and (
            self.policy == "always" or (p_parent is not None and (p_reader is None or p_parent > p_reader)))
        if take_parent:
            chosen = dict(parent_row, text=f"Value: {parent_value}")
        else:
            chosen = reader_row if reader_row is not None else dict(parent_row or {"text": ""}, text="")
        self.log[f"{case['id']}|{prompt}"] = {
            "id": case["id"], "question": question,
            "reader": {"value": u.read_value(reader_row["text"]) if reader_row else None, "p": p_reader},
            "parent": {"value": parent_value, "p": p_parent} if parent_row else None, "took_parent": take_parent}
        return chosen, attempts


def pipeline(args):
    selector = ParentFallback(args.policy, args.tau, args.solver_role)
    original = inference.pipeline

    def bound(case, arm, options, keep, gate=None, hop_selector=None):  # one fallback per question
        return original(case, arm, options, keep, gate, hop_selector.for_case(case) if hop_selector else None)
    inference.pipeline = bound
    adapters = {"translator": args.decomposer, "solver": args.reader, "peer_translator": args.peer_decomposer,
                "peer_solver": args.peer_reader, "whole": args.whole, "whole_cot": args.whole_cot}
    selector.protocol["adapters"] = {k: sha256(v) for k, v in adapters.items()}
    run_args = SimpleNamespace(
        inputs=args.panel / "inputs.json.gz", output=args.output, config=CONFIG, model="0.8b", arm="hybrid",
        translator=args.decomposer, solver=args.reader, whole_adapter=None, peer_translator=args.peer_decomposer,
        peer_solver=args.peer_reader, verifier=None, verifier_real=None, self_review=False, policy=None, risk=None,
        keep=10, batch_size=8, limit=None, tasks=None, mixed_adapter_layouts=True, reject_caps=True)
    inference.run(run_args, runner=runner_for(adapters), hop_selector=selector)
    write_json(args.output / "hop-log.json", list(selector.log.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("unit")
    for name in ("panels", "output", "reader", "whole", "whole-cot"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p = sub.add_parser("pipeline")
    for name in ("panel", "output", "decomposer", "reader", "peer-decomposer", "peer-reader", "whole", "whole-cot"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--policy", choices=("never", "always", "fallback"), required=True)
    p.add_argument("--tau", type=float, default=0.0)
    p.add_argument("--solver-role", choices=("whole", "whole_cot"), default="whole")
    args = parser.parse_args()
    unit(args) if args.command == "unit" else pipeline(args)


if __name__ == "__main__":
    main()
