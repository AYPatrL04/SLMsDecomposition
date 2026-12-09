"""E4 B4. Replay fixed whole-answer outputs through a shallow post-hoc claim graph.

Extract up to eight deterministic reasoning spans and the final assertion. Earlier
reasoning spans sharing a cue are linked, and the answer links to each terminal
span. The same U2 solver seeds score fixed assertions against public evidence.
"""
import argparse
import hashlib
import json
from math import exp
from pathlib import Path
import re

import torch

import e4_frozen_dev as frozen
from e4_whole_sft import inference_args, protocol, read_cases, save_baseline
from slm_decomposition import stepsolve, unified as u, unified_eval as infer
from slm_decomposition.common import load_config, read_json, select_model, sha256
from slm_decomposition.ladder import Ledger


STOPS = {"that", "then", "with", "from", "there", "have", "this", "their", "which", "what", "when", "these", "does"}


def cue_words(text):
    return set(re.findall(r"[a-z0-9]{3,}", text.casefold())) - STOPS


def graph_for(text, answer):
    candidates = []
    for paragraph in text.splitlines():
        line = re.sub(r"^\s*(?:[-*]+\s+|\d+[.)]\s+)", "", paragraph).strip()
        if line.startswith(('#', '<')) or frozen.ANSWER.fullmatch(line) or not line:
            continue
        for span in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            if len(span.split()) >= 4 and span not in candidates:
                candidates.append(span)
    claims = (candidates[:4] + candidates[-4:]) if len(candidates) > 8 else candidates
    nodes = []
    for claim in claims:
        cues = cue_words(claim)
        parents = [n["id"] for n in nodes if len(cues & cue_words(n["text"])) >= 2][-2:]
        nodes.append({"id": f"claim:{len(nodes) + 1}", "text": claim, "inputs": parents})
    nonterminals = {p for node in nodes for p in node["inputs"]}
    nodes.append({"id": "claim:answer", "text": f"Answer: {answer}",
                  "inputs": [node["id"] for node in nodes if node["id"] not in nonterminals]})
    return nodes


def source_evidence(case, medcalc):
    if case["task"] == "hops":
        return [u.paragraph_text(v) for v in case["paragraphs"]], case["units"][0]["source"]
    if case["task"] == "calculator":
        record = medcalc[case["id"].rsplit("/", 1)[-1]]
        return re.split(r"(?<=[.!?])\s+|\n+", record["note"]), record["question"]
    question = case.get("question") or case["units"][-1]["source"]
    return [i["source"] for i in case["units"] if i["kind"] != "question"], question


def evidence_prompt(claim, question, evidence, parents):
    cues = cue_words(claim) | cue_words(question)
    order = sorted(range(len(evidence)), key=lambda i: (-len(cues & cue_words(evidence[i])), i))
    lines = [evidence[i] for i in sorted(order[:5])]
    return u.child_prompt("\n".join(parents) or None, lines, question,
                          "State the assertion supported by the supplied evidence and earlier claims.")


def replay(case, medcalc, base):
    output, generation = base
    trace, events = [], list(output["events"])
    result = {**output, "events": events, "claim_graph": []}
    if output["answer"] is None:
        return result
    graph = graph_for(generation["text"], output["answer"])
    evidence, question = source_evidence(case, medcalc)
    by_id = {n["id"]: n["text"] for n in graph}
    requests = [infer.req(role, evidence_prompt(n["text"], question, evidence, [by_id[p] for p in n["inputs"]]),
                          0, (n["text"],)) for n in graph for role in ("solver", "peer_solver")]
    scored = yield requests
    for node, own, peer in zip(graph, scored[::2], scored[1::2], strict=True):
        own_log = own["choice_logprobs"][0] / own["choice_tokens"][0]
        peer_log = peer["choice_logprobs"][0] / peer["choice_tokens"][0]
        events.append({"id": node["id"], "boundary": "translation", "code": True,
                       "signals": {"cross": exp((own_log + peer_log) / 2)}})
        trace.extend((dict(own, signal="cross"), dict(peer, signal="cross")))
    cost = infer.resources(trace)
    return {**result, "claim_graph": graph, "cost": {key: output["cost"].get(key, 0) + cost.get(key, 0)
             for key in output["cost"].keys() | cost.keys()}, "claim_gate_added_cost": cost}


def source_rows(path, args, wanted, medcalc, device):
    """Yield (id, row, generation) for every wanted question in one saved whole-answer run, checked to replay."""
    manifest = read_json(path / "manifest.json")
    if manifest["inputs"] != sha256(args.panels / "inputs.json.gz"):
        raise ValueError(f"Different panel in {path}")
    if manifest["accelerator"] != device:
        raise ValueError(f"Different accelerator in {path}")
    rows = read_json(path / "outputs.json")
    if [row["id"] for row in rows] != manifest["ids"]:
        raise ValueError(f"Incomplete source generations in {path}")
    if not set(wanted) & set(manifest["ids"]):
        return
    ledger = Ledger(path / "generations.jsonl")
    weight = manifest.get("adapter_sha256", manifest["model_revision"])
    weights = hashlib.sha256(json.dumps({"whole": weight}, sort_keys=True).encode()).hexdigest()
    cap = manifest["max_new_tokens"]
    arm = "direct" if manifest["arm"] == "e4-b3-whole-sft" else manifest["arm"]
    if arm not in ("direct", "cot"):
        raise ValueError(f"Unsupported source arm: {arm}")
    for row in rows:
        if row["id"] not in wanted:
            continue
        case = wanted[row["id"]]
        request = infer.req("whole", frozen.prompt(case, medcalc, arm), cap)
        generation = ledger.records[stepsolve.request_key(weights, request)]
        if json.dumps(frozen.answer(case["task"], generation)) != json.dumps(row["answer"]):
            raise ValueError(f"Logged answer does not replay: {row['id']}")
        yield row["id"], row, generation


def source_outputs(args, cases, medcalc):
    """The base runs' answers; with --rerun, each cut-off answer replaced by the longer-limit rerun's (as
    `e4_frozen_dev.py splice` does). Rerun answers to questions the base run finished are controls and are not used."""
    wanted = {c["id"]: c for c in cases}
    found, fingerprints = {}, []
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    names = ("manifest.json", "outputs.json", "generations.jsonl")
    for path in args.source:
        for id_, row, generation in source_rows(path, args, wanted, medcalc, device):
            if id_ in found:
                raise ValueError(f"Duplicate source generation: {id_}")
            found[id_] = row, generation
        fingerprints.append({name: sha256(path / name) for name in names})
    if found.keys() != wanted.keys():
        raise ValueError(f"Missing {len(wanted.keys() - found.keys())} source predictions")
    if args.rerun:
        replaced = set()
        for path in args.rerun:
            for id_, row, generation in source_rows(path, args, wanted, medcalc, device):
                if id_ in replaced:
                    raise ValueError(f"Duplicate rerun generation: {id_}")
                if found[id_][0]["error"] == "generation_cap":
                    found[id_] = row, generation
                    replaced.add(id_)
            fingerprints.append({"rerun": True, **{name: sha256(path / name) for name in names}})
        if left := [i for i, (row, _) in found.items() if row["error"] == "generation_cap" and i not in replaced]:
            raise ValueError(f"{len(left)} cut-off answers were not rerun")
        print(f"replaced {len(replaced)} cut-off answers with the rerun's")
    return found, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inference_args(parser)
    parser.add_argument("--source", nargs="+", type=Path, required=True)
    parser.add_argument("--rerun", nargs="+", type=Path, default=[],
                        help="longer-limit reruns whose answers replace the sources' cut-off ones")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--peer", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/unified-solver.yaml"))
    args = parser.parse_args()
    cases, medcalc = read_cases(args)
    sources, fingerprints = source_outputs(args, cases, medcalc)
    config = select_model(load_config(args.config), args.model)
    receipt = protocol(args, cases, args.config, config, "e4-b4-posthoc-gate", ["peer_solver"])
    receipt["code"]["claim_gate"] = sha256(Path(__file__))
    receipt.update(sources=fingerprints, scorer_sha256=[sha256(args.adapter), sha256(args.peer)])
    save_baseline(args, cases, receipt, lambda: infer.AdapterRunner(config, {"solver": args.adapter, "peer_solver": args.peer}, 4),
                  lambda c: replay(c, medcalc, sources[c["id"]]), ("final", "cross"))


if __name__ == "__main__":
    main()
