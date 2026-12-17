"""Fresh inference from trained adapters. Use a new output directory per arm.

Sentence and whole accept MathGAP and CLUTRR inputs. Cross replays a completed seed-3
sentence directory on the same MathGAP inputs, with the seed-2 adapter as its peer.
No scoring keys, checkpoint selection, training, or generation retries are used.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from slm_decomposition import stepsolve as S, unified_eval as U
from slm_decomposition.common import load_config, read_json, sha256, write_json
from slm_decomposition.ladder import Ledger

spec = importlib.util.spec_from_file_location("whole_passage", HERE.parent / "e2a/whole_passage.py")
whole = importlib.util.module_from_spec(spec)
spec.loader.exec_module(whole)
BATCH = 8
CAP = 1664


def checkpoint(path, cfg, arm):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    seed = ck["training_spec"]["seed"]
    updates = {"sentence": {17: 10000, 2: 10000, 3: 10000}, "whole": {17: 1000, 2: 2000},
               "cross": {3: 10000}, "peer": {2: 10000}}[arm]
    if (seed not in updates or ck["updates_completed"] != updates[seed]
            or ck["training_spec"] != dict(cfg["training"], seed=seed)):
        raise ValueError(f"Wrong {arm} training recipe, seed or checkpoint step")
    return seed


def load_source(folder, inputs_hash, weights_hash):
    meta = read_json(folder / "manifest.json")
    if (meta["policy"] != "sentence" or meta["seed"] != 3 or meta["inputs"] != inputs_hash
            or meta["adapters"]["translator"] != weights_hash
            or sha256(folder / "generations.jsonl") != meta["ledger_sha256"]
            or sha256(folder / "outputs.json") != meta["outputs_sha256"]):
        raise ValueError("Expected intact seed-3 outputs for the same weights and input file")
    return Ledger(folder / "generations.jsonl").records, read_json(folder / "outputs.json")


def replay(case, arm, producer, records):
    """Yield only the requests allowed for this arm. Both tasks execute entirely in code."""
    options = {"reject_caps"} | ({"peer_translator"} if arm == "cross" else set())
    pipeline = whole.make_pipeline(CAP) if arm == "whole" else U.pipeline
    inner = pipeline(case, "hybrid", options, 10)
    requests = next(inner)
    if arm != "whole":
        # Match the scored, greedy sentence role used by stepsolve.Runner.
        requests = [dict(r, role="node") for r in requests]
    if arm == "cross":
        fixed = [records[S.request_key(producer, r)] for r in requests]
        if any(row["weights"] != producer or row["role"] != "node" for row in fixed):
            raise ValueError("Wrong producer in the saved generation ledger")
        requests = inner.send(fixed)
        if any(not r["choices"] or r["cap"] != 0 for r in requests):
            raise RuntimeError("Cross may only teacher-force the fixed translations")
    rows = yield requests
    try:
        pending = inner.send(rows)
        while not pending:
            pending = inner.send([])
        raise RuntimeError("Unexpected post-translation model call")
    except StopIteration as stop:
        return stop.value


def fixed_state(row):
    # Ignore only added teacher-forcing costs and cross probabilities.
    events = [dict(e, signals={k: v for k, v in e["signals"].items() if k != "cross"}) for e in row["events"]]
    return json.dumps([row["id"], row["task"], row["answer"], row["error"], row["graph"], events], sort_keys=True)


def run(cases, arm, producer, runner, ledger, source=None):
    records, previous = source if source is not None else ({}, [])
    results = {}
    # Whole batches are task-specific. Sentence batches span tasks and the
    # branch runner groups them by cap, then sorts by token count and key.
    for task in (("kinship", "quantity") if arm == "whole" else (None,)):
        jobs = {c["id"]: replay(c, arm, producer, records) for c in cases if task is None or c["task"] == task}
        results.update(S.drive(jobs, runner, ledger))
    output = [results[c["id"]] for c in cases]
    if arm == "cross" and any(fixed_state(a) != fixed_state(b) for a, b in zip(previous, output, strict=True)):
        raise ValueError("Rescoring changed a translation, own signal, graph, refusal or answer")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=("sentence", "whole", "cross"))
    for name in ("config", "inputs", "weights", "output", "source", "peer"):
        p.add_argument("--" + name, type=Path, required=name not in ("source", "peer"))
    args = p.parse_args()
    cross = args.arm == "cross"
    if (args.source is not None) != cross or (args.peer is not None) != cross:
        p.error("Only cross requires --source SEED3_DIR and --peer SEED2_ADAPTER")
    cfg, cases = load_config(args.config), read_json(args.inputs)
    seed = checkpoint(args.weights, cfg, args.arm)
    ids = [c["id"] for c in cases]
    tasks = {"quantity"} if seed == 3 else set(whole.INSTRUCTION)
    if not ids or len(ids) != len(set(ids)) or not {c["task"] for c in cases} <= tasks:
        p.error("Expected unique IDs and only the tasks supported by this arm")
    inputs, producer = sha256(args.inputs), sha256(args.weights)
    source = load_source(args.source, inputs, producer) if cross else None
    adapters = {"whole" if args.arm == "whole" else "translator": args.weights}
    if cross:
        checkpoint(args.peer, cfg, "peer")
        adapters["peer_translator"] = args.peer
    args.output.mkdir(parents=True, exist_ok=False)
    if args.arm == "sentence":
        runner = S.Runner(cfg, args.weights, BATCH)
    else:
        engine = U.AdapterRunner(cfg, adapters, BATCH)
        # The whole role obtains per-line log probabilities. Cross uses both
        # adapters' teacher-forced scores through the same unified pipeline.
        runner = SimpleNamespace(weights_id=engine.weights_id if cross else producer, generate=engine.generate)
    path = args.output / ("scores.jsonl" if cross else "generations.jsonl")
    path.touch(exist_ok=False)
    ledger = Ledger(path)
    outputs = run(cases, args.arm, producer, runner, ledger, source)
    write_json(args.output / "outputs.json", outputs)
    write_json(args.output / "manifest.json", dict(
        arm="hybrid", policy=args.arm, seed=seed, batch_size=BATCH, inputs=inputs, ids=ids,
        config=sha256(args.config), adapters={k: sha256(v) for k, v in adapters.items()},
        options=["reject_caps"] + (["peer_translator"] if cross else []),
        source_manifest_sha256=sha256(args.source / "manifest.json") if cross else None,
        ledger_sha256=sha256(path), outputs_sha256=sha256(args.output / "outputs.json"),
        new_work=U.resources(ledger.records.values())))


if __name__ == "__main__":
    main()
