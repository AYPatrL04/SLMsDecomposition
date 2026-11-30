"""Run the component-ladder conditions on a public panel.

Each (question, condition) pipeline is a coroutine that yields model requests and receives their
records. The driver advances all pipelines together, generates each distinct request once, and
reuses identical prompts across conditions. Inference reads only public inputs; reference keys are
opened by ladder_score.
"""

import argparse
import hashlib
import json
from pathlib import Path

from filelock import FileLock

from . import ladder_roles as roles
from . import programs, prompts
from .common import load_config, read_json, sha256, write_json
from .source_check import compose_values, inspect_work, query, solve_source, verified_carry_value

MODULES = ("common", "ladder", "ladder_roles", "model", "lora", "programs", "prompts", "routing", "source_check")


def request(role, prompt, cap, sample=None):
    return {"role": role, "prompt": prompt, "cap": int(cap), "sample": sample}


def ask(role, prompt, cap, sample=None):
    records = yield [request(role, prompt, cap, sample)]
    return records[0]


def parallel(*pipelines):
    """Advance sub-pipelines in lockstep and return their results in order."""
    results, active = [None] * len(pipelines), {}
    for i, pipeline in enumerate(pipelines):
        try:
            active[i] = (pipeline, pipeline.send(None))
        except StopIteration as stop:
            results[i] = stop.value
    while active:
        records = yield [r for _, wanted in active.values() for r in wanted]
        position, following = 0, {}
        for i, (pipeline, wanted) in active.items():
            mine = records[position:position + len(wanted)]
            position += len(wanted)
            try:
                following[i] = (pipeline, pipeline.send(mine))
            except StopIteration as stop:
                results[i] = stop.value
        active = following
    return results


# ---------------------------------------------------------------- sub-pipelines

def learned_route(case, owner, settings, checked):
    budget = settings["router_budget"]
    state = roles.start_route(owner)
    calls = []
    for _ in range(settings["router_max_calls"]):
        arrived = state["ids"][-1] if state["ids"] else None
        record = yield from ask("route", roles.router_prompt(case, state["holder"], budget, arrived=arrived),
                                settings["caps"]["route"])
        calls.append(record["key"])
        parsed = roles.parse_route_step(record["text"])
        if checked:
            error, following = roles.check_route_step(case, state, parsed, budget)
            if error:
                retry = yield from ask("route", roles.router_prompt(case, state["holder"], budget,
                                                                   error.replace("_", " "), arrived),
                                       settings["caps"]["route"])
                calls.append(retry["key"])
                error, following = roles.check_route_step(case, state, roles.parse_route_step(retry["text"]), budget)
                if error:
                    return {"route": None, "error": error, "calls": calls}
        else:
            error, following = roles.unchecked_step(case, state, parsed)
            if error:
                return {"route": None, "error": error, "calls": calls}
        state = following
        if state["done"]:
            route = roles.finish_route(case, state, owner)
            return {"route": route, "error": None if route else "incomplete", "calls": calls}
    return {"route": None, "error": "too_many_calls", "calls": calls}


def operand(case, route, unit, size, carry_check, settings, style="text"):
    """Solve one operand chunk by chunk. Returns texts, endpoint, events and the original-ID trace.

    With style="program", each chunk is a program that is executed and rendered as a study trace
    before any check, so the carry checks, verifier and merger see the same format as text chunks.
    """
    if route is None:
        return {"texts": [], "endpoint": None, "events": [], "trace": "Value: missing", "carries": [],
                "programs": []}
    caps = settings["caps"]
    depth = len(route["path"]) - 1
    spans = roles.chunk_spans(depth, size)
    if style == "program":
        cap = caps["program_per_update"] * (max(size, 1) + 1)
    else:
        cap = caps["per_update"] * max(size, 1)  # 288 for four-update chunks, as in the study
    texts, carries, events, raw_programs = [], [], [], []
    carry, previous_text, value = None, None, None

    def as_trace(text, m):
        if style != "program":
            return text
        raw_programs.append(text)
        local = roles.local_comments(text, route, size, m)  # '# R14' cited from the ID note -> '# S1'
        rendered = programs.render(local, roles.chunk_owner(route, size, m), unit)
        return rendered if rendered is not None else "Invalid program"

    for m in range(len(spans)):
        prompt = roles.chunk_prompt(case, route, size, m, unit, carry, previous_text, style=style)
        record = yield from ask("chunk", prompt, cap)
        text = as_trace(record["text"], m)
        local = roles.chunk_case(case, route, size, m, carry, unit)
        owner = roles.chunk_owner(route, size, m)
        if carry_check == "learned":
            check_record = yield from ask("verify", roles.verifier_prompt(local, text), caps["verify"])
            check = roles.parse_check(check_record["text"])
            event = {"chunk": m, "check": check, "retried": False, "carry_in": carry,
                     "first_value": roles.carry_from(text, route, size, m, unit)}
            if check is not None and check[0] != "valid":
                # A separate role so that role-specific adapters (A2) can route retries to the
                # verify adapter, which is the one trained on retry prompts.
                again = yield from ask("chunk_retry", roles.chunk_prompt(case, route, size, m, unit, carry,
                                                                         previous_text, roles.retry_note(check),
                                                                         style=style), cap)
                event["retried"] = True
                text = as_trace(again["text"], m)
            event["final_value"] = roles.carry_from(text, route, size, m, unit)
            events.append(event)
        value = roles.carry_from(text, route, size, m, unit)
        if carry_check == "deterministic" and m < len(spans) - 1 and value is not None:
            replacement = verified_carry_value(local, text, owner, unit)
            if replacement is not None:
                events.append({"chunk": m, "replaced": [value, replacement]})
                value = replacement
        texts.append(text)
        carries.append(value)
        if value is None:
            break
        carry, previous_text = value, text
    complete = len(texts) == len(spans) and value is not None
    return {"texts": texts, "endpoint": value if complete else None, "events": events,
            "carries": carries, "trace": roles.assemble_trace(texts, route, size), "programs": raw_programs}


def decomposed(case, condition, settings):
    """Plan targets, route, solve operands, merge, and optionally gate the final answer."""
    caps = settings["caps"]
    plan = yield from ask("plan", prompts.make_prompt("plan", case), caps["plan"])
    slots = prompts.plan_slots(plan["text"])
    unit = query(case)[0] if query(case) else None
    route_kind = condition["route"]
    size = settings["chunk_updates"] if condition.get("chunks", True) else None

    def route_for(owner):  # a generator; oracle routes return before yielding
        if not owner:
            return {"route": None, "error": "no_target", "calls": []}
        if route_kind == "oracle":
            return {"route": roles.oracle_route(case, owner), "error": None, "calls": []}
        return (yield from learned_route(case, owner, settings, route_kind == "learned"))

    routes = yield from parallel(*(route_for(owner) for owner, _ in slots))
    unit_text = next((u for _, u in slots if u), unit or "")

    style = condition.get("format", "text")

    def operand_pipeline(found):
        route = found["route"]
        chunk = size if size is not None else max(len(route["path"]) - 1, 1) if route else 1
        return (yield from operand(case, route, unit_text, chunk, condition["carry"], settings, style))

    operands = yield from parallel(*(operand_pipeline(found) for found in routes))
    owners = [owner for owner, _ in slots]
    endpoints = {o: r["endpoint"] for o, r in zip(owners, operands) if o and r["endpoint"] is not None}
    merge_text = None
    if condition["merge"] == "executed":
        final = compose_values(case, endpoints)
    elif condition["merge"] == "program_feedback":
        # Same evidence as the Compact merger; the model writes an expression that is executed.
        history = {"plan": plan, "child1": {"text": operands[0]["trace"]}, "child2": {"text": operands[1]["trace"]}}
        merge = yield from ask("merge_program", programs.merge_prompt(case, history, feedback=True),
                               caps["merge_program"])
        merge_text = merge["text"]
        executed = programs.safe_run(merge_text, {programs.variable(o): v for o, v in endpoints.items()})
        final = executed[0].get("answer") if executed else None
    else:
        feedback = condition["merge"] == "compact_feedback"
        history = {"plan": plan, "child1": {"text": operands[0]["trace"]}, "child2": {"text": operands[1]["trace"]}}
        merge = yield from ask("merge", prompts.make_prompt("compact", case, history, feedback=feedback),
                               caps["merge"])
        merge_text = merge["text"]
        final = prompts.answer(merge_text)
    accepted = None
    if condition.get("gate") == "learned":
        verdict = yield from ask("evaluate", roles.evaluator_prompt(case, [o["trace"] for o in operands], merge_text),
                                 caps["evaluate"])
        accepted = roles.parse_verdict(verdict["text"]) == ("accept", None)
    elif condition.get("gate") == "deterministic":
        supported = {o: inspect_work(case, r["trace"], o, unit)["supported_value"]
                     for o, r in zip(owners, operands) if o}
        certified = compose_values(case, {o: v for o, v in supported.items() if v is not None})
        accepted = certified is not None and certified == final
    return {"answer": final, "accepted": accepted, "plan": plan["text"],
            "routes": [{"path": r["route"]["path"] if r["route"] else None, "error": r["error"],
                        "router_calls": len(r["calls"])} for r in routes],
            "operands": [{k: o[k] for k in ("endpoint", "carries", "events", "trace", "programs")} for o in operands],
            "merge": merge_text}


def baseline(case, condition, settings):
    caps, kind = settings["caps"], condition["kind"]
    if kind == "symbolic":  # zero model calls; returns before the first yield
        return {"answer": solve_source(case)}
    updates = len(case["document"].splitlines()) - 2
    whole = max(caps["whole_min"], caps["whole_per_update"] * updates)
    if kind == "program":  # PAL baseline: one whole-question program, executed
        cap = max(caps["program_min"], caps["program_per_update"] * (updates + 3))
        record = yield from ask("program", programs.whole_prompt(case), cap)
        executed = programs.safe_run(record["text"])
        return {"answer": executed[0].get("answer") if executed else None, "valid_program": executed is not None}
    if kind == "direct":
        record = yield from ask("direct", prompts.make_prompt("direct", case), whole)
        return {"answer": prompts.answer(record["text"])}
    if kind == "review":
        draft = yield from ask("direct", prompts.make_prompt("direct", case), whole)
        record = yield from ask("review", prompts.make_prompt("review", case, {"direct": draft}), whole)
        return {"answer": prompts.answer(record["text"])}
    if kind == "vote":
        samples = condition["samples"]
        share = max(1, whole * 2 // samples)
        records = yield [request("direct", prompts.make_prompt("direct", case), share, s) for s in range(samples)]
        answers = [prompts.answer(r["text"]) for r in records]
        valid = [a for a in answers if a is not None]
        top = max(set(valid), key=valid.count) if valid else None
        return {"answer": top if top is not None and valid.count(top) * 2 > samples else None,
                "samples": answers}
    raise ValueError(f"Unknown baseline: {kind}")


def pipeline_for(case, condition, settings):
    if "kind" in condition:
        return baseline(case, condition, settings)
    return decomposed(case, condition, settings)


# ---------------------------------------------------------------- driver

def request_key(adapter_id, req):
    blob = json.dumps([adapter_id, req["prompt"], req["cap"], req["sample"]], ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class Ledger:
    """Generation cache keyed by request; appended to disk so a run can resume."""

    def __init__(self, path=None):
        self.path, self.records = path, {}
        if path and Path(path).exists():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.records[row["key"]] = row

    def add(self, rows):
        for row in rows:
            self.records[row["key"]] = row
        if self.path:
            with open(self.path, "a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def drive(tasks, runner, ledger, log=print):
    """Run all pipelines to completion. Returns {task: result} and {task: [request keys]}."""
    results, used, active = {}, {name: [] for name in tasks}, {}
    for name, pipeline in tasks.items():
        try:
            active[name] = (pipeline, pipeline.send(None))
        except StopIteration as stop:
            results[name] = stop.value
    round_number = 0
    while active:
        round_number += 1
        keyed = {}
        for name, (_, wanted) in active.items():
            for req in wanted:
                req["key"] = request_key(runner.adapter_id(req["role"]), req)
                keyed.setdefault(req["key"], req)
        missing = [req for key, req in keyed.items() if key not in ledger.records]
        if missing:
            ledger.add(runner.generate(missing))
        log(f"round {round_number}: {len(active)} pipelines, {len(keyed)} requests, {len(missing)} generated")
        following = {}
        for name, (pipeline, wanted) in active.items():
            records = [ledger.records[req["key"]] for req in wanted]
            used[name].extend(req["key"] for req in wanted)
            try:
                following[name] = (pipeline, pipeline.send(records))
            except StopIteration as stop:
                results[name] = stop.value
        active = following
    return results, used


class ModelRunner:
    """Batch greedy or sampled generation on the study model, switching adapters by role."""

    def __init__(self, config, adapters, batch_size):
        import torch  # noqa: F401  (imported lazily so tests can run without a GPU)
        from .model import load_adapter, load_model
        self.wrapper, self.tokenizer = load_model(config["model"])
        self.batch_size = batch_size
        self.paths = {role: Path(path) for role, path in adapters.items()}
        self.ids = {role: sha256(path) for role, path in self.paths.items()}
        if not self.paths:  # the base model alone: every request runs without an adapter
            self.ids, self.states, self.current = {"default": "base"}, {}, "base"
            return
        load_adapter(self.wrapper, self.paths["default"])
        self.states, self.current = {}, self.ids["default"]
        for role, path in self.paths.items():
            self.states[self.ids[role]] = torch.load(path, map_location="cpu", weights_only=True)["adapter"]

    def adapter_id(self, role):
        return self.ids.get(role, self.ids["default"])

    def use(self, adapter_id):
        from . import lora
        if adapter_id != self.current:
            lora.restore(self.wrapper, self.states[adapter_id])
            self.current = adapter_id

    def generate(self, requests):
        import torch
        from .model import batch_run, encode_chat
        groups = {}
        for req in requests:
            groups.setdefault((self.adapter_id(req["role"]), req["cap"], req["sample"]), []).append(req)
        rows = []
        for (adapter_id, cap, sample), group in groups.items():
            self.use(adapter_id)
            encoded = sorted(({"id": r["key"], "digest": r["key"], "tokens": encode_chat(self.tokenizer, r["prompt"]),
                               "req": r} for r in group), key=lambda e: (len(e["tokens"]), e["id"]))
            for start in range(0, len(encoded), self.batch_size):
                batch = encoded[start:start + self.batch_size]
                if sample is None:
                    records = batch_run(batch, self.wrapper, self.tokenizer, "ladder", cap)
                else:
                    records = sampled_run(batch, self.wrapper, self.tokenizer, cap, sample)
                for entry, record in zip(batch, records):
                    req = entry["req"]
                    rows.append({**record, "key": req["key"], "role": req["role"], "sample": sample,
                                 "adapter": adapter_id})
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return rows


def sampled_run(batch, wrapper, tokenizer, cap, sample):
    """Temperature-0.7, top-p-0.95 sampling with a seed fixed by the batch and sample index."""
    import torch
    from transformers import GenerationConfig
    from . import model as base
    seed = int(hashlib.sha256(json.dumps([sample] + [e["id"] for e in batch]).encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    original = base.GenerationConfig

    def sampling_config(**kwargs):
        kwargs.update(do_sample=True, temperature=0.7, top_p=0.95)
        return GenerationConfig(**kwargs)

    base.GenerationConfig = sampling_config
    try:
        return base.batch_run(batch, wrapper, tokenizer, f"ladder-sample{sample}", cap)
    finally:
        base.GenerationConfig = original


def manifest(config_path, inputs_path, adapters, conditions, ids):
    code = {name: sha256(Path(__file__).with_name(name + ".py")) for name in MODULES}
    return {"mode": "ladder", "config_sha256": sha256(config_path), "inputs_sha256": sha256(inputs_path),
            "adapters": {role: sha256(path) for role, path in adapters.items()},
            "conditions": conditions, "code": code, "ids": ids}


def run(config_path, adapters, inputs, directory, conditions=None, limit=None, runner=None, log=print):
    config = load_config(config_path)
    settings = config["ladder"]
    panel = read_json(inputs)[:limit]
    if not panel or any(set(row) != {"id", "document", "question"} for row in panel):
        raise ValueError("Inputs must be a nonempty list of public {id, document, question} rows")
    if len({row["id"] for row in panel}) != len(panel):
        raise ValueError("Question IDs must be unique")
    chosen = conditions or list(settings["conditions"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".writer.lock"), timeout=0):
        receipt = manifest(config_path, inputs, adapters, chosen, [c["id"] for c in panel])
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != receipt:
            raise ValueError(f"Incompatible run in {directory}. Choose a fresh output directory.")
        write_json(path, receipt)
        if runner is None:
            runner = ModelRunner(config, adapters, settings["batch_size"])
        ledger = Ledger(directory / "generations.jsonl")
        tasks = {(case["id"], name): pipeline_for(case, settings["conditions"][name], settings)
                 for case in panel for name in chosen}
        results, used = drive(tasks, runner, ledger, log)
        rows = []
        for case in panel:
            row = {"id": case["id"]}
            for name in chosen:
                result = dict(results[(case["id"], name)])
                result["calls"] = used[(case["id"], name)]
                row[name] = result
            rows.append(row)
        write_json(directory / "outputs.json", rows)
        write_json(directory / "completed.json", {
            "manifest_sha256": sha256(path), "n": len(rows), "outputs_sha256": sha256(directory / "outputs.json"),
            "generations": len(ledger.records)})
        log(f"Complete: {directory / 'outputs.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ladder.yaml"))
    parser.add_argument("--adapter", type=Path, required=True, help="Default adapter for every role")
    parser.add_argument("--role-adapter", action="append", default=[],
                        help="Role-specific adapter as role=path (route, verify, evaluate, chunk, ...)")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="*")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    adapters = {"default": args.adapter}
    for item in args.role_adapter:
        role, _, path = item.partition("=")
        adapters[role] = Path(path)
    run(args.config, adapters, args.inputs, args.output, args.conditions, args.limit)


if __name__ == "__main__":
    main()
