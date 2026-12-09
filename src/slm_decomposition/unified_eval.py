"""Run unified-model inference on public U1–U3 panels and retain step-level evidence."""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from filelock import FileLock

from . import action_fields, fuzzy, routing, stepsolve, unified as u, xtasks
from .source_check import query
from .common import load_config, read_json, select_model, sha256, write_json
from .ladder import Ledger, parallel
from .musique import normalize_answer as normalize
from .musique import prompt as qa_prompt, read_answer

CAPS = {"line": 128, "question": 64, "decomposition": 256, "parameter": 96}
METHODS = ("final", "code", "own", "lexical", "self_review", "cross", "verifier", "verifier_real", "combined")
KIN_QUERY = re.compile(r"^How is (.+) related to (.+)\?$")
PROTOCOL_FILES = ("unified_eval", "unified", "unified_metrics", "action_fields", "stepsolve", "model", "fuzzy", "proofwriter",
                  "xtasks", "source_check", "musique", "common", "ladder", "lora", "routing", "clutrr", "prompts")


def verifier_prompt(boundary, evidence, candidate):
    return (f"Check the candidate at the {boundary} boundary. Decide if the candidate is supported by the "
            "evidence and completes the requested task, including any required facts. Reply Yes or No.\n\n"
            f"Evidence and request:\n{evidence}\n\nCandidate:\n{candidate}")


def unit_prompt(task, item, tagged=True):
    body = item["prompt"]
    if tagged and item["kind"] == "parameter":
        body = u.parameter_body(body)
    return u.translation_prompt(task, body) if tagged else body


def req(role, prompt, cap, choices=None):
    return stepsolve.request(role, prompt, cap, choices=choices)


class AdapterRunner:
    """Share the pinned base model across compatible LoRA adapters."""
    def __init__(self, config, adapters, batch_size):
        import torch
        from . import lora

        self.states, self.hashes = {}, {}
        first = next((v for v in adapters.values() if v is not None), None)
        self.runner = stepsolve.Runner(config, first, batch_size)
        layout = None
        for role, path in adapters.items():
            if path is None:
                self.hashes[role] = config["model"]["revision"]
                continue
            weights = torch.load(path, map_location="cpu", weights_only=True)
            if "adapter" not in weights:
                raise ValueError(f"{path}: expected LoRA weights")
            identity = (weights["model_id"], weights["revision"], weights["metadata"])
            if layout is None:
                layout = identity
            if identity != layout or identity[:2] != (config["model"]["checkpoint"], config["model"]["revision"]):
                raise ValueError(f"{path}: incompatible adapter")
            self.hashes[role] = sha256(path)
            self.states[role] = weights["adapter"]
        self.lora = lora
        self.active = None
        self.weights_id = hashlib.sha256(json.dumps(self.hashes, sort_keys=True).encode()).hexdigest()

    def generate(self, requests):
        by_role = defaultdict(list)
        for request in requests:
            by_role[request["role"]].append(dict(request, role="node", lines=request["role"] == "whole"))
        records = []
        for role, items in by_role.items():
            if role in self.states:
                if self.active != role:
                    self.lora.restore(self.runner.wrapper, self.states[role])
                    self.active = role
                result = self.runner.generate(items)
            else:
                with self.lora.disabled(self.runner.wrapper):
                    result = self.runner.generate(items)
            prompt_by_key = {item["key"]: item for item in items}
            for record in result:
                record["weights"] = self.hashes[role]
                record["role"] = role
                original = prompt_by_key[record["key"]]
                if original["choices"] is not None:
                    tokens = [len(self.runner.tokenizer.encode(c, add_special_tokens=False))
                              for c in original["choices"]]
                    record["choice_tokens"] = tokens
            records.extend(result)
        return records


class MixedAdapterRunner:
    """Use a copy of the pinned decoder for each incompatible LoRA layout."""

    def __init__(self, config, adapters, batch_size):
        import torch

        layouts = defaultdict(dict)
        frozen = {}
        for role, path in adapters.items():
            if path is None:
                frozen[role] = path
                continue
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            key = json.dumps(checkpoint["metadata"], sort_keys=True)
            layouts[key][role] = path
        if not layouts:
            layouts["frozen"] = frozen
        else:
            next(iter(layouts.values())).update(frozen)
        self.runners = {}
        self.hashes = {}
        for roles in layouts.values():
            runner = AdapterRunner(config, roles, batch_size)
            self.hashes.update(runner.hashes)
            self.runners.update({role: runner for role in roles})
        self.weights_id = hashlib.sha256(json.dumps(self.hashes, sort_keys=True).encode()).hexdigest()

    def generate(self, requests):
        by_runner = defaultdict(list)
        for request in requests:
            by_runner[self.runners[request["role"]]].append(request)
        return [row for runner, batch in by_runner.items() for row in runner.generate(batch)]


def probability(record, key="mean_logprob"):
    value = record.get(key)
    return math.exp(value) if value is not None and math.isfinite(value) else None


def checks(boundary, role, prompt, record, options):
    signals = {"own": probability(record)}
    requests, labels = [], []
    candidate = record["text"].strip()
    if candidate and f"peer_{role}" in options:
        requests.extend((req(role, prompt, 0, (candidate,)), req(f"peer_{role}", prompt, 0, (candidate,))))
        labels.extend(("cross_own", "cross_peer"))
    review = verifier_prompt(boundary, prompt, candidate)
    for label, model in (("self_review", role), ("verifier", "verifier"), ("verifier_real", "verifier_real")):
        if label in options:
            requests.append(req(model, review, 0, ("Yes", "No")))
            labels.append(label)
    records = yield requests
    cross = []
    for label, score in zip(labels, records, strict=True):
        logps = score["choice_logprobs"]
        if label.startswith("cross_"):
            cross.append(logps[0] / score["choice_tokens"][0])
        else:
            yes, no = logps
            peak = max(yes, no)
            a, b = math.exp(yes - peak), math.exp(no - peak)
            signals[label] = a / (a + b)
    if cross:
        signals["cross"] = math.exp(sum(cross) / len(cross))
    return signals, [record, *(dict(r, signal="cross" if label.startswith("cross_") else label)
                               for r, label in zip(records, labels, strict=True))]


def resources(trace):
    totals = Counter()
    for row in trace:
        tokens = row.get("choice_tokens")
        totals["input_tokens"] += row.get("input_tokens", 0) * (len(tokens) if tokens else 1)
        totals["output_tokens"] += row.get("output_tokens", 0)
        totals["scored_tokens"] += sum(tokens or [])
        totals["scoring_calls" if tokens else "generation_calls"] += 1
        totals["batch_seconds_share"] += row.get("seconds", 0)
        if signal := row.get("signal"):
            totals[f"{signal}_scoring_calls"] += 1
            totals[f"{signal}_scoring_tokens"] += sum(tokens or [])
            totals[f"{signal}_input_tokens"] += row.get("input_tokens", 0) * len(tokens or [])
            totals[f"{signal}_batch_seconds_share"] += row.get("seconds", 0)
    return dict(totals)


def parse_units(case, outputs, tagged):
    task, lines, question = case["task"], [], case.get("question")
    valid = []
    expected = {"quantity": {"quantity", "action"}, "kinship": {"kinship"}, "rules": {"property", "rule"},
                "calculator": {"parameter"}, "hops": {"hop"}}
    for i, (item, text) in enumerate(zip(case["units"], outputs, strict=True)):
        kind = item["kind"]
        if kind == "question":
            question = text.strip()
            valid.append(fuzzy.normalize_question(question) is not None)
            continue
        if kind == "parameter" and not tagged:
            ok, value = xtasks.read_value(text)
            text = u.parameter_target(item["name"], value) if ok else ""
        parsed = [u.parse_line(row, i) for row in text.strip().splitlines() if row.strip()]
        kinds = {line.kind for line in parsed}
        ok = bool(parsed) and (kinds <= expected[task] or (kinds == {"none"} and len(parsed) == 1))
        if kind == "parameter":
            ok = ok and len(parsed) == 1 and parsed[0].kind == "parameter" and parsed[0].data[0] == item["name"]
            if ok and xtasks.kind(parsed[0].data[1]) == "measurement":
                value, name = parsed[0].data[1], item["name"]
                parsed[0] = u.parse_line(u.parameter_target(name, [value[0], xtasks.canonical_unit(value[1])]), i)
        valid.append(ok)
        lines.extend(parsed)
    if task == "hops":
        question = f"Answer: #{len(lines)}"
    graph = u.build(task, lines, question or "")
    return graph, valid


def words(text):
    return set(re.findall(r"[\w]+", text.casefold()))


def lexical_unit(unit, lines):
    if unit["kind"] == "parameter" and len(lines) == 1 and lines[0].kind == "parameter":
        _, value = lines[0].data
        if xtasks.kind(value) == "measurement":
            value = value[0]
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return None
        if isinstance(value, (int, float)):
            return any(float(token) == value for token in re.findall(r"(?<!\w)-?\d+(?:\.\d+)?", unit["source"]))
        value_words = words(value)
        return value_words <= words(unit["source"]) if value_words else None
    if unit["kind"] != "line" or not lines or any(line.kind in ("none", "unparsed") for line in lines):
        return None
    available = words(unit["prompt"].split("\n\n", 1)[0])
    required = set()
    for line in lines:
        if line.kind == "quantity":
            f = line.data
            required.add(f.subject)
            if f.other:
                required.add(f.other)
            n = str(abs(f.amount))
            if n not in available and (abs(f.amount) >= 200 or not words(fuzzy.number_words(abs(f.amount))) <= available):
                return False
        elif line.kind == "kinship":
            required.update((line.data[0].casefold(), line.data[2].casefold()))
        elif line.kind == "property":
            required.update(words(" ".join(line.data)))
        elif line.kind == "rule":
            required.update(words(" ".join((*line.data[0], line.data[1]))))
    return required <= available if required else None


def active_steps(graph):
    needed = {graph.answer_step}
    for step in reversed(graph.steps):
        if step["id"] in needed:
            needed.update(step["inputs"])
    return [s for s in graph.steps if s["id"] in needed]


def structural_check(graph):
    seen = set()
    for step in graph.steps:
        if step["id"] in seen or set(step["inputs"]) - seen:
            return False
        seen.add(step["id"])
    if graph.error or graph.answer_step not in seen:
        return False
    if graph.task == "quantity":
        unit, left, right, _ = query({"question": graph.question})
        facts = [line.text for line in graph.lines if line.kind == "quantity" and line.data.unit == unit]
        layout = routing.component_layout({"document": "\n".join(facts), "question": graph.question})
        if layout is None or len(layout) != 2:
            return False
        used = {i for step in graph.steps for i in step["lines"]}
        return left != right and len(used) == len(facts)
    return True


def child(case, graph, step, values, keep, neural):
    """Return the training-compatible prompt and metadata for a learned child, otherwise None."""
    op = step["op"]
    statements = [graph.lines[i].text for i in step["lines"]]
    if op == "read":
        answers = {int(i[1:]): str(values[i]) for i in step["inputs"]}
        question = u.substitute(step["question"], answers)
        keep_ids = u.filter_paragraphs(case["paragraphs"], question, keep)
        paragraphs = [case["paragraphs"][i] for i in keep_ids]
        prompt = u.child_prompt(None, [u.paragraph_text(p) for p in paragraphs], question, u.READ)
        return prompt, 64, {"paragraphs": paragraphs, "keep_ids": keep_ids}
    if not neural:
        return None
    if op == "update":
        fact = graph.lines[step["lines"][0]].data
        holder, unit = step["holder"].title(), fact.unit
        parent = next(s for s in graph.steps if s["id"] == step["inputs"][0])
        given = (parent["holder"].title(), values[parent["id"]])
        spec = dict(given=given, statements=statements, owner=holder, unit=unit)
        return stepsolve.node_prompt(spec), 120, {"spec": spec}
    if op == "compose":
        _, source = KIN_QUERY.fullmatch(graph.question).groups()
        genders = {l.data[2]: xtasks.WORD[l.data[1]][1] for l in graph.lines if l.kind == "kinship"}
        given = None
        if step["inputs"]:
            sid = step["inputs"][0]
            parent = next(s for s in graph.steps if s["id"] == sid)["person"]
            gender = genders.get(parent)
            relation = xtasks.word(values[sid], gender) if gender else None
            if relation is None:
                return None
            given = f"{parent} is {source}'s {xtasks.spell(relation)}."
        question = f"How is {step['person']} related to {source}?"
        return u.child_prompt(given, statements, question, u.COMPOSE), 80, {"source": source}
    if op == "apply_rule":
        name, attr = step["fact"]
        given = " ".join(f"{sid}." for sid in step["inputs"] if values[sid] is True)
        return u.child_prompt(given, statements, f"Is {name} {attr}?", u.APPLY), 64, {}
    return None


def child_value(step, text, metadata):
    op = step["op"]
    if op == "update":
        spec = metadata["spec"]
        return stepsolve.parse_node(text, spec["owner"], spec["unit"])[0]
    value = u.read_value(text)
    if op == "read" or value is None:
        return value
    parsed = u.parse_line(value + ".")
    if op == "compose":
        if parsed.kind == "kinship" and (parsed.data[0], parsed.data[2]) == (metadata["source"], step["person"]):
            return xtasks.WORD[parsed.data[1]][0]
    elif parsed.kind == "property":
        return True if parsed.data == tuple(step["fact"]) else None
    return None


def scored_path(task, events, all_theory=True):
    """Events that score an answer: those on the answer's path, plus any that failed code.

    ProofWriter all-theory rule (E10 endpoint 3; REPORT 11.25): a code-produced "Unknown" has no proof premises, so
    no translated line is on its path; it is then scored by every translated line of the theory (the exact
    dependency set of a negative fixpoint) instead of being left unscored."""
    path = [e for e in events if e.get("on_path", True) or e["code"] is False]
    if all_theory and task == "rules" and not any(e["boundary"] == "translation" for e in path):
        path = [e for e in events if e["boundary"] == "translation" and e not in path] + path
    return path


def ranked_score(entries, method):
    if not entries:
        return None, None
    if method == "final":
        event = next((e for e in reversed(entries) if e["boundary"] == "step" and e["signals"].get("own") is not None),
                     next((e for e in reversed(entries) if e["signals"].get("own") is not None), None))
        return (event["signals"]["own"], event["id"]) if event else (None, None)
    if any(e["code"] is False for e in entries):
        return 0.0, next(e["id"] for e in entries if e["code"] is False)
    if method == "code":
        return 1.0, None
    kinds = ("translation", "step")
    if method == "combined":
        # Separate minima stabilize the aggregation across chains of unequal length.
        minima = []
        for boundary in kinds:
            values = [(e["signals"].get("cross", e["signals"].get("verifier", e["signals"].get("own"))), e["id"])
                      for e in entries if e["boundary"] == boundary]
            valid = [(p, eid) for p, eid in values if p is not None]
            if valid:
                minima.append(min(valid))
        return (math.prod(p for p, _ in minima), min(minima)[1]) if minima else (None, None)
    values = [(e["signals"].get(method), e["id"]) for e in entries]
    valid = [(p, eid) for p, eid in values if p is not None]
    return min(valid) if valid else (None, None)


def pipeline(case, arm, options, keep, gate=None, hop_selector=None):
    task = case["task"]
    if arm == "direct" or arm == "cot":
        if task != "hops":
            raise ValueError("Whole-question arms currently support MuSiQue inputs")
        p = qa_prompt(case, case["units"][0]["source"], arm)
        (row,) = yield [req("whole", p, 512 if arm == "cot" else 32)]
        capped = "reject_caps" in options and row.get("stop") == "cap"
        answer = None if capped else read_answer(row["text"]) or None
        # "own" scores the last line ("Answer: X"); "sequence" the whole output (REPORT 11.37: a reasoning-first
        # output's last line copies its answer, so E10 ranks reasoning-first baselines by "sequence").
        events = [dict(id="final", boundary="step", code=None, signals={"own": probability(row, "line_logprob"),
                                                                         "sequence": probability(row, "mean_logprob")})]
        return dict(id=case["id"], task=task, answer=answer, error="generation_cap" if capped else None,
                    events=events, cost=resources([row]))

    tagged = arm != "task_specific"
    prompts = [unit_prompt(task, item, tagged) for item in case["units"]]
    generated = yield [req("translator", p, CAPS[item["kind"]])
                       for p, item in zip(prompts, case["units"], strict=True)]
    outputs = ["" if "reject_caps" in options and r.get("stop") == "cap" else r["text"] for r in generated]
    graph, valid = parse_units(case, outputs, tagged)
    trace, events, values = [], [], {}
    used = {graph.lines[i].source for step in active_steps(graph) for i in step["lines"]}
    used |= {i for i, item in enumerate(case["units"]) if item["kind"] in ("question", "decomposition")}
    review = yield from parallel(*(checks("translation", "translator", p, r, options)
                                   for p, r in zip(prompts, generated, strict=True)))
    by_source = defaultdict(list)
    for line in graph.lines:
        by_source[line.source].append(line)
    for i, (signals, rows) in enumerate(review):
        trace.extend(rows)
        signals["lexical"] = lexical_unit(case["units"][i], by_source[i])
        events.append(dict(id=f"line:{i}", boundary="translation", source=i, code=valid[i],
                           on_path=i in used or graph.error is not None, text=outputs[i], signals=signals))

    structure = structural_check(graph)
    if not structure:
        events.append(dict(id="graph", boundary="translation", code=False, on_path=True, signals={}))
    error, stopped, pointer = graph.error, None, None
    method, threshold = gate if gate else (None, None)

    def check_gate(complete=False):
        if not gate:
            return None
        score, eid = ranked_score(scored_path(task, events), method)
        violates = (score is not None and (score <= 0 or (threshold is not None and score < threshold)))
        if threshold is None or violates or (complete and score is None):
            return eid or events[-1]["id"]
        return None

    if not structure and not error:
        error = "invalid_graph_shape"
    if error and gate:
        stopped, pointer = "translation", "graph"
    elif not error and (pointer := check_gate()) is not None:
        stopped = "translation"
    if not error and not stopped:
        for step in active_steps(graph):
            sid = step["id"]
            if any(values.get(i) is None for i in step["inputs"]):
                error = "blocked_dependency"
                break
            learned = child(case, graph, step, values, keep, arm == "neural")
            expected = u.execute_step(graph, step, values) if step["formal"] else None
            signals, event = {}, {"id": f"step:{sid}", "boundary": "step", "op": step["op"],
                                  "inputs": step["inputs"], "source_lines": step["lines"], "on_path": True}
            if learned:
                p, cap, metadata = learned
                if hop_selector is not None and step["op"] == "read":
                    row, attempts = yield from hop_selector(p, cap)
                    event["candidate_count"] = len({r["key"] for r in attempts if "choice_logprobs" not in r})
                else:
                    (row,) = yield [req("solver", p, cap)]
                    attempts = []
                signals, rows = yield from checks("execution", "solver", p, row, options)
                trace.extend({r["key"]: r for r in [*attempts, *rows]}.values() if attempts else rows)
                capped = "reject_caps" in options and row.get("stop") == "cap"
                value = None if capped else child_value(step, row["text"], metadata)
                event.update(text=row["text"])
                if step["op"] == "read":
                    text = normalize(value or "")
                    matches = [idx for idx, para in zip(metadata["keep_ids"], metadata["paragraphs"], strict=True)
                               if text and f" {text} " in f" {normalize(u.paragraph_text(para))} "]
                    signals["lexical"] = bool(matches)
                    event.update(question=step["question"], retrieved=metadata["keep_ids"], span_matches=matches)
                if "spec" in metadata:
                    event["trace_check"] = bool(stepsolve.check_node(row["text"], metadata["spec"]))
            else:
                value = expected
                if arm == "neural" and step["op"] in ("compose", "apply_rule", "update"):
                    value = None  # an unavailable neural child cannot fall back silently
            values[sid] = value
            code = ((value is not None and value == expected and event.get("trace_check", True))
                    if step["formal"] else None)
            events.append(dict(event, value=value, expected=expected, code=code, signals=signals))
            if value is None:
                error = "unsolved_step"
                if gate:
                    stopped, pointer = "execution", event["id"]
                break
            if (pointer := check_gate(complete=sid == graph.answer_step)) is not None:
                stopped = "execution"
                break
    return dict(id=case["id"], task=task, answer=None if stopped or error else values.get(graph.answer_step),
                error=error, stopped=stopped, pointer=pointer, events=events, graph=u.to_json(graph, values),
                cost=resources(trace))


def code_hashes():
    root = Path(__file__).resolve().parent
    protocol = {name: sha256(root / f"{name}.py") for name in PROTOCOL_FILES}
    for path in sorted(xtasks.CALCULATORS.rglob("*.py")):
        if not path.name.startswith("."):
            protocol[f"calculator/{path.relative_to(xtasks.CALCULATORS)}"] = sha256(path)
    return protocol


def run(args, runner=None, hop_selector=None):
    cases = read_json(args.inputs)
    if args.tasks:
        cases = [c for c in cases if c["task"] in args.tasks]
    if args.limit is not None:
        cases = cases[:args.limit]
    if getattr(args, "action_fields", False):
        if args.arm != "hybrid":
            raise ValueError("Action fields require the hybrid arm")
        for case in cases:
            if case["task"] == "quantity":
                for item in case["units"]:
                    if item["kind"] == "line":
                        item["prompt"] = action_fields.prompt(item["prompt"])
    ids = [c["id"] for c in cases]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty input with unique case IDs")
    model_paths = {"translator": args.translator, "solver": args.solver,
                   "peer_translator": args.peer_translator, "peer_solver": args.peer_solver, "verifier": args.verifier,
                   "verifier_real": args.verifier_real}
    model_paths = {k: v for k, v in model_paths.items() if v is not None}
    if args.arm in ("direct", "cot"):
        model_paths = {"whole": getattr(args, "whole_adapter", None)}
    elif getattr(args, "whole_adapter", None) is not None:
        raise ValueError("A whole-question adapter requires a direct or CoT arm")
    elif "translator" not in model_paths or (("hops" in {r["task"] for r in cases} or args.arm == "neural")
                                              and "solver" not in model_paths):
        raise ValueError("The selected arm requires translator and, for learned child steps, solver weights")
    import torch

    cfg = select_model(load_config(args.config), args.model)
    requested = cfg["model"]["device"]
    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    accelerator = torch.cuda.get_device_name(device) if device.startswith("cuda") else device
    dtype = os.environ.get("SLM_DTYPE") or cfg["model"]["dtype"]
    if dtype == "auto":
        if device.startswith("cuda"):
            with torch.cuda.device(device):
                dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float32"
        else:
            dtype = "float32"
    options = set(model_paths) | ({"self_review"} if args.self_review else set())
    if getattr(args, "action_fields", False):
        options.add("action_fields")
    if getattr(args, "reject_caps", False):
        options.add("reject_caps")
    manifest = dict(arm=args.arm, model=args.model, model_revision=cfg["model"]["revision"],
                    dtype=dtype, accelerator=accelerator, dependencies={p: version(p) for p in ("torch", "transformers")},
                    batch_size=args.batch_size,
                    code=code_hashes(), config=sha256(args.config), inputs=sha256(args.inputs), ids=ids, keep=args.keep,
                    options=sorted(options), adapters={k: sha256(v) if v else None for k, v in model_paths.items()})
    if hop_selector is not None:
        if args.arm != "hybrid" or args.peer_solver is None:
            raise ValueError("Hop selection requires a hybrid pipeline and a peer solver")
        manifest["hop_selection"] = hop_selector.protocol
    policy = None
    if args.policy:
        from .unified_metrics import load_policy
        if not args.risk or args.arm in ("direct", "cot"):
            raise ValueError("Online gated replay requires --risk and a unified pipeline arm")
        policy = load_policy(args.policy, manifest, args.inputs)
        if args.risk != policy["risk"]:
            raise ValueError("Risk differs from the primary risk in the frozen policy")
        manifest.update(policy_sha256=sha256(args.policy), risk=args.risk)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".writer.lock"), timeout=0):
        receipt = args.output / "manifest.json"
        if receipt.exists() and read_json(receipt) != manifest:
            raise ValueError("Existing run manifest differs. Choose a fresh output directory.")
        write_json(receipt, manifest)
        started = time.perf_counter()
        if runner is None:
            runner_cls = MixedAdapterRunner if getattr(args, "mixed_adapter_layouts", False) else AdapterRunner
            runner = runner_cls(cfg, model_paths, args.batch_size)
        tasks = {c["id"]: pipeline(c, args.arm, options, args.keep,
                                   (policy["method"], policy["thresholds"][c["task"]][args.risk]) if policy else None,
                                   hop_selector)
                 for c in cases}
        records = stepsolve.drive(tasks, runner, Ledger(args.output / "generations.jsonl"))
        write_json(args.output / "outputs.json", [records[k] for k in ids])
        cuda = device.startswith("cuda")
        write_json(args.output / "runtime.json", {"wall_seconds": time.perf_counter() - started,
                   "cuda_peak_bytes": torch.cuda.max_memory_allocated(device) if cuda else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/unified-translator.yaml"))
    parser.add_argument("--model", default="0.8b")
    for name in ("translator", "solver", "peer-translator", "peer-solver", "verifier", "verifier-real",
                 "whole-adapter", "policy"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--arm", choices=("hybrid", "neural", "task_specific", "direct", "cot"), default="hybrid")
    parser.add_argument("--self-review", action="store_true")
    parser.add_argument("--action-fields", action="store_true", help="Use literal action prompts for MathGAP statements")
    parser.add_argument("--mixed-adapter-layouts", action="store_true", help="Allow per-role LoRA layouts")
    parser.add_argument("--reject-caps", action="store_true", help="Count capped generations as failures")
    parser.add_argument("--risk", choices=("0.05", "0.1", "0.2"))
    parser.add_argument("--keep", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", choices=sorted(u.TASKS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.keep < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("keep, batch size and limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
