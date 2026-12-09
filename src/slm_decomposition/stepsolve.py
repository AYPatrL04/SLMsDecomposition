"""Plan Section 39 (SB): a small model solves two-chain MathGAP questions step by step, and each step is checked.

The dependency structure is supplied (privileged, as in the ladder's oracle-route conditions): each chain's
statements in order from its stated amount to the person the question asks about. A *node* is one call that
solves k consecutive updates of one chain from the amount carried in; the last node compares the two chain
end values (compact handoff). Code builds prompts and passes values along; it does no arithmetic in the
model arms.

Per node the run records the signals of Section 39: P (mean log-probability of the node's whole output; the final
line's alone is kept as P_line, descriptive: it only copies the last amount and is near 1 even when wrong),
A (a matched extra solve, sampled; only for --signals-k), R (the same model asked to review the node,
P(valid); only for --signals-k) and C (the task-code consistency check). Scoring and the analysis are in
experiments/4-step-solving/analysis/verify_sb.py; inference reads only public inputs.

    python -m slm_decomposition.stepsolve --model 0.8b [--weights PATH] --inputs data/ladder/D16-dev.inputs.json.gz \
        --output runs/sb/... --arms step1 step2 step4 ws direct vote4 program exact --signals-k 1 2 4

Without --weights the base model runs frozen, with worked examples in every prompt (Section 39, F).
"""

import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path

from filelock import FileLock

from . import programs, prompts
from . import ladder_roles as roles
from .common import load_config, read_json, select_model, sha256, write_json
from .source_check import parse_fact, query, solve_source

MODULES = ("common", "stepsolve", "model", "lora", "programs", "prompts", "ladder_roles", "ladder_data",
           "training_data", "routing", "source_check")
ARMS = ("step1", "step2", "step4", "ws", "direct", "vote4", "program", "exact")
SCORED_ROLES = ("node", "merge")
PERSON, INT, UNIT = prompts.PERSON, prompts.INT, prompts.UNIT
LINE = re.compile(
    rf"^\s*S(?P<sid>[1-9]\d*)\s*:\s*(?P<owner>{PERSON})\s*=\s*"
    rf"(?:(?P<source>{PERSON})\s+(?P<previous>{INT})\s*(?P<op>[+-])\s*(?P<delta>\d+)\s*=\s*)?"
    rf"(?P<value>{INT})\s+(?P<unit>{UNIT})\s*$", re.IGNORECASE)
COMPARE = re.compile(
    rf"^\s*Compare\s*:\s*({PERSON})\s+({INT})\s*-\s*({PERSON})\s+({INT})\s*=\s*({INT})\s+({UNIT})\s*$",
    re.IGNORECASE)
INSUFFICIENT = "INSUFFICIENT"
NODE_LINES = (
    "Work out the amount one statement at a time. Write one line per statement: 'S1: Ava = 12 apples' for a "
    "stated amount, 'S2: Mia = Ava 12 - 3 = 9 apples' for a comparison, using + or - in the direction from the "
    "person already known to the new person."
)
REVIEW_CHOICES = ("Check: valid", "Check: invalid")


# ---------------------------------------------------------------- chains and nodes

def chain_from_steps(child):
    """A training parent's child as a chain: statement IDs, holders and gold values in order."""
    steps = child["steps"]
    return {"path": [s["sid"] for s in steps], "holders": [s["owner"] for s in steps],
            "values": [int(s["value"]) for s in steps]}


def chain_from_reference(child):
    return {"path": list(child["path"]), "holders": list(child["holders"]), "values": list(child["values"])}


def question_owners(case):
    """(unit, [first person, second person], sign) with the people as written in the document."""
    parsed = query(case)
    if not parsed:
        return None
    unit, left, right, sign = parsed
    return unit, [roles.display(case, left), roles.display(case, right)], sign


def supplied_chains(case):
    """The privileged structure: the oracle route of each person in the question, in question order."""
    asked = question_owners(case)
    if not asked:
        return None
    chains = [roles.oracle_route(case, owner) for owner in asked[1]]
    return None if any(c is None for c in chains) else chains


def node_indices(depth, k, m):
    """Chain positions of node m: the stated amount and the first relations for m = 0; later relations after."""
    start, end = roles.chunk_spans(depth, k)[m]
    return list(range(0, end + 1)) if m == 0 else list(range(start + 1, end + 1))


def node_spec(case, chain, k, m, unit, carry=None, drop=None):
    """The public content of one node: given amount (m > 0), statements, owner. `drop` removes one statement."""
    lines = case["document"].splitlines()
    depth = len(chain["path"]) - 1
    start, end = roles.chunk_spans(depth, k)[m]
    idx = node_indices(depth, k, m)
    if drop is not None:
        idx = [i for j, i in enumerate(idx) if j != drop]
    given = None if m == 0 else (chain["holders"][start], carry)
    return {"given": given, "statements": [lines[chain["path"][i] - 1] for i in idx], "indices": idx,
            "owner": chain["holders"][end], "unit": unit}


def given_spec(case, chain, start, k, unit):
    """A node in the given form starting at any chain position (training only)."""
    lines = case["document"].splitlines()
    end = min(start + k, len(chain["path"]) - 1)
    idx = list(range(start + 1, end + 1))
    return {"given": (chain["holders"][start], chain["values"][start]),
            "statements": [lines[chain["path"][i] - 1] for i in idx], "indices": idx,
            "owner": chain["holders"][end], "unit": unit}


def node_prompt(spec):
    given = f"Given: {spec['given'][0]} has {spec['given'][1]} {spec['unit']}.\n" if spec["given"] else ""
    body = "\n".join(f"S{j}: {s}" for j, s in enumerate(spec["statements"], 1))
    start = " Start from the given amount." if spec["given"] else ""
    return (f"{given}Statements:\n{body}\nQuestion: How many {spec['unit']} does {spec['owner']} have?\n\n"
            f"{NODE_LINES}{start} End with 'Value: {spec['owner']} = <integer> {spec['unit']}', or write only "
            f"'{INSUFFICIENT}' if the statements do not determine the amount.")


def node_target(spec, chain):
    """Gold working for a node, from the chain's gold values."""
    out, values, holders = [], chain["values"], chain["holders"]
    for j, i in enumerate(spec["indices"], 1):
        if i == 0:
            out.append(f"S{j}: {holders[0]} = {values[0]} {spec['unit']}")
        else:
            previous, delta = values[i - 1], values[i] - values[i - 1]
            out.append(f"S{j}: {holders[i]} = {holders[i - 1]} {previous} {'+' if delta >= 0 else '-'} "
                       f"{abs(delta)} = {values[i]} {spec['unit']}")
    final = values[spec["indices"][-1]]
    return "\n".join(out + [f"Value: {spec['owner']} = {final} {spec['unit']}"])


def parse_node(text, owner, unit):
    """(value, insufficient): value is None unless the final line names the owner and unit."""
    last = prompts.last_line(text)
    if last.strip().upper() == INSUFFICIENT:
        return None, True
    parsed = prompts.child_value(text)
    if not parsed or parsed[0].casefold() != owner.casefold() or parsed[2].casefold() != unit.casefold():
        return None, False
    return parsed[1], False


def check_node(text, spec):
    """C (task code): every line follows its statement in order, the arithmetic holds, amounts chain from the
    given amount, and the value line repeats the last amount. 1 or 0."""
    lines = [s for s in text.splitlines() if s.strip()]
    value = prompts.child_value(text)
    if value is None or len(lines) - 1 != len(spec["statements"]):
        return 0
    known = (spec["given"][0].casefold(), int(spec["given"][1])) if spec["given"] else None
    unit = spec["unit"].casefold()
    for j, (line, statement) in enumerate(zip(lines[:-1], spec["statements"]), 1):
        m, fact = LINE.fullmatch(line.strip()), parse_fact(statement)
        if not m or fact is None or int(m["sid"]) != j or m["unit"].casefold() != unit or fact.unit != unit:
            return 0
        owner, amount = m["owner"].casefold(), int(m["value"])
        if fact.other is None:
            if m["source"] or owner != fact.subject or amount != fact.amount:
                return 0
        else:
            if not m["source"] or known is None:
                return 0
            source, previous = m["source"].casefold(), int(m["previous"])
            if (source, previous) != known or {owner, source} != {fact.subject, fact.other} or owner == source:
                return 0
            delta = int(m["delta"]) * (1 if m["op"] == "+" else -1)
            if delta != (fact.amount if owner == fact.subject else -fact.amount) or previous + delta != amount:
                return 0
        known = (owner, amount)
    if (value[0].casefold() != spec["owner"].casefold() or value[2].casefold() != unit
            or known is None or value[1] != known[1]):
        return 0
    return 1


# ---------------------------------------------------------------- merge and whole-question prompts

def compare_text(names, amounts, sign, unit):
    """Gold Compare and Answer lines (prompts.FINISH: for 'fewer/less', subtract A's amount from B's)."""
    (a, b), (x, y) = names, amounts
    if sign > 0:
        return f"Compare: {a} {x} - {b} {y} = {x - y} {unit}\nAnswer: {x - y}"
    return f"Compare: {b} {y} - {a} {x} = {y - x} {unit}\nAnswer: {y - x}"


def merge_prompt(case, names, amounts, unit):
    given = "\n".join(f"{n} has {v} {unit}." for n, v in zip(names, amounts))
    return f"{given}\nQuestion: {case['question']}\n\nAnswer the question from these two amounts. {prompts.FINISH}"


def check_merge(text, names, amounts, sign, unit):
    """C for the merge node: the Compare line uses the given amounts in the question's order and its
    subtraction holds, and the answer repeats its result."""
    lines = [s for s in text.splitlines() if s.strip()]
    answer = prompts.answer(text)
    if answer is None or len(lines) < 2:
        return 0
    m = COMPARE.fullmatch(lines[-2].strip())
    if not m:
        return 0
    order = [0, 1] if sign > 0 else [1, 0]
    expected = [(names[i].casefold(), amounts[i]) for i in order]
    got = [(m[1].casefold(), int(m[2])), (m[3].casefold(), int(m[4]))]
    ok = got == expected and int(m[2]) - int(m[4]) == int(m[5]) == answer and m[6].casefold() == unit.casefold()
    return int(ok)


def ws_prompt(case, chains):
    """WS: the whole question with the same structure (each chain's statements in order) in the prompt."""
    lines, parts, n = case["document"].splitlines(), [], 0
    for chain in chains:
        parts.append(f"Chain for {chain['holders'][-1]}:")
        for sid in chain["path"]:
            n += 1
            parts.append(f"S{n}: {lines[sid - 1]}")
    return ("\n".join(parts) + f"\nQuestion: {case['question']}\n\nSolve one chain at a time, in the order given. "
            f"{prompts.TRACE} {prompts.FINISH}")


def ws_target(chains, unit, sign):
    out, n = [], 0
    for chain in chains:
        for i in range(len(chain["path"])):
            n += 1
            h, v = chain["holders"], chain["values"]
            if i == 0:
                out.append(f"S{n}: {h[0]} = {v[0]} {unit}")
            else:
                d = v[i] - v[i - 1]
                out.append(f"S{n}: {h[i]} = {h[i - 1]} {v[i - 1]} {'+' if d >= 0 else '-'} {abs(d)} = {v[i]} {unit}")
    names = [c["holders"][-1] for c in chains]
    return "\n".join(out) + "\n" + compare_text(names, [c["values"][-1] for c in chains], sign, unit)


def review_prompt(context, working):
    """R: the same model reviews one node. `context` is the node's (or merge's) prompt without its task."""
    return (f"{context}\n\nWorking to check:\n{working}\nCheck every line against its statement and its "
            f"arithmetic. Write '{REVIEW_CHOICES[0]}' if every line and the final line are correct, otherwise "
            f"'{REVIEW_CHOICES[1]}'.")


def context_of(prompt):
    return prompt.split("\n\n")[0]


# ---------------------------------------------------------------- training examples and worked examples

def pick(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def parent_examples(row, idx, spec):
    """Every Section 39 example from one short training parent, with metadata for choosing worked examples."""
    from .ladder_data import program_examples
    from .training_data import assemble
    case = {k: row[k] for k in ("id", "document", "question")}
    unit, names, sign = question_owners(case)
    by_name = {c["name"].casefold(): c for c in row["children"]}
    chains = [chain_from_steps(by_name[n.casefold()]) for n in names]
    out, seen = [], set()

    def add(kind, prompt, target, **meta):
        if (prompt, target) in seen:
            return
        seen.add((prompt, target))
        out.append({"id": f"{row['id']}/{len(out)}/{kind}", "prompt": prompt, "target": target, "kind": kind, **meta})

    for c, chain in enumerate(chains):
        depth = len(chain["path"]) - 1
        for k in spec["ks"]:
            for m in range(len(roles.chunk_spans(depth, k))):
                start = roles.chunk_spans(depth, k)[m][0]
                carry = chain["values"][start] if m else None
                node = node_spec(case, chain, k, m, unit, carry)
                add("node", node_prompt(node), node_target(node, chain), k=k, given=m > 0,
                    relations=len(node["indices"]) - (m == 0))
                if len(node["statements"]) >= 2 and pick("insufficient", row["id"], c, k, m) % spec["insufficient_every"] == 0:
                    drop = pick("drop", row["id"], c, k, m) % len(node["statements"])
                    add("insufficient", node_prompt(node_spec(case, chain, k, m, unit, carry, drop)), INSUFFICIENT, k=k)
            if depth:  # every k also gets a node in the given form from the stated amount
                node = given_spec(case, chain, 0, k, unit)
                add("node", node_prompt(node), node_target(node, chain), k=k, given=True, relations=len(node["indices"]))
    # The generator's training parents all have positive answers; the panels are balanced over positive, zero and
    # negative. Half the parents (by hash) ask the comparison with the two people swapped, so the gold answer is
    # negated: the examples that end in an answer (merge, ws, direct, program) are then about half negative.
    # Node examples ask about one person at a time and are the same either way. Gold only (option (b)).
    flipped = pick("flip", row["id"]) % 2 == 1
    if flipped:
        row = swapped(row)
        case = {k: row[k] for k in ("id", "document", "question")}
        unit, names, sign = question_owners(case)
        chains = [chain_from_steps(by_name[n.casefold()]) for n in names]
    amounts = [c["values"][-1] for c in chains]
    answer = {"answer": row["answer"], "flipped": flipped}
    add("merge", merge_prompt(case, names, amounts, unit), compare_text(names, amounts, sign, unit), **answer)
    add("ws", ws_prompt(case, chains), ws_target(chains, unit, sign), **answer)
    direct = next(e for e in assemble(row, idx, 1) if e["id"].endswith("/direct"))
    add("direct", direct["prompt"], direct["target"], **answer)
    whole = next(e for e in program_examples(row, idx) if e["id"].endswith("/whole_program"))
    add("program", whole["prompt"], whole["target"], **answer)
    return out


QUESTION = re.compile(r"(?P<head>.* does )(?P<a>.+?)(?P<mid> have (?:more|less|fewer) than )(?P<b>.+?)(?P<tail>\?)")


def swapped(row):
    """The training parent with the two people of its comparison question swapped and the answer negated."""
    m = QUESTION.fullmatch(row["question"])
    if not m:
        raise ValueError(f"Unexpected comparison question on training row {row['id']}: {row['question']}")
    question = m["head"] + m["b"] + m["mid"] + m["a"] + m["tail"]
    out = {**row, "question": question, "answer": -int(row["answer"])}
    before, after = (question_owners({k: r[k] for k in ("id", "document", "question")}) for r in (row, out))
    if after is None or after[1] != before[1][::-1] or after[2] != before[2]:
        raise ValueError(f"Swapping the question changed more than its order on training row {row['id']}")
    return out


def all_parent_examples(source, spec):
    parents = read_json(source)
    if len(parents) != spec["parents"] or len({row["id"] for row in parents}) != len(parents):
        raise ValueError("Training parent count or IDs differ from the configured allocation")
    parents.sort(key=lambda row: hashlib.sha256(("mix|" + row["id"]).encode()).digest())
    return [e for i, row in enumerate(parents) for e in parent_examples(row, i, spec)]


def training_examples(source, spec):
    """train.py entry point (roles: [stepsolve]); gold, generated parents only (option (b))."""
    return [{"id": e["id"], "prompt": e["prompt"], "target": e["target"]} for e in all_parent_examples(source, spec)]


def worked_examples(source, spec, shots):
    """Fixed worked examples for the frozen arms, chosen by hash from the training parents.

    node, per k: one from the stated amount and the rest in the given form, each with k relations.
    review: one correct node and one with an arithmetic slip (in the prompt only; nothing is trained on it).
    """
    examples = sorted(all_parent_examples(source, spec), key=lambda e: pick("shot", e["id"]))
    chosen = {}
    for k in spec["ks"]:
        anchored = [e for e in examples if e["kind"] == "node" and e["k"] == k and not e["given"] and e["relations"] == k]
        given = [e for e in examples if e["kind"] == "node" and e["k"] == k and e["given"] and e["relations"] == k]
        chosen[f"node{k}"] = [(e["prompt"], e["target"]) for e in (anchored[:1] + given[:shots - 1])]
    for kind in ("merge", "ws", "direct", "program"):
        # both answer signs: the first example by hash of each sign, then the rest in hash order
        pool = [e for e in examples if e["kind"] == kind]
        first = [next(e for e in pool if e["answer"] > 0), next(e for e in pool if e["answer"] < 0)]
        picked = (first + [e for e in pool if all(e is not f for f in first)])[:shots]
        chosen[kind] = [(e["prompt"], e["target"]) for e in sorted(picked, key=lambda e: pick("shot", e["id"]))]
    good = next(e for e in examples if e["kind"] == "node" and e["given"] and e["relations"] == 2)
    bad = next(e for e in examples if e["kind"] == "node" and e["given"] and e["relations"] == 2 and e is not good)
    lines = bad["target"].splitlines()
    m = LINE.fullmatch(lines[0])
    lines[0] = lines[0][:m.start("value")] + str(int(m["value"]) + 2) + lines[0][m.end("value"):]
    chosen["review"] = [(review_prompt(context_of(good["prompt"]), good["target"]), REVIEW_CHOICES[0]),
                        (review_prompt(context_of(bad["prompt"]), "\n".join(lines)), REVIEW_CHOICES[1])]
    return chosen


# ---------------------------------------------------------------- pipelines

def request(role, prompt, cap, shots=None, sample=None, choices=None):
    return {"role": role, "prompt": prompt, "cap": int(cap), "shots": shots or [], "sample": sample,
            "choices": list(choices) if choices else None}


def ask(*requests):
    records = yield list(requests)
    return records


def node_cap(caps, spec):
    return caps["per_line"] * (len(spec["statements"]) + 1)


def solve_chain(case, chain, k, unit, settings, shots, signals):
    caps, depth = settings["caps"], len(chain["path"]) - 1
    nodes, carry = [], None
    for m in range(len(roles.chunk_spans(depth, k))):
        spec = node_spec(case, chain, k, m, unit, carry)
        prompt = node_prompt(spec)
        cap = node_cap(caps, spec)
        (record,) = yield from ask(request("node", prompt, cap, shots.get(f"node{k}")))
        value, insufficient = parse_node(record["text"], spec["owner"], unit)
        node = {"m": m, "key": record["key"], "text": record["text"], "value": value, "insufficient": insufficient,
                "carry_in": carry, "P": record.get("mean_logprob"), "P_line": record.get("line_logprob"),
                "C": check_node(record["text"], spec)}
        if signals:
            extra, review = yield from ask(
                request("node", prompt, cap, shots.get(f"node{k}"), sample=1),
                request("review", review_prompt(context_of(prompt), record["text"]), 0, shots.get("review"),
                        choices=REVIEW_CHOICES))
            node.update(extra_key=extra["key"], review_key=review["key"])
            node["extra_value"] = parse_node(extra["text"], spec["owner"], unit)[0]
            node["A"] = int(value is not None and node["extra_value"] == value)
            node["R"] = review_probability(review)
        nodes.append(node)
        if value is None:
            break
        carry = value
    complete = len(nodes) == len(roles.chunk_spans(depth, k)) and nodes[-1]["value"] is not None
    return {"target": chain["holders"][-1], "k": k, "nodes": nodes,
            "endpoint": nodes[-1]["value"] if complete else None}


def review_probability(record):
    import math
    a, b = record["choice_logprobs"]
    top = max(a, b)
    return math.exp(a - top) / (math.exp(a - top) + math.exp(b - top))


def step_arm(case, k, settings, shots, signals):
    from .ladder import parallel
    chains = supplied_chains(case)
    if chains is None:
        return {"answer": None, "error": "no_structure"}
    unit, names, sign = question_owners(case)
    solved = yield from parallel(*(solve_chain(case, c, k, unit, settings, shots, signals) for c in chains))
    result = {"answer": None, "chains": solved, "merge": None}
    amounts = [s["endpoint"] for s in solved]
    if any(a is None for a in amounts):
        return result
    prompt = merge_prompt(case, names, amounts, unit)
    (record,) = yield from ask(request("merge", prompt, settings["caps"]["merge"], shots.get("merge")))
    merge = {"key": record["key"], "text": record["text"], "value": prompts.answer(record["text"]),
             "P": record.get("mean_logprob"), "P_line": record.get("line_logprob"),
             "C": check_merge(record["text"], names, amounts, sign, unit)}
    if signals:
        extra, review = yield from ask(
            request("merge", prompt, settings["caps"]["merge"], shots.get("merge"), sample=1),
            request("review", review_prompt(context_of(prompt), record["text"]), 0, shots.get("review"),
                    choices=REVIEW_CHOICES))
        merge.update(extra_key=extra["key"], review_key=review["key"])
        merge["extra_value"] = prompts.answer(extra["text"])
        merge["A"] = int(merge["value"] is not None and merge["extra_value"] == merge["value"])
        merge["R"] = review_probability(review)
    result.update(answer=merge["value"], merge=merge)
    return result


def whole_cap(caps, case):
    updates = len(case["document"].splitlines()) - 2
    return max(caps["whole_min"], caps["whole_per_update"] * updates)


def whole_arm(case, kind, settings, shots):
    caps = settings["caps"]
    if kind == "exact":  # code executes the supplied structure; returns before the first yield
        return {"answer": solve_source(case)}
    if kind == "program":
        updates = len(case["document"].splitlines()) - 2
        cap = max(caps["program_min"], caps["program_per_update"] * (updates + 3))
        (record,) = yield from ask(request("program", programs.whole_prompt(case), cap, shots.get("program")))
        executed = programs.safe_run(record["text"])
        return {"answer": executed[0].get("answer") if executed else None, "valid_program": executed is not None,
                "key": record["key"]}
    if kind == "ws":
        chains = supplied_chains(case)
        if chains is None:
            return {"answer": None, "error": "no_structure"}
        (record,) = yield from ask(request("ws", ws_prompt(case, chains), whole_cap(caps, case), shots.get("ws")))
        return {"answer": prompts.answer(record["text"]), "key": record["key"]}
    prompt, cap = prompts.make_prompt("direct", case), whole_cap(caps, case)
    if kind == "direct":
        (record,) = yield from ask(request("direct", prompt, cap, shots.get("direct")))
        return {"answer": prompts.answer(record["text"]), "key": record["key"]}
    if kind == "vote4":  # greedy plus samples 1..n; the most common answer, ties to the earliest
        records = yield from ask(request("direct", prompt, cap, shots.get("direct")),
                                 *(request("direct", prompt, cap, shots.get("direct"), sample=s)
                                   for s in range(1, settings["vote_samples"] + 1)))
        answers = [prompts.answer(r["text"]) for r in records]
        counts = Counter(a for a in answers if a is not None)
        top = max(counts.values()) if counts else 0
        return {"answer": next((a for a in answers if a is not None and counts[a] == top), None), "samples": answers,
                "keys": [r["key"] for r in records]}
    raise ValueError(kind)


def pipeline(case, arm, settings, shots, signals_ks):
    if arm.startswith("step"):
        k = int(arm[4:])
        return step_arm(case, k, settings, shots, k in signals_ks)
    return whole_arm(case, arm, settings, shots)


# ---------------------------------------------------------------- driver and model runner

def request_key(weights_id, req):
    blob = json.dumps([weights_id, req["role"], req["prompt"], req["shots"], req["cap"], req["sample"],
                       req["choices"]], ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def drive(tasks, runner, ledger, log=print):
    """Advance every pipeline in rounds; each distinct request is generated once and cached in the ledger."""
    results, active = {}, {}
    for name, p in tasks.items():
        try:
            active[name] = (p, p.send(None))
        except StopIteration as stop:
            results[name] = stop.value
    round_number = 0
    while active:
        round_number += 1
        keyed = {}
        for _, wanted in active.values():
            for req in wanted:
                req["key"] = request_key(runner.weights_id, req)
                keyed.setdefault(req["key"], req)
        missing = [req for key, req in keyed.items() if key not in ledger.records]
        if missing:
            ledger.add(runner.generate(missing))
        log(f"round {round_number}: {len(active)} pipelines, {len(keyed)} requests, {len(missing)} generated")
        following = {}
        for name, (p, wanted) in active.items():
            try:
                following[name] = (p, p.send([ledger.records[req["key"]] for req in wanted]))
            except StopIteration as stop:
                results[name] = stop.value
        active = following
    return results


def encode(tokenizer, prompt, shots):
    messages = []
    for shot_prompt, shot_target in shots:
        messages += [{"role": "user", "content": shot_prompt}, {"role": "assistant", "content": shot_target}]
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)


def last_line_mean(tokenizer, tokens, logprobs):
    """Mean log-probability of the tokens of the final non-empty line (EOS excluded)."""
    pieces = [tokenizer.decode([t]) for t in tokens]
    end = len(pieces)
    while end and not pieces[end - 1].strip():
        end -= 1
    start = end
    while start and "\n" not in pieces[start - 1]:
        start -= 1
    if start and pieces[start - 1].split("\n")[-1].strip():  # the newline token also carries line text
        start -= 1
    chosen = logprobs[start:end]
    return sum(chosen) / len(chosen) if chosen else None


def line_means(tokenizer, tokens, logprobs):
    """[text, mean log-probability] for each non-empty output line; a token belongs to the line it starts in."""
    lines, text, values = [], "", []
    for token, value in zip(tokens, logprobs, strict=True):
        piece = tokenizer.decode([token])
        head, *rest = piece.split("\n")
        text, values = text + head, values + [value]
        for part in rest:
            if text.strip():
                lines.append([text.strip(), sum(values) / len(values)])
            text, values = part, []
    if text.strip() and values:
        lines.append([text.strip(), sum(values) / len(values)])
    return lines


def load_weights(wrapper, path):
    """A LoRA adapter (train.py) or a full set of trained weights (train.py --full)."""
    import torch
    from .model import load_adapter
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "adapter" in checkpoint:
        load_adapter(wrapper, path)
        return
    for field in ("model_id", "revision"):
        if checkpoint[field] != getattr(wrapper, field):
            raise ValueError(f"Weights {field} does not match the configured base model")
    dtype = next(wrapper.lm.parameters()).dtype
    missing, unexpected = wrapper.lm.load_state_dict({k: v.to(dtype) for k, v in checkpoint["full"].items()},
                                                     strict=False)
    tied = {"lm_head.weight"} if wrapper.lm.config.tie_word_embeddings else set()
    if unexpected or set(missing) - tied:
        raise ValueError(f"Full weights do not match the decoder: missing {missing[:3]}, unexpected {unexpected[:3]}")
    wrapper.lm.eval()


class Runner:
    """Greedy or sampled generation with the log-probability of each greedy token, and choice scoring."""

    def __init__(self, config, weights, batch_size):
        from .model import load_model
        self.wrapper, self.tokenizer = load_model(config["model"])
        self.batch_size = batch_size
        if weights is None:
            self.weights_id = f"base:{config['model']['checkpoint']}@{config['model']['revision']}"
        else:
            load_weights(self.wrapper, weights)
            self.weights_id = sha256(weights)

    def generate(self, requests):
        import torch
        groups = {}
        for req in requests:
            groups.setdefault((req["cap"], req["sample"], req["choices"] is not None,
                               req["role"] in SCORED_ROLES and req["sample"] is None), []).append(req)
        rows = []
        for (cap, sample, is_choice, scored), group in groups.items():
            entries = sorted(({"req": r, "tokens": encode(self.tokenizer, r["prompt"], r["shots"])} for r in group),
                             key=lambda e: (len(e["tokens"]), e["req"]["key"]))
            for begin in range(0, len(entries), self.batch_size):
                batch = entries[begin:begin + self.batch_size]
                if is_choice:
                    rows += self.choose(batch)
                else:
                    rows += self.run(batch, cap, sample, scored)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return rows

    def run(self, batch, cap, sample, scored):
        import time
        import torch
        from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList
        from .model import synchronize
        lm, tok = self.wrapper.lm, self.tokenizer
        device = next(lm.parameters()).device
        width = max(len(e["tokens"]) for e in batch)
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(e["tokens"])) + e["tokens"] for e in batch], device=device)
        mask = torch.tensor([[0] * (width - len(e["tokens"])) + [1] * len(e["tokens"]) for e in batch], device=device)
        configured = lm.generation_config.eos_token_id
        ends = list(configured) if isinstance(configured, (list, tuple)) else [configured]
        ends = list(dict.fromkeys(x for x in [*ends, tok.eos_token_id] if x is not None))
        kwargs = dict(num_beams=1, max_new_tokens=cap, eos_token_id=ends, pad_token_id=pad, use_cache=True)
        if sample is None:
            generation = GenerationConfig(do_sample=False, **kwargs)
        else:
            generation = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.95, **kwargs)
            seed = int(hashlib.sha256(json.dumps([sample] + [e["req"]["key"] for e in batch]).encode()).hexdigest()[:8], 16)
            torch.manual_seed(seed)
        best = []

        class Greedy(LogitsProcessor):  # greedy picks the arg-max, so its log-probability is the row maximum
            def __call__(self, input_ids, scores):
                best.append(torch.log_softmax(scores.float(), dim=-1).max(dim=-1).values.cpu())
                return scores

        processors = LogitsProcessorList([Greedy()]) if scored else None
        synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = lm.generate(input_ids=ids, attention_mask=mask, generation_config=generation,
                                 logits_processor=processors, logits_to_keep=1)
        synchronize(device)
        seconds = time.perf_counter() - started
        rows = []
        for b, (entry, sequence) in enumerate(zip(batch, output[:, width:].tolist())):
            stop = next((i + 1 for i, t in enumerate(sequence) if t in ends), None)
            used = sequence[:stop]
            body = used[:-1] if stop is not None else used
            row = {"key": entry["req"]["key"], "role": entry["req"]["role"], "sample": sample,
                   "weights": self.weights_id, "text": tok.decode(used, skip_special_tokens=True),
                   "stop": "eos" if stop is not None else "cap", "input_tokens": len(entry["tokens"]),
                   "output_tokens": len(used), "seconds": seconds / len(batch)}
            if scored:
                logprobs = [float(best[t][b]) for t in range(len(body))]
                row["line_logprob"] = last_line_mean(tok, body, logprobs)
                row["mean_logprob"] = sum(logprobs) / len(logprobs) if logprobs else None
                if entry["req"].get("lines"):  # whole-question outputs: lets a reasoning line be pointed at
                    row["line_logprobs"] = line_means(tok, body, logprobs)
            rows.append(row)
        return rows

    def choose(self, batch):
        """Sum of log-probabilities of each choice continuation after the prompt (teacher forced)."""
        import time
        import torch
        lm, tok = self.wrapper.lm, self.tokenizer
        device = next(lm.parameters()).device
        sequences = []
        for e in batch:
            for choice in e["req"]["choices"]:
                sequences.append((e["tokens"], tok.encode(choice, add_special_tokens=False)))
        width = max(len(p) + len(c) for p, c in sequences)
        ids = torch.tensor([p + c + [tok.pad_token_id] * (width - len(p) - len(c)) for p, c in sequences], device=device)
        mask = torch.tensor([[1] * (len(p) + len(c)) + [0] * (width - len(p) - len(c)) for p, c in sequences],
                            device=device)
        started = time.perf_counter()
        with torch.inference_mode():
            states = lm.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
            scores = []
            for row, (p, c) in enumerate(sequences):
                logits = lm.lm_head(states[row, len(p) - 1:len(p) + len(c) - 1]).float()
                picked = torch.log_softmax(logits, dim=-1).gather(1, torch.tensor(c, device=device)[:, None])
                scores.append(float(picked.sum()))
        seconds = time.perf_counter() - started
        rows, at = [], 0
        for e in batch:
            n = len(e["req"]["choices"])
            rows.append({"key": e["req"]["key"], "role": e["req"]["role"], "sample": None, "weights": self.weights_id,
                         "choice_logprobs": scores[at:at + n], "input_tokens": len(e["tokens"]),
                         "seconds": seconds / len(batch)})
            at += n
        return rows


# ---------------------------------------------------------------- run

def manifest(config_path, model_name, weights, inputs_path, arms, signals_ks, ids):
    code = {name: sha256(Path(__file__).with_name(name + ".py")) for name in MODULES}
    return {"mode": "stepsolve", "config_sha256": sha256(config_path), "model": model_name,
            "weights_sha256": sha256(weights) if weights else None, "frozen": weights is None,
            "inputs_sha256": sha256(inputs_path), "arms": list(arms), "signals_k": sorted(signals_ks),
            "code": code, "ids": ids}


def run(config_path, model_name, weights, inputs, directory, arms, signals_ks=(), limit=None, runner=None, log=print):
    config = select_model(load_config(config_path), model_name)
    settings = config["stepsolve"]
    unknown = set(arms) - set(ARMS)
    if unknown or not arms:
        raise ValueError(f"Unknown or empty arms: {sorted(unknown)}")
    panel = read_json(inputs)[:limit]
    if not panel or any(set(row) != {"id", "document", "question"} for row in panel):
        raise ValueError("Inputs must be a nonempty list of public {id, document, question} rows")
    if len({row["id"] for row in panel}) != len(panel):
        raise ValueError("Question IDs must be unique")
    shots = {}
    if weights is None:  # frozen: worked examples in every prompt
        shots = worked_examples(config["data"]["train"], config["training"], settings["shots"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".writer.lock"), timeout=0):
        receipt = manifest(config_path, model_name, weights, inputs, arms, signals_ks, [c["id"] for c in panel])
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != receipt:
            raise ValueError(f"Incompatible run in {directory}. Choose a fresh output directory.")
        write_json(path, receipt)
        if runner is None:
            runner = Runner(config, weights, settings["batch_size"])
        from .ladder import Ledger
        ledger = Ledger(directory / "generations.jsonl")
        tasks = {(case["id"], arm): pipeline(case, arm, settings, shots, set(signals_ks)) for case in panel for arm in arms}
        results = drive(tasks, runner, ledger, log)
        rows = [{"id": case["id"], **{arm: results[(case["id"], arm)] for arm in arms}} for case in panel]
        write_json(directory / "outputs.json", rows)
        write_json(directory / "completed.json", {
            "manifest_sha256": sha256(path), "n": len(rows), "outputs_sha256": sha256(directory / "outputs.json"),
            "generations": len(ledger.records)})
        log(f"Complete: {directory / 'outputs.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/stepsolve.yaml"))
    parser.add_argument("--model", required=True, help="An entry of the config's `models` (0.8b, 2b, 4b)")
    parser.add_argument("--weights", type=Path, help="LoRA adapter or full weights from train.py; none = frozen")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--signals-k", nargs="*", type=int, default=[],
                        help="Node sizes whose nodes also get the extra solve (A) and the review (R)")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.config, args.model, args.weights, args.inputs, args.output, args.arms, args.signals_k, args.limit)


if __name__ == "__main__":
    main()
