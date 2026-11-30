"""Training examples for the router, verifier and evaluator roles, built only from short parents.

Every example comes from the 512 annotated training parents (at most four updates per operand).
Selections are fixed by hashing the parent ID, so the mixture is reproducible.
"""

import hashlib
import re

from . import ladder_roles as roles
from . import programs
from .prompts import make_prompt
from .training_data import child_text, tamper

OPERAND_ERRORS = ("sign", "arithmetic", "amount", "citation", "missing", "value")
COMPARE_ERRORS = ("swap", "compare")
ROUTER_ERRORS = ("format", "wrong_link", "discontinuous", "bad_anchor", "continue_mismatch")


def pick(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def case_of(row):
    return {k: row[k] for k in ("id", "document", "question")}


def ordered_children(row):
    return sorted(row["children"], key=lambda c: row["question"].index(c["name"]))


def render(step, unit, sid=None):
    """One working line; unlike training_data.render_fact this allows inconsistent arithmetic."""
    sid = step["sid"] if sid is None else sid
    if step["from"] is None:
        return f"S{sid}: {step['owner']} = {step['value']} {unit}"
    op = "+" if step["delta"] >= 0 else "-"
    return (f"S{sid}: {step['owner']} = {step['from']} {step['previous']} {op} "
            f"{abs(step['delta'])} = {step['value']} {unit}")


def working(steps, unit, name, value, ids):
    lines = [render(s, unit, i) for s, i in zip(steps, ids) if s is not None]
    return "\n".join(lines + [f"Value: {name} = {value} {unit}"])


def corrupt(child, kind, salt, ids=None):
    """Return (working, first bad line ID or 'value', reason, reported value) for one error type."""
    steps = [dict(s) for s in child["steps"]]
    ids = list(ids or [s["sid"] for s in steps])
    unit, depth = child["unit"], len(steps) - 1
    if depth < 1 and kind not in ("value",):
        return None
    j = 1 + salt % depth if depth else 0
    shown = list(steps)
    label, reason = (ids[j], kind)

    def propagate(start):
        for k in range(start, len(steps)):
            steps[k]["previous"] = steps[k - 1]["value"]
            steps[k]["value"] = steps[k]["previous"] + steps[k]["delta"]

    if kind == "sign":
        steps[j]["delta"] = -steps[j]["delta"]
        steps[j]["value"] = steps[j]["previous"] + steps[j]["delta"]
        propagate(j + 1)
    elif kind == "arithmetic":
        steps[j]["value"] = steps[j]["previous"] + steps[j]["delta"] + (1, -1, 2, -2, 10)[salt % 5]
        propagate(j + 1)
    elif kind == "amount":
        magnitude = abs(steps[j]["delta"]) + (1, 2, 3)[salt % 3]
        steps[j]["delta"] = magnitude if steps[j]["delta"] > 0 else -magnitude
        steps[j]["value"] = steps[j]["previous"] + steps[j]["delta"]
        propagate(j + 1)
    elif kind == "citation":
        others = [i for i in ids if i != ids[j]]
        ids[j] = others[salt % len(others)]
        label = ids[j]  # the line is labelled by the ID it displays
    elif kind == "missing":
        if depth < 2:
            return None
        j = 1 + salt % (depth - 1)
        shown = steps[:j] + [None] + steps[j + 1:]
        label = ids[j + 1]
    elif kind == "value":
        value = steps[-1]["value"] + (1, -1, 3, -3)[salt % 4]
        text = working(steps, unit, child["name"], value, ids)
        return text, "value", "value", value
    else:
        raise ValueError(kind)
    shown = [s if s is None else steps[k] for k, s in enumerate(shown)]
    value = steps[-1]["value"]
    return working(shown, unit, child["name"], value, ids), label, reason, value


def route_target(steps, start, budget):
    lines, j = [], start
    while j > 0 and len(lines) < budget:
        lines.append(f"S{steps[j]['sid']}: {steps[j]['owner']} from {steps[j]['from']}")
        j -= 1
    lines.append(f"Anchor: S{steps[0]['sid']}" if j == 0 else f"Continue: {steps[j]['owner']}")
    return "\n".join(lines)


def route_examples(row, idx):
    case, out = case_of(row), []
    for c, child in enumerate(ordered_children(row)):
        steps, depth = child["steps"], len(child["steps"]) - 1
        for draw in range(2):
            h = pick("route", row["id"], c, draw)
            start = depth if h % 2 == 0 else (h // 2) % (depth + 1)
            budget = 1 + (h // 11) % 4
            holder = steps[start]["owner"]
            rejection = None
            if draw == 1 and idx % 4 == 0:
                error = ROUTER_ERRORS[(h // 13) % len(ROUTER_ERRORS)]
                rejection = error.replace("_", " ")
            target = route_target(steps, start, budget)
            arrived = steps[start + 1]["sid"] if start < depth else None
            out.append({"id": f"{row['id']}/route{c}{draw}",
                        "prompt": roles.router_prompt(case, holder, budget, rejection, arrived),
                        "target": target})
    unique = {}
    for example in out:
        unique.setdefault((example["prompt"], example["target"]), example)
    return list(unique.values())


def local_child(row, child):
    """The operand's statements in path order, as a chunk sees them, with local IDs."""
    lines = row["document"].splitlines()
    doc = "\n".join(lines[s["sid"] - 1] for s in child["steps"])
    return {"id": row["id"], "document": doc, "question": row["question"]}, list(range(1, len(child["steps"]) + 1))


def verify_examples(row, idx):
    out = []
    for c, child in enumerate(ordered_children(row)):
        if len(child["steps"]) < 2:
            continue
        local, ids = local_child(row, child)
        h = pick("verify", row["id"], c)
        if h % 9 < 3:
            text = working(child["steps"], child["unit"], child["name"], child["value"], ids)
            target = "Check: valid"
        else:
            made = None
            for shift in range(len(OPERAND_ERRORS)):
                kind = OPERAND_ERRORS[(h // 9 + shift) % len(OPERAND_ERRORS)]
                made = corrupt(child, kind, h // 97, ids)
                if made:
                    break
            text, label, reason, _ = made
            target = ("Check: Value invalid (value)" if label == "value"
                      else f"Check: S{label} invalid ({reason})")
        out.append({"id": f"{row['id']}/verify{c}", "prompt": roles.verifier_prompt(local, text),
                    "target": target})
        if idx % 2 == 0 and c == 0:
            plan = f"Q1: {child['name']} | {child['unit']}\nQ2: {child['name']} | {child['unit']}"
            flagged = ("line", ids[1 + h % (len(ids) - 1)], OPERAND_ERRORS[h % 5])
            prompt = make_prompt("child1", local, {"plan": {"text": plan}}) + "\n" + roles.retry_note(flagged)
            gold = working(child["steps"], child["unit"], child["name"], child["value"], ids)
            out.append({"id": f"{row['id']}/child_retry", "prompt": prompt, "target": gold})
    return out


def compare_lines(row, values):
    left, right = ordered_children(row)
    if re.search(r"\b(?:less|fewer)\s+than\b", row["question"], re.IGNORECASE):
        left, right = right, left
    amount = values[left["name"]] - values[right["name"]]
    compare = (f"Compare: {left['name']} {values[left['name']]} - {right['name']} "
               f"{values[right['name']]} = {amount} {left['unit']}")
    return compare, amount, (left, right)


def evaluate_examples(row, idx, holdout=None):
    case, children = case_of(row), ordered_children(row)
    h = pick("evaluate", row["id"])
    kinds = [k for k in OPERAND_ERRORS + COMPARE_ERRORS if k != holdout]
    texts = {c["name"]: working(c["steps"], c["unit"], c["name"], c["value"], [s["sid"] for s in c["steps"]])
             for c in children}
    values = {c["name"]: c["value"] for c in children}
    target = "Verdict: accept"
    if h % 5 >= 2:
        for shift in range(len(kinds)):
            kind = kinds[(h // 5 + shift) % len(kinds)]
            if kind in COMPARE_ERRORS:
                compare, amount, (left, right) = compare_lines(row, values)
                if kind == "swap":
                    compare = (f"Compare: {right['name']} {values[right['name']]} - {left['name']} "
                               f"{values[left['name']]} = {-amount} {left['unit']}")
                    amount = -amount
                else:
                    wrong = amount + (1, -1, 2, -2)[h % 4]
                    compare = compare.rsplit("=", 1)[0] + f"= {wrong} {left['unit']}"
                    amount = wrong
                body = "\n".join(texts.values()) + f"\n{compare}\nAnswer: {amount}"
                target = "Verdict: reject Compare"
                break
            candidates = [c for c in children if len(c["steps"]) >= 2]
            if not candidates:
                continue
            child = candidates[h % len(candidates)]
            made = corrupt(child, kind, h // 101)
            if made is None:
                continue
            text, label, _, reported = made
            texts[child["name"]] = text
            values[child["name"]] = reported
            target = "Verdict: reject Value" if label == "value" else f"Verdict: reject S{label}"
            break
    if target == "Verdict: accept" or target.startswith("Verdict: reject S") or target.endswith("Value"):
        compare, amount, _ = compare_lines(row, values)
        body = "\n".join(texts.values()) + f"\n{compare}\nAnswer: {amount}"
    prompt = roles.evaluator_prompt(case, [], body)
    return [{"id": f"{row['id']}/evaluate", "prompt": prompt, "target": target}]


def program_examples(row, idx):
    """Chunk programs (local IDs, as chunks see them), merge programs and whole-question programs."""
    case, children = case_of(row), ordered_children(row)
    out = []
    for c, child in enumerate(children):
        local, ids = local_child(row, child)
        prompt = roles.head(local) + programs.chunk_instruction(child["name"], child["unit"])
        out.append({"id": f"{row['id']}/chunk_program{c}", "prompt": prompt,
                    "target": "\n".join(programs.gold_lines(child["steps"], ids))})

    _, _, (left, right) = compare_lines(row, {c["name"]: c["value"] for c in children})
    texts = {c["name"]: child_text(c) for c in children}
    operands = {c["name"]: programs.variable(c["name"]) for c in children}
    if idx % 3 == 1:  # one operand reports a wrong value that its citations do not support
        bad = children[(idx // 3) % 2]
        texts[bad["name"]] = tamper(bad, 0, len(row["document"].splitlines()))
        operands[bad["name"]] = str(bad["value"])
    plan = "\n".join(f"Q{i}: {c['name']} | {c['unit']}" for i, c in enumerate(children, 1))
    history = {"plan": {"text": plan}, "child1": {"text": texts[children[0]["name"]]},
               "child2": {"text": texts[children[1]["name"]]}}
    out.append({"id": f"{row['id']}/merge_program", "prompt": programs.merge_prompt(case, history),
                "target": f"answer = {operands[left['name']]} - {operands[right['name']]}"})

    lines = [line for c in children for line in programs.gold_lines(c["steps"])]
    lines.append(f"answer = {programs.variable(left['name'])} - {programs.variable(right['name'])}")
    out.append({"id": f"{row['id']}/whole_program", "prompt": programs.whole_prompt(case),
                "target": "\n".join(lines)})
    return out


def ladder_examples(row, idx, role_names, spec):
    out = []
    if "program" in role_names:
        out.extend(program_examples(row, idx))
    if "route" in role_names:
        out.extend(route_examples(row, idx))
    if "verify" in role_names:
        out.extend(verify_examples(row, idx))
    if "evaluate" in role_names:
        out.extend(evaluate_examples(row, idx, spec.get("evaluator_holdout")))
    return out
