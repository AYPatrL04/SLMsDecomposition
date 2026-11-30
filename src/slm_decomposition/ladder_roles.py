"""Prompts, parsers and deterministic checks for the learned-component ladder.

The study modules are left unchanged. Chunk prompts reuse the study's child prompt and source-ID
notes, so a chunk call looks like the archived nested calls at any depth. Routes are ordered lists
of original statement IDs from the anchor to the target holder.
"""

import math
import re

from . import programs, prompts
from .routing import INVALID_CITATION, component_layout
from .source_check import parse_fact, query

PERSON = prompts.PERSON
HOP = re.compile(rf"^\s*S([1-9]\d*)\s*:\s*({PERSON})\s+from\s+({PERSON})\s*$", re.IGNORECASE)
ANCHOR = re.compile(r"^\s*Anchor\s*:\s*S([1-9]\d*)\s*$", re.IGNORECASE)
CONTINUE = re.compile(rf"^\s*Continue\s*:\s*({PERSON})\s*$", re.IGNORECASE)
CHECK = re.compile(
    r"^\s*Check\s*:\s*(?:(valid)|S([1-9]\d*)\s+invalid(?:\s*\((\w+)\))?|(Value)\s+invalid(?:\s*\((\w+)\))?)\s*$",
    re.IGNORECASE,
)
VERDICT = re.compile(
    r"^\s*Verdict\s*:\s*(?:(accept)|reject\s+(?:S([1-9]\d*)|(Value)|(Compare)))\s*$", re.IGNORECASE
)
# Local IDs; "S1=R6:" is accepted too (chunk models sometimes copy the original-ID note into the label).
CITED = re.compile(r"^(\s*)\[?S([0-9]+)(?:\s*=\s*R\d+)?\]?(\s*:)", re.IGNORECASE)
REASONS = ("sign", "arithmetic", "amount", "citation", "missing", "value")


def head(case):
    document = "\n".join(f"S{i}: {line}" for i, line in enumerate(case["document"].splitlines(), 1))
    return f"Source statements:\n{document}\nQuestion: {case['question']}\n\n"


def display(case, name):
    """Recover a holder's capitalization from the public text."""
    match = re.search(r"(?<![\w'’-])" + re.escape(name) + r"(?![\w'’-])", case["document"], re.IGNORECASE)
    return match[0] if match else name


# ---------------------------------------------------------------- routes

def oracle_route(case, owner):
    """Anchor-to-target statement IDs and holders from the deterministic controller."""
    layout = component_layout(case)
    if not layout or not owner:
        return None
    lines = case["document"].splitlines()
    for names, path in layout:
        if owner.casefold() in names:
            holder = parse_fact(lines[path[0] - 1]).subject
            holders = [holder]
            for i in path[1:]:
                fact = parse_fact(lines[i - 1])
                holder = fact.other if fact.subject == holder else fact.subject
                holders.append(holder)
            if holders[-1] != owner.casefold():
                return None
            return {"path": path, "holders": [display(case, h) for h in holders]}
    return None


def router_prompt(case, holder, budget, rejection=None, arrived=None):
    """`arrived` is the statement ID through which an earlier call reached `holder` (None at the start).

    A middle person appears in two comparison statements; without the arrival ID the router cannot
    tell which one leads back toward the anchor (P2 revision 1).
    """
    text = head(case) + (
        f"Route step: starting from {holder}, follow the comparison statements back toward a "
        f"statement that gives an amount directly. Follow at most {budget} statements, one per line, "
        f"as 'S<n>: <person> from <other person>', where the first person is the one you are "
        f"tracing. If the person you reach has a directly stated amount, end with 'Anchor: S<n>'. "
        f"Otherwise end with 'Continue: <person>' naming the last person reached."
    )
    if arrived is not None:
        text += f" You reached {holder} through S{arrived}, so do not use S{arrived} again."
    if rejection:
        text += f"\nAn earlier attempt was rejected: {rejection}. Follow only statements that name {holder}."
    return text


def parse_route_step(text):
    """Return (hops, terminal) or None. Hops are (id, holder, previous); terminal is a pair."""
    hops, terminal = [], None
    for line in (s for s in text.splitlines() if s.strip()):
        if terminal is not None:
            return None
        if m := HOP.fullmatch(line):
            hops.append((int(m[1]), m[2], m[3]))
        elif m := ANCHOR.fullmatch(line):
            terminal = ("anchor", int(m[1]))
        elif m := CONTINUE.fullmatch(line):
            terminal = ("continue", m[1])
        else:
            return None
    return (hops, terminal) if terminal else None


def check_route_step(case, state, parsed, budget):
    """Validate one router call against the source. Returns (error, new_state); error is None if valid.

    state = {"holder": current holder, "ids": statement IDs so far (target first), "visited": names}
    """
    if parsed is None:
        return "format", state
    hops, terminal = parsed
    lines = case["document"].splitlines()
    unit = query(case)[0] if query(case) else None
    holder, ids, visited = state["holder"].casefold(), list(state["ids"]), set(state["visited"])
    if len(hops) > budget:
        return "over_budget", state
    for i, name, previous in hops:
        fact = parse_fact(lines[i - 1]) if i <= len(lines) else None
        if fact is None or fact.other is None:
            return "bad_id", state
        if fact.unit != unit:
            return "unit", state
        if name.casefold() != holder:
            return "discontinuous", state
        if {fact.subject, fact.other} != {holder, previous.casefold()}:
            return "wrong_link", state
        if i in ids or previous.casefold() in visited:
            return "cycle", state
        ids.append(i)
        visited.add(previous.casefold())
        holder = previous.casefold()
    kind, value = terminal
    if kind == "anchor":
        fact = parse_fact(lines[value - 1]) if value <= len(lines) else None
        if fact is None or fact.other is not None or fact.subject != holder or fact.unit != unit:
            return "bad_anchor", state
        ids.append(value)
    elif value.casefold() != holder:
        return "continue_mismatch", state
    elif not hops:
        return "no_progress", state
    return None, {"holder": display(case, holder), "ids": ids, "visited": visited,
                  "done": kind == "anchor"}


def unchecked_step(case, state, parsed):
    """Follow the router's claims without validation (ladder condition L2-)."""
    if parsed is None:
        return "format", state
    hops, (kind, value) = parsed
    ids = list(state["ids"]) + [i for i, _, _ in hops]
    names = [state["holder"]] + [previous for _, _, previous in hops]
    if kind == "anchor":
        ids.append(value)
    holder = names[-1] if kind == "anchor" or not hops else value
    return None, {"holder": holder, "ids": ids, "visited": state["visited"] | set(names),
                  "done": kind == "anchor", "names": state.get("names", [state["holder"]]) + names[1:]}


def start_route(owner):
    return {"holder": owner, "ids": [], "visited": {owner.casefold()}, "done": False}


def finish_route(case, state, owner):
    """Forward route from a completed backward walk; holders are read from the source."""
    if not state.get("done"):
        return None
    path = list(reversed(state["ids"]))
    lines = case["document"].splitlines()
    if any(not 1 <= i <= len(lines) or parse_fact(lines[i - 1]) is None for i in path):
        return None
    if "names" in state:  # unchecked route: trust the claimed holders
        holders = list(reversed(state["names"]))
        if len(holders) != len(path):
            return None
        return {"path": path, "holders": holders}
    holders = [parse_fact(lines[path[0] - 1]).subject]
    for i in path[1:]:
        fact = parse_fact(lines[i - 1])
        holders.append(fact.other if fact.subject == holders[-1] else fact.subject)
    if holders[-1] != owner.casefold():
        return None
    return {"path": path, "holders": [display(case, h) for h in holders]}


def route_matches(route, reference_child):
    return route is not None and route["path"] == reference_child["path"]


# ---------------------------------------------------------------- chunks

def chunk_spans(depth, size):
    """Relation ranges per chunk: chunk m covers relations (m*size, min((m+1)*size, depth)]."""
    if depth == 0:
        return [(0, 0)]
    return [(m * size, min((m + 1) * size, depth)) for m in range(math.ceil(depth / size))]


def local_ids(route, size, m):
    """Original IDs for a chunk's local S1, S2, ...; None marks the generated carry in S1."""
    path = route["path"]
    start, end = chunk_spans(len(path) - 1, size)[m]
    if m == 0:
        return path[:end + 1]
    return [None] + path[start + 1:end + 1]


def local_comments(program, route, size, m):
    """Rewrite '# R<n>' citations in a chunk program to the chunk's local '# S<j>'.

    Chunk models sometimes cite the original IDs listed in the prompt's note instead of the local
    ones. An original ID outside this chunk is left as it is, so the renderer still marks it invalid.
    """
    local = {i: j for j, i in enumerate(local_ids(route, size, m), 1) if i is not None}
    return re.sub(r"#\s*\[?R([1-9]\d*)\]?\b",
                  lambda g: f"# S{local[int(g[1])]}" if int(g[1]) in local else g[0], program)


def chunk_owner(route, size, m):
    return route["holders"][chunk_spans(len(route["path"]) - 1, size)[m][1]]


def chunk_case(case, route, size, m, carry=None, unit=None):
    """The public sub-document of chunk m; later chunks start with the carried amount."""
    lines = case["document"].splitlines()
    ids = local_ids(route, size, m)
    if m == 0:
        subset = [lines[i - 1] for i in ids]
    else:
        holder = chunk_owner(route, size, m - 1)
        subset = [f"{holder} has {carry} {unit}."] + [lines[i - 1] for i in ids[1:]]
    return {**case, "document": "\n".join(subset)}


def chunk_prompt(case, route, size, m, unit, carry=None, previous_text=None, retry_note=None,
                 style="text"):
    """Reproduce the study's chunk prompt, including its original-ID notes.

    style="program" keeps the same sub-document and notes but asks for a chunk program.
    """
    owner = chunk_owner(route, size, m)
    ids = local_ids(route, size, m)
    child = chunk_case(case, route, size, m, carry, unit)
    if m == 0:
        mapping = "Original source IDs: " + " ".join(f"S{j}=R{i}" for j, i in enumerate(ids, 1)) + "."
    else:
        holder = chunk_owner(route, size, m - 1)
        before = local_ids(route, size, m - 1)
        cited = sorted({int(k) for k in prompts_cited(previous_text or "") if int(k) <= len(before)})
        provenance = ", ".join(f"R{before[k - 1]}" for k in cited if before[k - 1] is not None)
        mapping = (
            f"S1 carries the previous subproblem's generated amount for {holder}. "
            f"It cited {provenance or 'no recognized source ID'}. Original IDs: "
            + " ".join(f"S{j}=R{i}" for j, i in enumerate(ids[1:], 2)) + "."
        )
    if style == "program":
        text = head(child) + programs.chunk_instruction(owner, unit)
    else:
        plan = f"Q1: {owner} | {unit}\nQ2: {owner} | {unit}"
        text = prompts.make_prompt("child1", child, {"plan": {"text": plan}})
    text = text.replace("Question: ", mapping + "\nQuestion: ", 1)
    if retry_note:
        text += "\n" + retry_note
    return text


def prompts_cited(text):
    return re.findall(r"(?im)^\s*\[?S([1-9]\d*)(?:\s*=\s*R\d+)?\]?\s*:", text)


def carry_from(text, route, size, m, unit):
    """The typed carry a chunk passes on, or None if holder or unit do not match."""
    parsed = prompts.child_value(text)
    owner = chunk_owner(route, size, m)
    if not parsed or parsed[0].casefold() != owner.casefold() or parsed[2].casefold() != unit.casefold():
        return None
    return parsed[1]


def assemble_trace(texts, route, size):
    """Join chunk workings in original document IDs. Carry lines are dropped; bad IDs become S999."""
    out = []
    for m, text in enumerate(texts):
        ids = local_ids(route, size, m)
        for line in text.splitlines():
            match = CITED.match(line)
            if not match:
                continue
            j = int(match[2])
            if 1 <= j <= len(ids) and ids[j - 1] is None:
                continue
            target = ids[j - 1] if 1 <= j <= len(ids) else INVALID_CITATION
            out.append(f"{match[1]}S{target}{match[3]}" + line[match.end():])
    final = prompts.last_line(texts[-1]) if texts else ""
    if final.lower().startswith("value"):
        out.append(final)
    return "\n".join(out)


# ---------------------------------------------------------------- learned verification

def verifier_prompt(chunk_doc, working):
    return head(chunk_doc) + (
        f"Subproblem working to check:\n{working}\n"
        "Check each cited line against its statement and its arithmetic. Write 'Check: valid' if "
        "every line and the final value are correct. Otherwise write 'Check: S<n> invalid "
        "(<reason>)' for the first incorrect line, or 'Check: Value invalid (value)' if only the "
        "final value is wrong. Reasons: sign, arithmetic, amount, citation, missing."
    )


def parse_check(text):
    """('valid', None, None), ('line', n, reason), ('value', None, reason), or None."""
    m = CHECK.fullmatch(prompts.last_line(text))
    if not m:
        return None
    if m[1]:
        return ("valid", None, None)
    if m[2]:
        return ("line", int(m[2]), (m[3] or "").lower() or None)
    return ("value", None, (m[5] or "value").lower())


def retry_note(check):
    kind, line, reason = check
    where = f"S{line}" if kind == "line" else "the final value"
    return (f"A check flagged {where}" + (f" ({reason})" if reason else "") +
            " in an earlier attempt. Recompute this subproblem from the statements.")


# ---------------------------------------------------------------- learned evaluation

def evaluator_prompt(case, traces, merge_text):
    work = "\n".join(t for t in traces if t) + ("\n" + merge_text if merge_text else "")
    return head(case) + (
        f"Complete solution to evaluate:\n{work}\n"
        "Decide whether every cited step, both amounts and the final comparison are correct. Write "
        "'Verdict: accept', or 'Verdict: reject S<n>' for the first incorrect cited line, "
        "'Verdict: reject Value' if a final amount is wrong, or 'Verdict: reject Compare' if only "
        "the comparison or answer is wrong."
    )


def parse_verdict(text):
    m = VERDICT.fullmatch(prompts.last_line(text))
    if not m:
        return None
    if m[1]:
        return ("accept", None)
    if m[2]:
        return ("reject", int(m[2]))
    return ("reject", "value" if m[3] else "compare")
