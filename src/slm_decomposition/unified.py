"""Plan Section 46 (U): one intermediate representation (IR) for every task, one graph builder, one executor.

A problem is a list of IR lines, each tied to its source sentence, and one question line. The graph builder
turns them into steps (child problems) with their inputs and the lines they rest on. The executor runs the
formal steps with code (the general formal-logic verifier) and takes reading hops from an oracle or a solver.
The same graph is the visualisation of what happened at each step.

Line kinds (one grammar for all tasks; the first three reuse the existing task grammars):
    quantity   'Ava has 12 apples.' / 'Mia has 3 apples more than Ava.'        (MathGAP; source_check.parse_fact)
    kinship    'Leona is Leola's daughter.'                                     (CLUTRR; xtasks.STATEMENT)
    property   'Bob is blue.'  rule  'If someone is red and young then they are cold.'   (ProofWriter)
    hop        '#2: Who is the spouse of #1?'                                   (MuSiQue)
    parameter  'Parameter: creatinine = [1.05, "mg/dL"]'                        (MedCalc; JSON value)
    none       'None'
Question lines:
    'How many apples does Ava have more than Mia?'  'How is Leona related to Lester?'  'Is Bob blue?' /
    'Is Eric not round?'  'Answer: #3'  'Compute: 2' (MedCalc calculator id)
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
import json
import re
import unicodedata

from . import action_fields
from . import proofwriter as pw
from . import xtasks
from .source_check import parse_fact, query

HOP = re.compile(r"^#(\d+)\s*:\s*(.+)$")
ASK_PROPERTY = re.compile(r"^Is ([A-Z][a-z]+) (not )?([a-z]+)\?$")
ASK_HOP = re.compile(r"^Answer:\s*#(\d+)$")
ASK_CALC = re.compile(r"^Compute:\s*(\d+)$")
REF = re.compile(r"#(\d+)")
# 2WikiMultiHopQA comparisons (E7): the last hop restates the question and names the two values it compares.
COMPARE = re.compile(r"^(.*\S)\s+The two relevant values in order are #(\d+) and #(\d+)\.$")
HOP_SUBJECT = re.compile(r"^What is the (.+)\?$")


@dataclass
class Line:
    kind: str
    text: str
    source: int | None
    data: object = None


@dataclass
class Graph:
    task: str
    lines: list
    question: str
    steps: list = field(default_factory=list)   # {"id", "op", "inputs": [step ids], "lines": [line idx], "formal", ...}
    answer_step: str | None = None
    error: str | None = None


def parse_line(text, source=None):
    text = text.strip()
    if not text or text.rstrip(".").casefold() == "none":
        return Line("none", text, source)
    fact = parse_fact(text)
    if fact is not None:
        return Line("quantity", text, source, fact)
    if (action := action_fields.parse(text)) is not None:
        return Line("action", text, source, action)
    kin = xtasks.STATEMENT.match(text)
    if kin and xtasks.unspell(kin.group(3)) in xtasks.WORD:
        return Line("kinship", text, source, (kin.group(2), xtasks.unspell(kin.group(3)), kin.group(1)))
    m = pw.FACT.match(text)
    if m:
        return Line("property", text, source, (m.group(1), m.group(2)))
    m = pw.RULE.match(text)
    if m:
        return Line("rule", text, source, (tuple(m.group(1).split(" and ")), m.group(2)))
    m = HOP.match(text)
    if m:
        return Line("hop", text, source, (int(m.group(1)), m.group(2)))
    if text.startswith("Parameter:") and " = " in text:  # names may hold any character, '=' included
        name, value = text[len("Parameter:"):].rsplit(" = ", 1)
        try:
            return Line("parameter", text, source, (name.strip(), json.loads(value)))
        except json.JSONDecodeError:
            pass
    return Line("unparsed", text, source)


def parse(sentence_texts):
    """IR lines from per-sentence translations (one string per sentence, lines separated by newlines)."""
    return [parse_line(line, i) for i, text in enumerate(sentence_texts) for line in text.strip().splitlines()
            if line.strip()]


# ---------------------------------------------------------------- graph builders, one per line family

def _quantity(g):
    asked = query({"question": g.question})
    if not asked:
        g.error = "bad_question"
        return
    unit, left, right, sign = asked
    adj, anchors = defaultdict(list), {}
    for i, line in enumerate(g.lines):
        if line.kind == "action":
            g.lines[i] = parse_line(line.data.canonical(), line.source)
    for i, line in enumerate(g.lines):
        f = line.data if line.kind == "quantity" else None
        if f is None or f.unit != unit:
            continue
        if f.other is None:
            anchors.setdefault(f.subject, (i, f.amount))
        else:  # value(subject) = value(other) + amount
            adj[f.other].append((f.subject, f.amount, i))
            adj[f.subject].append((f.other, -f.amount, i))
    ends = []
    for person in (left, right):
        previous, todo = {person: None}, deque([person])
        found = None
        while todo:
            node = todo.popleft()
            if node in anchors:
                found = node
                break
            for other, _, i in adj[node]:
                if other not in previous:
                    previous[other] = (node, i)
                    todo.append(other)
        if found is None:
            g.error = "no_chain"
            return
        path, node = [found], found
        while previous[node] is not None:
            node = previous[node][0]
            path.append(node)
        sid = f"{person}:0"
        g.steps.append({"id": sid, "op": "anchor", "inputs": [], "lines": [anchors[found][0]], "formal": True,
                        "holder": found, "value": anchors[found][1]})
        for k, (a, b) in enumerate(zip(path, path[1:]), 1):
            delta, i = next((d, i) for o, d, i in adj[a] if o == b)
            g.steps.append({"id": f"{person}:{k}", "op": "update", "inputs": [sid], "lines": [i], "formal": True,
                            "holder": b, "delta": delta})
            sid = f"{person}:{k}"
        ends.append(sid)
    g.steps.append({"id": "merge", "op": "compare", "inputs": ends, "lines": [], "formal": True, "sign": sign})
    g.answer_step = "merge"


def _kinship(g):
    m = xtasks.QUERY.match(g.question)
    if not m:
        g.error = "bad_question"
        return
    target, source = m.group(1), m.group(2)
    edges, genders = defaultdict(list), {}
    for i, line in enumerate(g.lines):
        if line.kind != "kinship":
            continue
        a, w, b = line.data
        rel, gender = xtasks.WORD[w]
        genders[b] = gender
        if rel == "SO":
            genders.setdefault(a, "male" if gender == "female" else "female")
        edges[a].append((rel, b, i))
        edges[b].append((xtasks.INVERSE[rel], a, i))
    start = (source, None)
    back, frontier = {start: None}, [start]
    while frontier:
        nxt = []
        for person, rel in frontier:
            for r, other, i in edges.get(person, []):
                composed = r if rel is None else xtasks.RULES.get(rel, {}).get(r)
                state = (other, composed)
                if composed is None or state in back or other == source:
                    continue
                back[state] = ((person, rel), i, r)
                if other == target:
                    if target not in genders:
                        g.error = "unknown_gender"
                        return
                    chain, s = [], state
                    while back[s] is not None:
                        chain.append((s, back[s]))
                        s = back[s][0]
                    sid = None
                    for k, ((who, comp), (_, i2, r2)) in enumerate(reversed(chain), 1):
                        g.steps.append({"id": f"c{k}", "op": "compose", "inputs": [sid] if sid else [], "lines": [i2],
                                        "formal": True, "relation": r2, "person": who, "result": comp})
                        sid = f"c{k}"
                    g.steps.append({"id": "merge", "op": "name", "inputs": [sid], "lines": [], "formal": True,
                                    "gender": genders[target]})
                    g.answer_step = "merge"
                    return
                nxt.append(state)
        frontier = nxt
    g.error = "no_chain"


def _rules(g):
    m = ASK_PROPERTY.match(g.question)
    if not m:
        g.error = "bad_question"
        return
    name, negated, attr = m.groups()
    known, proof = {}, {}
    for i, line in enumerate(g.lines):
        if line.kind == "property":
            known.setdefault(line.data, i)
    rules = [(i, line.data) for i, line in enumerate(g.lines) if line.kind == "rule"]
    names = {n for n, _ in known}
    changed = True
    while changed:
        changed = False
        for i, (conds, head) in rules:
            for n in sorted(names):
                if (n, head) not in known and all((n, c) in known for c in conds):
                    known[(n, head)] = None
                    proof[(n, head)] = (i, [(n, c) for c in conds])
                    changed = True
    def add(fact):
        sid = f"{fact[0]} {fact[1]}"
        if any(s["id"] == sid for s in g.steps):
            return sid
        if fact in proof:
            i, premises = proof[fact]
            inputs = [add(p) for p in premises]
            g.steps.append({"id": sid, "op": "apply_rule", "inputs": inputs, "lines": [i], "formal": True, "fact": fact})
        else:
            g.steps.append({"id": sid, "op": "given", "inputs": [], "lines": [known[fact]], "formal": True, "fact": fact})
        return sid
    inputs = [add((name, attr))] if (name, attr) in known else []
    g.steps.append({"id": "merge", "op": "lookup", "inputs": inputs, "lines": [], "formal": True,
                    "negated": bool(negated), "found": bool(inputs)})
    g.answer_step = "merge"


def _hops(g):
    m = ASK_HOP.match(g.question)
    if not m:
        g.error = "bad_question"
        return
    entries = [(line.data[0], (i, line.data[1])) for i, line in enumerate(g.lines) if line.kind == "hop"]
    hops = dict(entries)
    if set(hops) != set(range(1, len(entries) + 1)):
        g.error = "bad_reference"
        return
    for k in sorted(hops):
        i, text = hops[k]
        refs = sorted({int(r) for r in REF.findall(text)})
        if any(r >= k or r not in hops for r in refs):
            g.error = "bad_reference"
            return
        compare = COMPARE.match(text)
        if compare:
            # Executed in code: same value, or the earlier/later of two dates (E7, 2WikiMultiHopQA).
            pair = [int(compare.group(2)), int(compare.group(3))]
            g.steps.append({"id": f"#{k}", "op": "compare_values", "inputs": [f"#{r}" for r in pair], "lines": [i],
                            "formal": True, "question": compare.group(1),
                            "subjects": [_hop_subject(hops, r, compare.group(1)) for r in pair]})
            continue
        g.steps.append({"id": f"#{k}", "op": "read", "inputs": [f"#{r}" for r in refs], "lines": [i], "formal": False,
                        "question": text})
    if int(m.group(1)) not in hops:
        g.error = "bad_reference"
        return
    g.answer_step = f"#{int(m.group(1))}"


def _hop_subject(hops, k, question, depth=0):
    """The entity a 'What is the <relation> of <X>?' hop asks about, following #j references back to their subject.
    Relations and entities can both contain 'of', so the subject is the longest text after an ' of ' that the
    comparison question names; failing that, the text after the last ' of '."""
    if k not in hops or depth > len(hops):
        return None
    m = HOP_SUBJECT.match(hops[k][1].strip())
    if not m:
        return None
    parts = m.group(1).split(" of ")
    candidates = [" of ".join(parts[i:]).strip() for i in range(1, len(parts))]
    if not candidates:
        return None
    ref = next((re.fullmatch(r"#(\d+)", c) for c in reversed(candidates) if re.fullmatch(r"#(\d+)", c)), None)
    if ref:
        return _hop_subject(hops, int(ref.group(1)), question, depth + 1)
    named = [c for c in candidates if f" {_norm(c)} " in f" {_norm(question)} "]
    return max(named, key=len) if named else candidates[-1]


def _norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).casefold()))


def _date(text):
    text = str(text).strip()
    if re.fullmatch(r"\d{3,4}", text):
        return int(text), 0, 0
    for fmt in ("%d %B %Y", "%B %d, %Y", "%B %d %Y", "%Y-%m-%d", "%B %Y", "%b %d, %Y", "%d %b %Y"):
        try:
            d = datetime.strptime(text, fmt)
            return d.year, d.month, d.day if "%d" in fmt else 0
        except ValueError:
            continue
    return None


def compare_values(question, subjects, values):
    """A 2WikiMultiHopQA comparison in code: 'same ...?' gives yes/no; 'earlier/later/older/younger/first/last'
    compares two dates and names the subject. None when the operator or a date cannot be read, or they tie."""
    q = _norm(question)
    if re.search(r"\bsame\b", q) and re.match(r"^(are|were|is|was|do|did|does|have)\b", q):
        return "yes" if _norm(values[0]) == _norm(values[1]) else "no"
    # Read the operator with the subjects' names removed: "Richard Westmacott (The Younger)" is not "younger".
    for subject in subjects or ():
        if subject:
            q = q.replace(_norm(subject), " ")
    latest = bool(re.search(r"\b(later|younger|recent|recently|last)\b", q))
    earliest = bool(re.search(r"\b(earlier|older|first)\b", q))
    if latest == earliest or not subjects or None in subjects:
        return None
    left, right = _date(values[0]), _date(values[1])
    if left is None or right is None or left == right:
        return None
    if left[:2] == right[:2] and (left[2] == 0 or right[2] == 0) or left[0] == right[0] and (left[1] == 0 or right[1] == 0):
        return None
    return subjects[int((left < right) == latest)]


def _calculator(g):
    m = ASK_CALC.match(g.question)
    if not m:
        g.error = "bad_question"
        return
    params = [i for i, line in enumerate(g.lines) if line.kind == "parameter"]
    g.steps.append({"id": "merge", "op": "calculate", "inputs": [], "lines": params, "formal": True,
                    "calculator": int(m.group(1))})
    g.answer_step = "merge"


BUILDERS = {"quantity": _quantity, "kinship": _kinship, "rules": _rules, "hops": _hops, "calculator": _calculator}


def build(task, lines, question):
    g = Graph(task, lines, question.strip())
    BUILDERS[task](g)
    return g


# ---------------------------------------------------------------- executor

def execute_step(g, step, values):
    """Recompute one formal operation against the values actually supplied by its parents."""
    args = [values[i] for i in step["inputs"]]
    op = step["op"]
    if op == "anchor":
        return step["value"]
    if op == "update":
        return args[0] + step["delta"]
    if op == "compare":
        return (args[0] - args[1]) * step["sign"]
    if op == "compose":
        return step["relation"] if not args else xtasks.RULES.get(args[0], {}).get(step["relation"])
    if op == "name":
        return xtasks.word(args[0], step["gender"])
    if op == "given":
        return True
    if op == "apply_rule":
        return True if all(v is True for v in args) else None
    if op == "lookup":
        return ("False" if step["negated"] else "True") if args and args[0] is True else "Unknown"
    if op == "compare_values":
        return compare_values(step["question"], step["subjects"], args)
    if op == "calculate":
        entities = {g.lines[i].data[0]: g.lines[i].data[1] for i in step["lines"] if g.lines[i].data[1] is not None}
        try:
            return xtasks.run_calculator(step["calculator"], entities)
        except Exception:  # A missing or incompatible parameter can make a calculator undefined.
            return None
    raise ValueError(op)


def execute(g, read=None):
    """Values of every step; `read(step, values)` answers reading hops."""
    if g.error:
        return None, {}
    values = {}
    for step in g.steps:
        if step["op"] == "read":
            values[step["id"]] = read(step, values) if read else None
        else:
            values[step["id"]] = execute_step(g, step, values)
    return values.get(g.answer_step), values


def to_json(g, values=None):
    """The graph for the visualiser: lines with their sources, steps with inputs, lines and values."""
    return {"task": g.task, "question": g.question, "error": g.error, "answer_step": g.answer_step,
            "lines": [{"kind": l.kind, "text": l.text, "source": l.source} for l in g.lines],
            "steps": [dict({k: v for k, v in s.items() if k not in ("fact",)},
                           value=(values or {}).get(s["id"])) for s in g.steps]}


# ---------------------------------------------------------------- U1: one translator prompt, one child-problem format

TASKS = {"quantity": "quantities", "kinship": "kinship", "rules": "rules", "hops": "hops", "calculator": "calculator"}
HOPS = ("Rewrite the question as a chain of single-hop questions, one per line, '#1: <question>', '#2: <question>', "
        "...; a later question may refer to an earlier answer as #1, #2, .... The last line answers the question.")
PARAMETER_TARGET = "Write one line, 'Parameter: <name> = <JSON value>', with the value in the format shown, or null."


def translation_prompt(task, body):
    """The unified translator's prompt: a task tag, then the task's own body (its sentence block and instruction,
    unchanged from the task-specific translators), so one model writes every task's IR lines."""
    return f"Task: {TASKS[task]}\n{body}"


def hop_line(k, text):
    if ">>" in text:
        subject, relation = (s.strip() for s in text.split(">>", 1))
        text = f"What is the {relation} of {subject}?"
    return f"#{k}: {text}"


def hops_body(question):
    return f"Question: {question}\n\n{HOPS}"


def parameter_body(medcalc_prompt_text):
    return f"{medcalc_prompt_text}\n{PARAMETER_TARGET}"


def parameter_target(name, value):
    return f"Parameter: {name} = {json.dumps(value, ensure_ascii=False)}"


VALUE = re.compile(r"Value\s*:\s*(.+)$", re.MULTILINE)
INSUFFICIENT = "INSUFFICIENT"


def child_prompt(given, statements, question, instruction):
    """One child-problem format for every task: given values, the statements (or paragraphs) the step rests on,
    the question, and the instruction; the answer ends with 'Value: ...'."""
    given_text = f"Given: {given}\n" if given else ""
    body = "\n".join(f"S{j}: {s}" for j, s in enumerate(statements, 1))
    return f"{given_text}Statements:\n{body}\nQuestion: {question}\n\n{instruction}"


COMPOSE = ("Combine the given relation with the statement to find how the person in the question is related. "
           "End with 'Value: <name> is <name>'s <relation>.'")
APPLY = ("Apply the rule to the given facts. End with 'Value: <name> is <attribute>.', or write only "
         f"'{INSUFFICIENT}' if the given facts do not satisfy the rule.")
READ = "Answer with a short phrase taken from the statements. End with 'Value: <answer>'."


def read_value(text):
    m = VALUE.search(text or "")
    return m.group(1).strip().rstrip(".").strip() if m else None


def filter_paragraphs(paragraphs, question, keep=5):
    """Code-side paragraph filter for reading hops: the `keep` paragraphs with the most word overlap with the hop's
    question (title words count twice), in their original order."""
    words = lambda s: {w for w in re.findall(r"[a-z0-9]+", s.casefold()) if len(w) > 2}  # noqa: E731
    q = words(question)
    scored = sorted(range(len(paragraphs)), key=lambda i: (-(2 * len(q & words(paragraphs[i]["title"]))
                                                             + len(q & words(paragraphs[i]["paragraph_text"]))), i))
    return sorted(scored[:keep])


def paragraph_text(p):
    return f"{p['title']}: {p['paragraph_text']}"


def substitute(question, answers):
    """'#k' replaced by earlier answers (a dict 'k' -> answer)."""
    return REF.sub(lambda m: answers.get(int(m.group(1)), m.group(0)), question)
