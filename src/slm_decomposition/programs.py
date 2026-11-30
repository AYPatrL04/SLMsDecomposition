"""PAL-style programs: formats, a whitelisted evaluator, and rendering to study text traces.

Generated programs are never executed as Python. Each line is parsed with `ast` and evaluated by a
small interpreter that accepts only `name = expression`, where an expression uses integer
literals, previously assigned names, `+`, `-` and unary minus. Comments carry source citations
(`# S5`). Anything else makes the whole program invalid.
"""

import ast
import re

from . import prompts

MAX_LINES = 200
MAX_ABS = 10 ** 9
COMMENT = re.compile(r"#\s*\[?S([1-9]\d*)\]?\b", re.IGNORECASE)
FENCE = re.compile(r"^\s*```[a-z]*\s*$", re.IGNORECASE)


class ProgramError(ValueError):
    pass


def variable(name):
    return name.casefold()


def _value(node, env):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ProgramError(f"undefined name {node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _value(node.operand, env)
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = _value(node.left, env), _value(node.right, env)
        return left + right if isinstance(node.op, ast.Add) else left - right
    raise ProgramError(f"disallowed expression {type(node).__name__}")


def run(text, bindings=None):
    """Execute a program. Returns (env, lines); each line is (target, expression node, citation)."""
    env = dict(bindings or {})
    lines = []
    body = [line for line in text.splitlines() if line.strip() and not FENCE.match(line)]
    if not body or len(body) > MAX_LINES:
        raise ProgramError("empty or oversized program")
    for raw in body:
        code, _, comment = raw.partition("#")
        if not code.strip():
            continue
        try:
            tree = ast.parse(code.strip(), mode="exec")
        except SyntaxError as error:
            raise ProgramError(f"syntax: {error.msg}") from None
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
            raise ProgramError("each line must be one assignment")
        node = tree.body[0]
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise ProgramError("assign to a single name")
        value = _value(node.value, env)
        if abs(value) > MAX_ABS:
            raise ProgramError("value out of range")
        target = node.targets[0].id
        env[target] = value
        cited = COMMENT.search("#" + comment) if comment else None
        lines.append((target, node.value, int(cited[1]) if cited else None))
    return env, lines


def safe_run(text, bindings=None):
    try:
        return run(text, bindings)
    except ProgramError:
        return None


# ---------------------------------------------------------------- prompts

PROGRAM_TRACE = (
    "Write a program with one line per fact, citing its numbered source in a comment. For a stated "
    "amount use 'ava = 12  # S1'. For a comparison use 'mia = ava - 3  # S2'. Use + or - in the "
    "direction from the known person to the person being derived. Use lowercase names and no other "
    "text. These examples illustrate format only."
)
PROGRAM_FINISH = (
    "End with 'answer = <expression>' over the two people's names, choosing the order requested by "
    "the question. When the question asks how many fewer A has than B, compute b - a."
)


def chunk_instruction(owner, unit):
    return (f"Subproblem: How many {unit} does {owner} have? Work only on this person's amount. "
            f"{PROGRAM_TRACE} End with the line for {variable(owner)}.")


def whole_prompt(case):
    return (prompts.make_prompt("direct", case).split("Solve from the original statements.")[0]
            + f"Solve with a program. {PROGRAM_TRACE} {PROGRAM_FINISH}")


def merge_prompt(case, history, feedback=True):
    """The Compact merger's evidence, with an executed expression in place of a free-text answer."""
    text = prompts.make_prompt("compact", case, history, feedback=feedback)
    evidence = text.split("\nCompose a final solution.")[0]
    return evidence + (
        "\nWrite one line 'answer = <expression>' using the two people's lowercase names, which hold "
        "their reported amounts, or integers where a check supports a different amount. Choose the "
        "order requested by the question. When the question asks how many fewer A has than B, "
        "compute b - a."
    )


# ---------------------------------------------------------------- rendering and gold programs

def render(text, owner, unit, bindings=None):
    """Execute a chunk program and render it as a study trace, or None if it is invalid.

    `new = old ± k  # S<n>` becomes 'S<n>: new = old <v> ± k = <v2> unit'; `new = c  # S<n>` becomes
    'S<n>: new = c unit'. Other well-formed lines render with an unparseable body, so the checker
    marks them invalid. The final line reports the owner's executed value.
    """
    executed = safe_run(text, bindings)
    if executed is None:
        return None
    env, lines = executed
    out, known = [], dict(bindings or {})
    for target, node, cited in lines:
        tag = f"S{cited}" if cited else "S999"
        if isinstance(node, ast.Constant):
            out.append(f"{tag}: {target} = {node.value} {unit}")
        elif (isinstance(node, ast.BinOp) and isinstance(node.left, ast.Name) and isinstance(node.right, ast.Constant)
              and type(node.right.value) is int and node.left.id in known):
            op = "+" if isinstance(node.op, ast.Add) else "-"
            out.append(f"{tag}: {target} = {node.left.id} {known[node.left.id]} {op} {node.right.value} "
                       f"= {_value(node, known)} {unit}")
        else:
            out.append(f"{tag}: {target} = [expression {ast.unparse(node)}] {unit}")
        known[target] = _value(node, known)
    key = variable(owner)
    if key not in env:
        return None
    return "\n".join(out + [f"Value: {owner} = {env[key]} {unit}"])


def gold_lines(steps, ids=None):
    """Program lines for an annotated training chain, optionally relabelled with local IDs."""
    ids = ids or [s["sid"] for s in steps]
    lines = []
    for step, sid in zip(steps, ids):
        if step["from"] is None:
            lines.append(f"{variable(step['owner'])} = {step['value']}  # S{sid}")
        else:
            op = "+" if step["delta"] >= 0 else "-"
            lines.append(f"{variable(step['owner'])} = {variable(step['from'])} {op} {abs(step['delta'])}  # S{sid}")
    return lines
