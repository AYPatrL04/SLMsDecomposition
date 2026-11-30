"""Exercise the component ladder end to end with a symbolic stand-in for the model."""

from collections import defaultdict, deque
from pathlib import Path
import re

import pytest

from slm_decomposition import ladder, ladder_data, ladder_roles as roles, ladder_score, panels, programs
from slm_decomposition.common import load_config, read_json, write_json
from slm_decomposition.source_check import FACT, compose_values, inspect_work, parse_fact, solve_source

CONFIG = Path(__file__).resolve().parents[1] / "configs/ladder.yaml"
SOURCE = re.compile(r"^S(\d+): (.+)$")


def sources(prompt):
    block = prompt.split("Source statements:\n", 1)[1].split("\nQuestion: ", 1)[0]
    return [m[2] for line in block.splitlines() if (m := SOURCE.fullmatch(line))]


def question(prompt):
    return prompt.split("\nQuestion: ", 1)[1].split("\n", 1)[0]


def names(lines):
    shown = {}
    for line in lines:
        subject, _, _, _, other = FACT.fullmatch(line.strip()).groups()
        for name in (subject, other):
            if name:
                shown[name.casefold()] = name
    return shown


def solve_chunk(lines, owner, unit):
    known, out = {}, []
    for j, line in enumerate(lines, 1):
        subject, amount, _, relation, other = FACT.fullmatch(line.strip()).groups()
        amount = int(amount) * (-1 if relation and relation.lower() in ("less", "fewer") else 1)
        if relation is None:
            known[subject.casefold()] = amount
            out.append(f"S{j}: {subject} = {amount} {unit}")
            continue
        if other.casefold() in known:
            new, base, delta = subject, known[other.casefold()], amount
            source = other
        else:
            new, base, delta = other, known[subject.casefold()], -amount
            source = subject
        known[new.casefold()] = base + delta
        out.append(f"S{j}: {new} = {source} {base} {'+' if delta >= 0 else '-'} {abs(delta)} = {base + delta} {unit}")
    return "\n".join(out + [f"Value: {owner} = {known[owner.casefold()]} {unit}"])


def program_lines(lines):
    """Gold program lines in dependency order, citing each statement's ID in `lines`."""
    facts = [parse_fact(line) for line in lines]
    known = {f.subject for f in facts if f.other is None}
    out = [f"{f.subject} = {f.amount}  # S{i}" for i, f in enumerate(facts, 1) if f.other is None]
    pending = {i: f for i, f in enumerate(facts, 1) if f.other is not None}
    while pending:
        for i, f in list(pending.items()):
            if f.other in known:      # subject = other + amount
                new, old, delta = f.subject, f.other, f.amount
            elif f.subject in known:  # other = subject - amount
                new, old, delta = f.other, f.subject, -f.amount
            else:
                continue
            out.append(f"{new} = {old} {'+' if delta >= 0 else '-'} {abs(delta)}  # S{i}")
            known.add(new)
            del pending[i]
    return out


def route_step(lines, holder, budget):
    facts = [parse_fact(line) for line in lines]
    shown = names(lines)
    anchors = {f.subject: i for i, f in enumerate(facts, 1) if f.other is None}
    edges = defaultdict(list)
    for i, f in enumerate(facts, 1):
        if f.other:
            edges[f.subject].append((i, f.other))
            edges[f.other].append((i, f.subject))
    distance, queue = dict.fromkeys(anchors, 0), deque(anchors)
    while queue:
        here = queue.popleft()
        for _, there in edges[here]:
            if there not in distance:
                distance[there] = distance[here] + 1
                queue.append(there)
    out, current = [], holder.casefold()
    while current not in anchors and len(out) < budget:
        i, following = min(edges[current], key=lambda e: distance[e[1]])
        out.append(f"S{i}: {shown[current]} from {shown[following]}")
        current = following
    out.append(f"Anchor: S{anchors[current]}" if current in anchors else f"Continue: {shown[current]}")
    return "\n".join(out)


class SymbolicRunner:
    """Answer each role correctly from the prompt text. `fault` may rewrite any output."""

    def __init__(self, fault=None):
        self.fault, self.generated = fault, []

    def adapter_id(self, role):
        return "symbolic"

    def answer(self, req):
        prompt, role = req["prompt"], req["role"]
        lines, asked = sources(prompt), question(prompt)
        case = {"document": "\n".join(lines), "question": asked}
        if role == "plan":
            m = re.fullmatch(r"How many (.+) does (\w+) have \w+ than (\w+)\?", asked)
            return f"Q1: {m[2]} | {m[1]}\nQ2: {m[3]} | {m[1]}"
        if role == "route":
            m = re.search(r"starting from (\w+),.*at most (\d+) statements", prompt)
            return route_step(lines, m[1], int(m[2]))
        if role in ("chunk", "chunk_retry") and "Write a program" in prompt:
            return "\n".join(program_lines(lines))
        if role == "program":
            m = re.fullmatch(r"How many .+ does (\w+) have (\w+) than (\w+)\?", asked)
            a, b = m[1].casefold(), m[3].casefold()
            return "\n".join(program_lines(lines) + [f"answer = {a} - {b}" if m[2] == "more" else f"answer = {b} - {a}"])
        if role == "merge_program":
            m = re.fullmatch(r"How many .+ does (\w+) have (\w+) than (\w+)\?", asked)
            a, b = m[1].casefold(), m[3].casefold()
            return f"answer = {a} - {b}" if m[2] == "more" else f"answer = {b} - {a}"
        if role in ("chunk", "chunk_retry"):
            m = re.search(r"Subproblem: How many (.+?) does (\w+) have\?", prompt)
            try:
                return solve_chunk(lines, m[2], m[1])
            except KeyError:  # statements given by a wrong route need not connect
                return "The statements do not determine this amount."
        if role == "verify":
            work = prompt.split("Subproblem working to check:\n", 1)[1].split("\nCheck each", 1)[0]
            owner, _, unit = re.search(r"Value: (\w+) = (-?\d+) (.+)$", work).groups()
            check = inspect_work(case, work, owner, unit)
            bad = re.findall(r"S(\d+)", check["feedback"].split("Cited evidence")[0].split("do not establish")[0])
            if bad:
                return f"Check: S{bad[0]} invalid (arithmetic)"
            return "Check: valid" if check["supported_value"] == check["reported_value"] else "Check: Value invalid (value)"
        if role == "merge":
            values = {m[1]: int(m[2]) for m in re.finditer(r"Value: (\w+) = (-?\d+)", prompt)}
            return f"Compare: done\nAnswer: {compose_values(case, values)}"
        if role == "evaluate":
            return "Verdict: accept"
        if role in ("direct", "review"):
            return f"Answer: {solve_source(case)}"
        raise ValueError(role)

    def generate(self, requests):
        rows = []
        for req in requests:
            text = self.answer(req)
            if self.fault:
                text = self.fault(req, text)
            self.generated.append(req)
            rows.append({"key": req["key"], "role": req["role"], "text": text, "stop": "eos",
                         "input_tokens": len(req["prompt"]) // 4, "output_tokens": len(text) // 4,
                         "amortized_seconds": 0.0, "batch_id": "symbolic"})
        return rows


def mini_panel(tmp_path, specs):
    cases, refs = [], {}
    for i, (depths, sign) in enumerate(specs):
        case, ref = panels.make_case(f"test|{i}", depths, sign)
        cases.append(case)
        refs[case["id"]] = ref
    write_json(tmp_path / "inputs.json", cases)
    write_json(tmp_path / "references.json", refs)
    return cases, refs


SPECS = [((8, 8), "positive"), ((16, 16), "negative"), ((4, 12), "zero"), ((2, 14), "positive"),
         ((32, 32), "negative")]


def test_panels_are_valid_balanced_and_disjoint():
    taken = panels.existing_signatures([CONFIG.parent / "../data/train.json.gz",
                                        CONFIG.parent / "../data/inputs.json.gz"])
    size = len(taken)
    for name, (depths, _, _) in panels.PANELS.items():
        cases, refs = panels.generate(name, "test", 6, depths, taken)
        assert [r["sign"] for r in refs.values()] == list(panels.SIGNS) * 2
        assert all(r["depths"] == sorted(depths, key=lambda d: d) or sorted(r["depths"]) == sorted(depths)
                   for r in refs.values())
        assert all(solve_source(c) == refs[c["id"]]["answer"] for c in cases)
    assert len(taken) > size
    again, _ = panels.generate("D8", "test", 6, (8, 8), set())
    first, _ = panels.generate("D8", "test", 6, (8, 8), set())
    assert again == first


def test_committed_panels_match_manifest_and_are_disjoint():
    import gzip
    import hashlib
    import json
    root = CONFIG.parent / "../data/ladder"
    manifest = json.loads((root / "manifest.json").read_text())
    taken = panels.existing_signatures([CONFIG.parent / "../data/train.json.gz",
                                        CONFIG.parent / "../data/inputs.json.gz"])
    seen_ids = set()
    for name, info in manifest["panels"].items():
        raw = {kind: gzip.open(root / f"{name}.{kind}.json.gz").read() for kind in ("inputs", "references")}
        assert hashlib.sha256(raw["inputs"]).hexdigest() == info["inputs_sha256"]
        assert hashlib.sha256(raw["references"]).hexdigest() == info["references_sha256"]
        cases, refs = json.loads(raw["inputs"]), json.loads(raw["references"])
        assert len(cases) == info["n"] and [c["id"] for c in cases] == list(refs)
        for case in cases:
            assert set(case) == {"id", "document", "question"}
            panels.validate(case, refs[case["id"]])
            keys = [k for k in panels.signatures(case) if k is not None]
            assert not any(k in taken for k in keys) and case["id"] not in seen_ids
            taken.update(keys)
            seen_ids.add(case["id"])


def test_route_checker_accepts_gold_and_names_errors():
    case, ref = panels.make_case("route-test", (8, 8), "positive")
    lines = case["document"].splitlines()
    child = ref["children"][0]
    state = roles.start_route(child["name"])
    for _ in range(4):
        step = route_step(lines, state["holder"], 3)
        error, state = roles.check_route_step(case, state, roles.parse_route_step(step), 3)
        assert error is None
        if state["done"]:
            break
    route = roles.finish_route(case, state, child["name"])
    assert route["path"] == child["path"] and route == roles.oracle_route(case, child["name"])

    # Continuation prompts name the arrival statement, the one a forgetful router turned back through.
    middle = roles.check_route_step(case, roles.start_route(child["name"]),
                                    roles.parse_route_step(route_step(lines, child["name"], 3)), 3)[1]
    assert f"through S{child['path'][-3]}, so do not use" in roles.router_prompt(
        case, middle["holder"], 3, arrived=middle["ids"][-1])
    assert "through S" not in roles.router_prompt(case, child["name"], 3)

    start = roles.start_route(child["name"])
    good = route_step(lines, child["name"], 3).splitlines()
    wrong_id = ref["children"][1]["path"][3]
    cases = {
        "over_budget": route_step(lines, child["name"], 4),
        "wrong_link": "\n".join([re.sub(r"^S\d+", f"S{wrong_id}", good[0])] + good[1:]),
        "discontinuous": "\n".join([good[0], good[2], good[1], good[3]]),
        "continue_mismatch": "\n".join(good[:3] + ["Continue: " + child["holders"][0]]),
        "format": "I think S3",
    }
    for expected, text in cases.items():
        error, unchanged = roles.check_route_step(case, start, roles.parse_route_step(text), 3)
        assert error == expected and unchanged is start


def test_chunked_trace_certifies_in_original_ids():
    case, ref = panels.make_case("trace-test", (16, 16), "positive")
    child = ref["children"][0]
    route = roles.oracle_route(case, child["name"])
    texts, carry, previous = [], None, None
    for m in range(len(roles.chunk_spans(16, 4))):
        prompt = roles.chunk_prompt(case, route, 4, m, child["unit"], carry, previous)
        assert "Original" in prompt and "Subproblem: How many" in prompt
        text = solve_chunk(sources(prompt), roles.chunk_owner(route, 4, m), child["unit"])
        carry = roles.carry_from(text, route, 4, m, child["unit"])
        assert carry == child["values"][4 * (m + 1)]
        texts.append(text)
        previous = text
    check = inspect_work(case, roles.assemble_trace(texts, route, 4), child["name"], child["unit"])
    assert (check["status"], check["invalid_steps"], check["supported_value"]) == ("verified", 0, child["value"])


def test_lines_labelled_with_the_original_id_note_still_count():
    """P5 seed 3 wrote 'S1=R6: ...' (copied from the ID note); such lines must not be dropped."""
    case, ref = panels.make_case("trace-test", (8, 8), "positive")
    child = ref["children"][0]
    route = roles.oracle_route(case, child["name"])
    texts, carry, previous = [], None, None
    for m in range(len(roles.chunk_spans(8, 4))):
        prompt = roles.chunk_prompt(case, route, 4, m, child["unit"], carry, previous)
        text = solve_chunk(sources(prompt), roles.chunk_owner(route, 4, m), child["unit"])
        ids = roles.local_ids(route, 4, m)
        text = re.sub(r"(?m)^S(\d+):", lambda g: f"S{g[1]}=R{ids[int(g[1]) - 1] or 0}:", text)
        local = roles.chunk_case(case, route, 4, m, carry, child["unit"])
        local_check = inspect_work(local, text, roles.chunk_owner(route, 4, m), child["unit"])
        assert local_check["supported_value"] == child["values"][4 * (m + 1)]
        assert len(roles.prompts_cited(text)) == text.count("=R")
        carry = roles.carry_from(text, route, 4, m, child["unit"])
        texts.append(text)
        previous = text
    trace = roles.assemble_trace(texts, route, 4)
    assert f"S{route['path'][0]}:" in trace and "=R" not in trace
    check = inspect_work(case, trace, child["name"], child["unit"])
    assert (check["status"], check["invalid_steps"], check["supported_value"]) == ("verified", 0, child["value"])


def test_new_training_labels_agree_with_the_checkers():
    rows = read_json(CONFIG.parent / "../data/train.json.gz")[:64]
    for i, row in enumerate(rows):
        case = ladder_data.case_of(row)
        for example in ladder_data.route_examples(row, i):
            m = re.search(r"starting from (\w+), .*at most (\d+)", example["prompt"])
            parsed = roles.parse_route_step(example["target"])
            error, _ = roles.check_route_step(case, roles.start_route(m[1]), parsed, int(m[2]))
            assert error is None
            arrival = re.search(r"through S(\d+), so do not use", example["prompt"])
            if arrival:  # mid-chain start: the arrival statement names the holder and is not reused
                fact = parse_fact(case["document"].splitlines()[int(arrival[1]) - 1])
                assert m[1].casefold() in (fact.subject, fact.other)
                assert int(arrival[1]) not in [i for i, _, _ in parsed[0]]
        for child in ladder_data.ordered_children(row):
            if len(child["steps"]) < 2:
                continue
            local, ids = ladder_data.local_child(row, child)
            for k, kind in enumerate(ladder_data.OPERAND_ERRORS):
                made = ladder_data.corrupt(child, kind, i + k, ids)
                if made is None:
                    continue
                text, label, _, reported = made
                check = inspect_work(local, text, child["name"], child["unit"])
                if label == "value":
                    assert check["invalid_steps"] == 0 and check["supported_value"] != reported
                else:
                    flagged = [int(x) for x in re.findall(r"S(\d+)", check["feedback"].split(".")[0])]
                    assert label in flagged
        for example in ladder_data.evaluate_examples(row, i):
            assert roles.parse_verdict(example["target"]) is not None
        for example in ladder_data.verify_examples(row, i):
            if "/verify" in example["id"]:
                assert roles.parse_check(example["target"]) is not None


def run_ladder(tmp_path, runner, conditions=None, specs=SPECS):
    cases, refs = mini_panel(tmp_path, specs)
    adapter = tmp_path / "adapter.pt"
    adapter.write_bytes(b"symbolic")
    out = tmp_path / "run"
    ladder.run(CONFIG, {"default": adapter}, tmp_path / "inputs.json", out, conditions, runner=runner,
               log=lambda *_: None)
    return cases, refs, read_json(out / "outputs.json"), out


def test_perfect_roles_solve_every_condition_and_share_generations(tmp_path):
    runner = SymbolicRunner()
    cases, refs, rows, out = run_ladder(tmp_path, runner)
    for row in rows:
        for name, result in row.items():
            if name == "id":
                continue
            assert result["answer"] == refs[row["id"]]["answer"], (name, row["id"])
            if "routes" in result:
                assert [r["path"] for r in result["routes"]] == [c["path"] for c in refs[row["id"]]["children"]]
        assert row["L4"]["accepted"] and row["L4d"]["accepted"]
    keys = [r["key"] for r in runner.generated]
    assert len(keys) == len(set(keys))
    used = sum(len(row[name]["calls"]) for row in rows for name in row if name != "id")
    assert used > len(keys)  # identical prompts are generated once and reused across conditions
    scores = ladder_score.score(out, tmp_path / "references.json", CONFIG, "D8")
    assert all(c["accuracy"] == 1.0 for c in scores["conditions"].values())
    assert scores["conditions"]["L2"]["route_exact"] == 2 * len(SPECS)


def test_carry_checks_repair_a_wrong_first_chunk(tmp_path):
    first_owner = {}

    def fault(req, text):
        # Corrupt the first chunk of one operand per question (equal shifts on both would cancel),
        # but never a retried attempt.
        prompt = req["prompt"]
        if req["role"] == "chunk" and "Original source IDs" in prompt and "A check flagged" not in prompt:
            owner = re.search(r"Subproblem: How many .+? does (\w+) have\?", prompt)[1]
            if first_owner.setdefault(question(prompt), owner) == owner:
                return re.sub(r"(Value: \w+ = )(-?\d+)", lambda m: m[1] + str(int(m[2]) + 5), text)
        return text

    specs = [((8, 8), "positive"), ((16, 16), "negative")]
    _, refs, rows, out = run_ladder(tmp_path, SymbolicRunner(fault), ["L0", "L1", "L2n", "L3"], specs)
    for row in rows:
        answer = refs[row["id"]]["answer"]
        assert row["L1"]["answer"] == answer      # deterministic replacement
        assert row["L3"]["answer"] == answer      # learned flag and one retry
        assert row["L0"]["answer"] != answer      # no checking
        assert any("replaced" in e for o in row["L1"]["operands"] for e in o["events"])
    scores = ladder_score.score(out, tmp_path / "references.json", CONFIG, "D8")
    l3 = scores["conditions"]["L3"]
    assert l3["verify_flag_wrong"] == 2 and l3["retry_repairs"] == 2 and l3.get("verify_pass_wrong", 0) == 0
    assert scores["conditions"]["L1"]["carry_replacements_correct"] == 2


def test_unchecked_routes_follow_wrong_claims(tmp_path):
    def fault(req, text):
        if req["role"] == "route":
            lines = text.splitlines()
            return "\n".join(lines[:-1] + ["Anchor: S1"]) if lines[-1].startswith("Continue") else text
        return text

    _, refs, rows, _ = run_ladder(tmp_path, SymbolicRunner(fault), ["L2m", "L2"], [((8, 8), "positive")])
    row = rows[0]
    assert row["L2"]["answer"] is None or all(r["path"] is None for r in row["L2"]["routes"])
    assert any(r["path"] != c["path"] for r, c in zip(row["L2m"]["routes"], refs[row["id"]]["children"]))


def test_config_conditions_are_well_formed():
    settings = load_config(CONFIG)["ladder"]
    for name, condition in settings["conditions"].items():
        if "kind" in condition:
            assert condition["kind"] in ("direct", "review", "vote", "symbolic", "program")
        else:
            assert condition["route"] in ("oracle", "learned", "learned_unchecked")
            assert condition["carry"] in ("none", "deterministic", "learned")
            assert condition["merge"] in ("executed", "compact", "compact_feedback", "program_feedback")
            assert condition.get("format", "text") in ("text", "program")
    for h in settings["analysis"]["hypotheses"].values():
        assert h["family"] in ("ladder", "execution")
        for key in ("first", "second", "gated", "reference"):
            assert key not in h or h[key] in settings["conditions"]


# ---------------------------------------------------------------- P0b: executable variants

def test_program_evaluator_accepts_only_whitelisted_arithmetic():
    env, lines = programs.run("```python\nava = 12  # S1\nmia = ava - 3  # [S2]\nanswer = mia - -2\n```")
    assert env == {"ava": 12, "mia": 9, "answer": 11} and [c for _, _, c in lines] == [1, 2, None]
    rejected = [
        "x = __import__('os').system('true')", "x = open('f')", "x = (1).real", "x = 2 * 3",
        "for i in range(3): x = i", "x = 1; y = 2", "x = y + 1", "import os", "x, y = 1, 2",
        "x = 'text'", "x = 1.5", "x = True", "x = [1]", "x = lambda: 1", "x = 10 ** 12 + 1 - 1",
        "x = 1000000000 + 1",
    ]
    for text in rejected:
        assert programs.safe_run(text) is None, text


def test_gold_programs_execute_render_and_certify():
    rows = read_json(CONFIG.parent / "../data/train.json.gz")[:96]
    for i, row in enumerate(rows):
        case = ladder_data.case_of(row)
        examples = {e["id"].rsplit("/", 1)[1]: e for e in ladder_data.program_examples(row, i)}
        children = ladder_data.ordered_children(row)
        for c, child in enumerate(children):
            local, ids = ladder_data.local_child(row, child)
            target = examples[f"chunk_program{c}"]["target"]
            rendered = programs.render(target, child["name"], child["unit"])
            check = inspect_work(local, rendered, child["name"], child["unit"])
            assert (check["status"], check["supported_value"]) == ("verified", child["value"])
        whole = programs.run(examples["whole_program"]["target"])[0]
        assert whole["answer"] == row["answer"]
        reported = {}
        prompt = examples["merge_program"]["prompt"]
        for child in children:
            m = re.search(rf"Value: {child['name']} = (-?\d+)", prompt)
            reported[programs.variable(child["name"])] = int(m[1])
        merged = programs.run(examples["merge_program"]["target"], reported)[0]
        assert merged["answer"] == row["answer"]
        if i % 3 == 1:  # a corrupted operand must be replaced by its checked value
            assert re.search(r"answer = .*\d", examples["merge_program"]["target"])


def test_chunk_programs_citing_original_ids_render_with_local_ids():
    """P5 seeds 2 and 3 wrote '# R14' (copied from the ID note); it must not render as S999."""
    case, ref = panels.make_case("program-ids", (8, 8), "positive")
    child = ref["children"][0]
    route = roles.oracle_route(case, child["name"])
    holders, values, path = child["holders"], child["values"], child["path"]
    lines = [f"{programs.variable(holders[0])} = {values[0]}  # R{path[0]}"]
    for i in range(1, 5):
        delta = values[i] - values[i - 1]
        lines.append(f"{programs.variable(holders[i])} = {programs.variable(holders[i - 1])} "
                     f"{'+' if delta >= 0 else '-'} {abs(delta)}  # R{path[i]}")
    program, owner = "\n".join(lines), roles.chunk_owner(route, 4, 0)
    local = roles.chunk_case(case, route, 4, 0, None, child["unit"])
    before = programs.render(program, owner, child["unit"])
    assert "S999" in before
    after = programs.render(roles.local_comments(program, route, 4, 0), owner, child["unit"])
    check = inspect_work(local, after, owner, child["unit"])
    assert (check["status"], check["supported_value"]) == ("verified", values[4])
    outside = next(i for i in range(1, 99) if i not in path)
    assert roles.local_comments(f"x = 1  # R{outside}", route, 4, 0) == f"x = 1  # R{outside}"


def test_error_types_are_classified_against_the_gold_chain():
    case, ref = panels.make_case("classify", (8, 8), "positive")
    child = ref["children"][0]
    route = roles.oracle_route(case, child["name"])
    texts, carry, previous = [], None, None
    for m in range(2):
        prompt = roles.chunk_prompt(case, route, 4, m, child["unit"], carry, previous)
        texts.append(solve_chunk(sources(prompt), roles.chunk_owner(route, 4, m), child["unit"]))
        carry, previous = roles.carry_from(texts[-1], route, 4, m, child["unit"]), texts[-1]
    trace = roles.assemble_trace(texts, route, 4)
    assert ladder_score.classify_trace(case, trace, child) is None
    lines = trace.splitlines()
    step = re.compile(r"^(S\d+: \S+ = \S+ )(-?\d+) ([+-]) (\d+) = (-?\d+)(.*)$")
    m = step.match(lines[2])
    flip = "-" if m[3] == "+" else "+"
    variants = {
        "direction": f"{m[1]}{m[2]} {flip} {m[4]} = {m[5]}{m[6]}",
        "increment": f"{m[1]}{m[2]} {m[3]} {int(m[4]) + 1} = {m[5]}{m[6]}",
        "arithmetic": f"{m[1]}{m[2]} {m[3]} {m[4]} = {int(m[5]) + 1}{m[6]}",
        "carry": f"{m[1]}{int(m[2]) + 1} {m[3]} {m[4]} = {int(m[5]) + 1}{m[6]}",
    }
    for expected, replacement in variants.items():
        broken = "\n".join(lines[:2] + [replacement] + lines[3:])
        assert ladder_score.classify_trace(case, broken, child) == expected
    assert ladder_score.classify_trace(case, "\n".join(lines[:2] + lines[3:]), child) == "missing"


def test_program_conditions_agree_with_text_and_holm_is_per_family(tmp_path):
    runner = SymbolicRunner()
    _, refs, rows, out = run_ladder(tmp_path, runner, ["L1", "L1p", "L0p", "L1m", "B6"],
                                    [((8, 8), "negative"), ((16, 16), "zero")])
    for row in rows:
        for name in ("L1", "L1p", "L0p", "L1m", "B6"):
            assert row[name]["answer"] == refs[row["id"]]["answer"], name
        assert all(o["programs"] for o in row["L1p"]["operands"])
    assert any(r["role"] == "merge_program" for r in runner.generated)
    scores = ladder_score.score(out, tmp_path / "references.json", CONFIG, "D16", tmp_path / "inputs.json")
    agree = scores["agreement"]["L1_vs_L1p"]
    assert agree["agree"] > 0 and agree.get("disagree", 0) == 0 and agree["agree_L1p_correct"] == agree["agree"]
    assert scores["conditions"]["L1p"]["trace_error:none"] == 4
    tests = {"a": {"family": "ladder", "p": 0.02}, "b": {"family": "ladder", "p": 0.03},
             "c": {"family": "execution", "p": 0.04}}
    held = ladder_score.holm(tests, 0.05)
    assert held["a"]["holm_p"] == 0.04 and held["b"]["holm_p"] == 0.04 and held["c"]["holm_p"] == 0.04
    assert all(h["supported"] for h in held.values())
