"""Plan Section 46, U0: the unified IR, graph builder and executor on small hand-made problems of every task kind."""
from slm_decomposition import unified as U


def run(task, texts, question, read=None):
    g = U.build(task, U.parse(texts), question)
    return g, U.execute(g, read)[0]


def test_quantity_chain_and_merge():
    g, answer = run("quantity", ["Ava has 12 apples.", "Mia has 3 apples more than Ava.", "Bo has 5 apples.",
                                 "Cy has 2 apples fewer than Bo."], "How many apples does Mia have more than Cy?")
    assert answer == 15 - 3 and [s["op"] for s in g.steps].count("update") == 2


def test_quantity_no_chain_is_an_error():
    g, answer = run("quantity", ["Ava has 12 apples.", "Mia has 3 apples more than Ava."],
                    "How many apples does Mia have more than Cy?")
    assert g.error == "no_chain" and answer is None


def test_kinship_composition_is_recomputed():
    g, answer = run("kinship", ["Leona is Leola's daughter.\nLeola is Leona's mother.",
                                "Leola is Lester's sister.\nLester is Leola's brother."], "How is Leona related to Lester?")
    assert answer == "neice" and all(s["formal"] for s in g.steps)


def test_rules_proof_and_unknown():
    texts = ["Gary is nice.", "Gary is blue.", "If someone is nice and blue then they are round."]
    g, answer = run("rules", texts, "Is Gary round?")
    assert answer == "True" and any(s["op"] == "apply_rule" for s in g.steps)
    assert run("rules", texts, "Is Gary not round?")[1] == "False"
    assert run("rules", texts, "Is Gary red?")[1] == "Unknown"


def test_hops_take_answers_from_the_reader():
    texts = ["#1: Who performed Green?\n#2: Who is the spouse of #1?"]
    g, answer = run("hops", texts, "Answer: #2", read=lambda s, v: {"#1": "Steve Hillage", "#2": "Miquette Giraudy"}[s["id"]])
    assert answer == "Miquette Giraudy" and g.steps[1]["inputs"] == ["#1"] and not g.steps[0]["formal"]


def test_hops_reject_forward_references():
    g, _ = run("hops", ["#1: Who is the spouse of #2?\n#2: Who performed Green?"], "Answer: #1")
    assert g.error == "bad_reference"


def test_parameter_names_may_hold_equals_signs():
    line = U.parse_line('Parameter: Symptom onset <=3 days = true')
    assert line.kind == "parameter" and line.data == ("Symptom onset <=3 days", True)


def test_unparsed_lines_are_kept_and_labelled():
    assert U.parse_line("Gary seems nice.").kind == "unparsed" and U.parse_line("None").kind == "none"
