"""X2 translation pipelines for CLUTRR and MedCalc: gold translations solve, training data, runner and scorer."""

import json
from pathlib import Path

import pytest

from slm_decomposition import clutrr, xtasks
from slm_decomposition.common import load_config, read_json
from slm_decomposition.train import training_examples

ROOT = Path(__file__).resolve().parents[1]


def test_rules_match_the_clutrr_source():
    if not (clutrr.SOURCE / "store" / "rules_store.yaml").exists():
        pytest.skip("CLUTRR checkout not present")
    assert clutrr.load_rules() == xtasks.RULES


def test_release_rules_are_the_full_clutrr_store():
    path = clutrr.SOURCE / "store" / "rules_store.yaml"
    if not path.exists():
        pytest.skip("CLUTRR checkout not present")
    import yaml
    full = yaml.safe_load(path.read_text())["compositional"]["family"]
    assert {a: r for a, r in full.items() if r} == xtasks.RELEASE_RULES


def test_any_order_solver():
    q = "How is Teresa related to Stanley? (Teresa is Stanley's what?)"
    story = ["Sandra is Stanley's daughter.", "Stanley is Sandra's father.", "James is Sandra's husband.",
             "Sandra is James's wife.", "Teresa is James's daughter.", "James is Teresa's father."]
    assert xtasks.clutrr_solve(story, q)[0] is None  # left to right: no rule for son-in-law's daughter
    assert xtasks.clutrr_solve_any_order(story, q) == ("granddaughter", "solved")
    # son's grandfather: unsound in real families, CLUTRR's convention says father
    q = "How is Carl related to Ann? (Carl is Ann's what?)"
    story = ["Bob is Ann's son.", "Ann is Bob's mother.", "Carl is Bob's grandfather.", "Bob is Carl's grandson."]
    assert xtasks.clutrr_solve_any_order(story, q) == (None, "unsolved")
    assert xtasks.clutrr_solve_any_order(story, q, xtasks.RELEASE_RULES) == ("father", "solved")
    assert xtasks.clutrr_solve_any_order(["None"], q) == (None, "unsolved")
    assert xtasks.clutrr_solve_any_order(["Carl is Ann"], q) == (None, "malformed_statement")


@pytest.mark.parametrize("split", ["dev", "test"])
def test_any_order_matches_left_to_right_on_our_gold(split):
    inputs = read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/clutrr/{split}.references.json.gz")
    for row in inputs[::7]:
        _, gold = xtasks.clutrr_gold(row["document"], refs[row["id"]])
        world = [line for lines in gold for line in lines]
        assert xtasks.clutrr_solve_any_order(world, row["question"]) == xtasks.clutrr_solve(world, row["question"])


@pytest.mark.parametrize("split", ["dev", "test"])
def test_gold_translations_solve(split):
    inputs = read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/clutrr/{split}.references.json.gz")
    for row in inputs:
        _, gold = xtasks.clutrr_gold(row["document"], refs[row["id"]])
        assert sum(map(len, gold)) == 2 * row["k"]  # each relation in both directions
        assert xtasks.clutrr_solve(["\n".join(g) or "None" for g in gold], row["question"])[0] == refs[row["id"]]["answer"]
    names = xtasks.training_parameters()
    inputs = read_json(ROOT / f"data/medcalc/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/medcalc/{split}.references.json.gz")
    for row in inputs:
        texts = [json.dumps(refs[row["id"]]["entities"].get(n)) for n in names[row["calculator_id"]]]
        answer, status = xtasks.medcalc_solve(row, names[row["calculator_id"]], texts)
        assert status == "solved" and xtasks.in_range(answer, refs[row["id"]])


def test_relation_scoring_against_the_story():
    world = ["Bob is Ann's son.", "Ann is Bob's mother.", "Cy is Bob's son.", "Bob is Cy's father.",
             "Dee is Bob's sister.", "Bob is Dee's brother."]
    gold = ["Cy is Bob's son.", "Bob is Cy's father."]
    assert xtasks.relations_correct("Cy is Bob's son.\nBob is Cy's father.", gold, world)
    assert not xtasks.relations_correct("Bob is Cy's father.", gold, world)  # Cy's gender is lost
    assert not xtasks.relations_correct("Cy is Bob's daughter.\nBob is Cy's father.", gold, world)
    assert xtasks.relations_correct("Cy is Bob's son.\nBob is Cy's father.\nAnn is Cy's grandmother.\n"
                                    "Cy is Ann's grandson.", gold, world)  # extra true facts are fine
    # An equivalent set of facts: Dee and Cy through Bob give 'Cy is Dee's nephew'.
    assert xtasks.relations_correct("Bob is Dee's brother.\nDee is Bob's sister.\nCy is Bob's son.\nBob is Cy's father.",
                                    ["Cy is Dee's nephew.", "Dee is Cy's aunt."], world)
    assert xtasks.relations_correct("None", [], world) and not xtasks.relations_correct("Bob is Ann", [], world)
    assert xtasks.clutrr_solve(["Bob is Ann's son.", "Cy is Bob's son."], "How is Cy related to Ann? (x)")[0] == "grandson"
    assert xtasks.clutrr_solve(["Ann is Bob's mother.", "Bob is Cy's father."], "How is Cy related to Ann? (x)") == (None, "unknown_gender")
    assert xtasks.clutrr_solve(["Ann is Bob's wife.", "Cy is Ann's mother."], "How is Bob related to Cy? (x)")[0] == "son-in-law"


def test_gold_parameters_fit_their_formats():
    formats = xtasks.parameter_formats()
    for split in ("dev", "test"):
        refs = read_json(ROOT / f"data/medcalc/{split}.references.json.gz")
        for r in refs.values():
            for name, value in r["entities"].items():
                line, k = formats[(r["calculator_id"], name)], xtasks.kind(value)
                if k is None or (r["calculator_id"], name) == (28, "Mean arterial pressure"):
                    continue  # APACHE II computes MAP from the blood pressures and ignores this one
                if line.startswith("one of"):
                    assert json.dumps(value) in line, (name, value)
                elif line.startswith("a measurement"):
                    assert k == "measurement" or name == "age", (name, value)
                elif line.startswith("a plain number"):
                    assert k == "number", (name, value)
                elif line.startswith("true or false"):
                    assert k == "bool", (name, value)
                elif line.startswith("a date"):
                    assert k == "date", (name, value)
    assert xtasks.canonical_unit("umol/L") == "µmol/L" and xtasks.canonical_unit("feet") == "ft"


@pytest.mark.parametrize("task", ["clutrr", "medcalc"])
def test_training_examples(task):
    config = load_config(ROOT / f"configs/{task}.yaml")
    examples = training_examples(Path(config["data"]["train"]), config["training"])
    assert len(examples) > 5000 and len({e["id"] for e in examples}) == len(examples)
    held = {c["template"] for r in read_json(ROOT / "data/clutrr/test.references.json.gz").values() for c in r["chunks"]}
    if task == "clutrr":
        assert not any(t in e["prompt"] for e in examples[:500] for t in held)


class Oracle:
    def __init__(self, answers):
        self.answers = answers

    def adapter_id(self, role):
        return "oracle"

    def generate(self, requests):
        return [{"key": r["key"], "role": r["role"], "text": self.answers[r["prompt"]], "input_tokens": 10,
                 "output_tokens": 5, "amortized_seconds": 0.01, "stop": "eos"} for r in requests]


def test_runner_and_scorer_with_gold(tmp_path):
    rows = read_json(ROOT / "data/clutrr/dev.inputs.json.gz")[::90]
    refs = read_json(ROOT / "data/clutrr/dev.references.json.gz")
    answers = {}
    for row in rows:
        sentences, gold = xtasks.clutrr_gold(row["document"], refs[row["id"]])
        for i, (s, g) in enumerate(zip(sentences, gold)):
            answers[xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], s)] = "\n".join(g) or "None"
    (tmp_path / "in.json").write_text(json.dumps(rows))
    xtasks.run(ROOT / "configs/clutrr.yaml", "0.8b", "clutrr", None, tmp_path / "in.json", tmp_path / "c",
               runner=Oracle(answers), log=lambda *_: None)
    result = xtasks.score(tmp_path / "c", ROOT / "data/clutrr/dev.references.json.gz")
    assert result["answers"]["all"]["accuracy"] == 1.0 and result["steps"]["all"]["accuracy"] == 1.0

    rows = read_json(ROOT / "data/medcalc/dev.inputs.json.gz")[::60]
    refs = read_json(ROOT / "data/medcalc/dev.references.json.gz")
    names = xtasks.training_parameters()
    answers = {xtasks.medcalc_prompt(r, n): json.dumps(refs[r["id"]]["entities"].get(n))
               for r in rows for n in names[r["calculator_id"]]}
    (tmp_path / "m.json").write_text(json.dumps(rows))
    xtasks.run(ROOT / "configs/medcalc.yaml", "0.8b", "medcalc", None, tmp_path / "m.json", tmp_path / "m",
               runner=Oracle(answers), log=lambda *_: None)
    result = xtasks.score(tmp_path / "m", ROOT / "data/medcalc/dev.references.json.gz")
    assert result["answers"]["all"]["accuracy"] == 1.0 and result["steps"]["all"]["accuracy"] == 1.0
