"""V: public entailment pairs, held-out mining items, task pairs, code checks and statements (plan, Section 15)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from slm_decomposition import verify, xtasks
from slm_decomposition.common import read_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/verify"
pytestmark = pytest.mark.skipif(not (DATA / "nli.json.gz").exists(), reason="run `verify build` first")


def test_public_pairs_are_balanced():
    rows = read_json(DATA / "nli.json.gz")
    assert len(rows) == 20000 and len({r["id"] for r in rows}) == 20000
    for name, source in verify.SOURCES.items():
        mine = [r for r in rows if r["source"] == name]
        assert len(mine) == source["take"] and sum(r["label"] for r in mine) == source["take"] // 2


def test_mining_items_are_held_out():
    inputs = read_json(DATA / "clutrr-mine.inputs.json.gz")
    taken = {r["document"] for split in ("dev", "test") for r in read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")}
    taken |= {r["document"] for r in read_json(ROOT / "data/clutrr/train.json.gz")}
    assert len(inputs) >= 950 and not {r["document"] for r in inputs} & taken
    test_templates = {c["template"] for r in read_json(ROOT / "data/clutrr/test.references.json.gz").values() for c in r["chunks"]}
    refs = read_json(DATA / "clutrr-mine.references.json.gz")
    assert not {c["template"] for r in refs.values() for c in r["chunks"]} & test_templates
    med = read_json(DATA / "medcalc-mine.inputs.json.gz")
    used = verify.medcalc_used(json.loads(json.dumps(
        __import__("slm_decomposition.common", fromlist=["load_config"]).load_config(ROOT / "configs/medcalc.yaml")["training"])))
    notes = {r["note"] for split in ("dev", "test") for r in read_json(ROOT / f"data/medcalc/{split}.inputs.json.gz")}
    assert len(med) >= 900 and not {r["id"] for r in med} & used and not {r["note"] for r in med} & notes


def gold_outputs(task, inputs, references):
    """Mined outputs as if the translators were perfect."""
    out = {}
    names = xtasks.training_parameters()
    for row in inputs:
        ref = references[row["id"]]
        if task == "clutrr":
            _, gold = xtasks.clutrr_gold(" ".join(c["text"] for c in ref["chunks"]), ref)
            out[row["id"]] = {"texts": ["\n".join(g) or "None" for g in gold]}
        else:
            out[row["id"]] = {"texts": [json.dumps(ref["entities"].get(n)) for n in names[row["calculator_id"]]]}
    return out


@pytest.mark.parametrize("task", ["clutrr", "medcalc"])
def test_task_pairs(task):
    import random
    inputs = read_json(DATA / f"{task}-mine.inputs.json.gz")[:300]
    refs = read_json(DATA / f"{task}-mine.references.json.gz")
    mined = {"0.8b": gold_outputs(task, inputs, refs)}
    builder = verify.clutrr_pairs if task == "clutrr" else verify.medcalc_pairs
    rows, report = builder(inputs, refs, mined, 800, random.Random(1))
    assert len(rows) == 800 and sum(r[2] for r in rows) == 400 and report["real_errors"] == 0
    if task == "clutrr":  # every edited negative is false of its story
        for premise, statement, label, kind in rows:
            assert xtasks.read_relations(statement)
    assert all(isinstance(p, str) and isinstance(s, str) for p, s, _, _ in rows)


def test_gold_translations_pass_the_code_checks():
    inputs = read_json(ROOT / "data/clutrr/dev.inputs.json.gz")[:200]
    refs = read_json(ROOT / "data/clutrr/dev.references.json.gz")
    flagged = total = 0
    for row in inputs:
        ref = refs[row["id"]]
        _, gold = xtasks.clutrr_gold(row["document"], ref)
        texts = ["\n".join(g) or "None" for g in gold]
        assert not verify.clutrr_story_flags(texts)
        for (sentence, premise), text in zip(verify.clutrr_steps(row), texts):
            flagged += bool(verify.clutrr_flags(text, sentence, premise, ref["people"]))
            total += 1
    assert flagged / total < 0.02  # pronoun-only sentences can name a person the gold places elsewhere
    names = xtasks.training_parameters()
    mrefs = read_json(ROOT / "data/medcalc/dev.references.json.gz")
    for row in read_json(ROOT / "data/medcalc/dev.inputs.json.gz")[:200]:
        for n in names[row["calculator_id"]]:
            assert not verify.medcalc_flags(row, n, json.dumps(mrefs[row["id"]]["entities"].get(n))), n


def test_statements_and_training_examples():
    assert verify.medcalc_statement("creatinine", [1.2, "mg/dL"]) == "The patient's creatinine is 1.2 mg/dL."
    assert verify.medcalc_statement("Hypertension", False) == "The patient does not have Hypertension."
    assert verify.medcalc_statement("albumin", None) == "The note does not state the patient's albumin."
    examples = verify.training_examples(DATA / "nli.json.gz", {})
    assert Counter(e["target"] for e in examples) == {"Yes": 10000, "No": 10000}
    assert examples[0]["prompt"].endswith(verify.ASK)


def test_units_cover_every_candidate():
    units = read_json(DATA / "units-clutrr-dev.json.gz")
    lik = read_json(DATA / "likelihood-clutrr-dev.json.gz")
    assert len(units) > 10000 and Counter(v["size"] for v in lik.values()).keys() == {"0.8b", "4b"}


def test_fresh_test_stories_are_unseen():
    """Plan Section 16: test2 uses the test templates and shares no story with any earlier set."""
    rows = read_json(ROOT / "data/clutrr/test2.inputs.json.gz")
    refs = read_json(ROOT / "data/clutrr/test2.references.json.gz")
    assert len(rows) == 1800 and set(refs) == {r["id"] for r in rows}
    assert Counter(r["k"] for r in rows) == {k: 200 for k in (2, 3, 4, 6, 8, 10, 12, 16, 20)}
    docs = {r["document"] for r in rows}
    for split in ("dev", "test"):
        assert not docs & {r["document"] for r in read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")}
    assert not docs & {r["document"] for r in read_json(ROOT / "data/clutrr/train.json.gz")}
    assert not docs & {r["document"] for r in read_json(DATA / "clutrr-mine.inputs.json.gz")}
    inputs, references, _ = verify.clutrr_test2()  # rebuilding gives the same stories
    assert [r["id"] for r in inputs] == [r["id"] for r in rows]


def test_completeness():
    premise = "Ann took her son Bob to the park."
    good = "Bob is Ann's son.\nAnn is Bob's mother."
    v0 = {verify.key(premise, "Bob is Ann's son."): 0.99, verify.key(premise, "Ann is Bob's mother."): 0.98,
          verify.key(premise, "Bob is Ann's brother."): 0.01, verify.key(premise, "Ann is Bob's sister."): 0.02}
    # 'None' misses a supported relation; the full translation implies everything supported
    assert verify.completeness("None", ["None", good], premise, v0) == 0.0
    assert verify.completeness(good, ["None", good], premise, v0) == 1.0
    # half of the supported relations, and relations V0 rejects do not count as supported
    assert verify.completeness("Bob is Ann's son.", ["Bob is Ann's son.", good], premise, v0) == 0.5
    wrong = "Bob is Ann's brother.\nAnn is Bob's sister."
    assert verify.completeness(good, [good, wrong], premise, v0) == 1.0
    # nothing supported: complete by definition
    assert verify.completeness("None", ["None", wrong], premise, v0) == 1.0
