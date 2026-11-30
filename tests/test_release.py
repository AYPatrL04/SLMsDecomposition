"""Plan Section 17: conversion of CLUTRR's released test sets."""
from pathlib import Path

import pytest

from slm_decomposition import clutrr, clutrr_release as cr, xtasks
from slm_decomposition.common import read_json

ROOT = Path(__file__).resolve().parents[1]

GEN = {"id": "a44d", "story": "[Scott] and [Lewis] are brothers. [Jason] is father of their father",
       "query": "('Jason', 'Lewis')", "target_text": "grandson", "story_edges": "[(0, 1), (1, 2)]",
       "edge_types": "['grandson', 'brother']", "genders": "Jason:male,Scott:male,Lewis:male",
       "task_name": "task_1.2", "f_comb": "grandson-brother",
       "proof_state": "[{('Jason', 'grandson', 'Lewis'): [('Jason', 'grandson', 'Scott'), ('Scott', 'brother', 'Lewis')]}]"}
ROB = {"id": "7dfa", "story": "[Kyle]'s wife, [Karen], was thrilled. His name is [Henry] [Karen] loves her niece [Amy]",
       "query": "('Kyle', 'Amy')", "target_text": "niece", "story_edges": "[(0, 1), (1, 3), (1, 2)]",
       "edge_types": "['wife', 'niece']", "genders": "Kyle:male,Karen:female,Henry:male,Amy:female",
       "task_name": "task_3.2", "f_comb": "wife-niece",
       "proof_state": "[{('Kyle', 'niece', 'Amy'): [('Kyle', 'wife', 'Karen'), ('Karen', 'niece', 'Amy')]}]"}


def test_repair():
    text, counts = cr.repair("His name is [Melvin] [Mark] played golf")
    assert text == "His name is Melvin. Mark played golf."
    assert counts == {"full stop inserted between chunks": 1, "final full stop added": 1}
    assert cr.repair("[Ann] met [Bob].")[0] == "Ann met Bob."


def test_convert_generalisation_row():
    inp, ref, _ = cr.convert(GEN, "gen23")
    assert inp == {"id": "gen23-a44d", "k": 2, "document": "Scott and Lewis are brothers. Jason is father of their father.",
                   "question": "How is Lewis related to Jason? (Lewis is Jason's what?)"}
    assert ref["chunks"] == [{"text": inp["document"], "edges": [["Jason", "grandson", "Scott"], ["Scott", "brother", "Lewis"]]}]
    assert ref["answer"] == "grandson" and ref["noise"] == "none" and ref["proof_sound"]
    assert ref["gold_solves"] == {"sound": True, "release": True}
    _, gold = xtasks.clutrr_gold(inp["document"], ref)
    assert sum(map(len, gold)) == 4


def test_convert_robustness_row():
    inp, ref, counts = cr.convert(ROB, "rob-irr")
    assert ref["answer"] == "neice" and ref["chunks"][0]["edges"][1][1] == "neice"
    assert ref["untyped_edges"] == 1 and ref["noise"] == "irrelevant" and ref["k"] == 2
    assert "Henry. Karen" in inp["document"] and counts["full stop inserted between chunks"] == 1
    assert ref["gold_solves"] == {"sound": False, "release": False}  # no rule for wife's niece in either table


def test_template_check():
    if not (clutrr.SOURCE / "templates" / "amt" / "test.json").exists():
        pytest.skip("CLUTRR checkout not present")
    templates = cr.Templates()
    verdicts = {v for items in templates.patterns.values() for _, v in items}
    assert verdicts == {"kept", "llm_rejected", "contradiction"}
    assert templates.check("[Ann] [Bob] zzz") == "unsegmented"


def test_converted_release():
    path = ROOT / "data/clutrr/release.references.json.gz"
    if not path.exists():
        pytest.skip("release not converted")
    refs = read_json(path)
    rows = read_json(ROOT / "data/clutrr/release.inputs.json.gz")
    assert len(rows) == len(refs) == 3977
    assert sum(r["set"] in ("gen23", "gen234") for r in refs.values()) == 2194
    sound = [r for r in refs.values() if r["proof_sound"]]
    assert all(r["gold_solves"]["sound"] for r in sound)  # every sound-proof label follows from the edges
    gen = [r for r in refs.values() if r["set"] in ("gen23", "gen234")]
    assert sum(r["gold_solves"]["release"] for r in gen) == 2161  # 98.5% with CLUTRR's full rules
    for row in rows[::50]:
        _, gold = xtasks.clutrr_gold(row["document"], refs[row["id"]])
        assert sum(map(len, gold)) == 2 * len(refs[row["id"]]["chunks"][0]["edges"])
