"""E7 (2WikiMultiHopQA): comparison hops run in code. With gold decompositions and gold hop answers supplied, the
executor must reproduce the gold answer, as the data-preparation oracle did."""
import gzip
import json
from pathlib import Path

import pytest

from slm_decomposition import unified as u
from slm_decomposition.musique import normalize_answer as normalize

DEV = Path(__file__).resolve().parents[1] / "runs" / "local" / "future-e7" / "prepared" / "dev" / "references.json.gz"


@pytest.mark.skipif(not DEV.exists(), reason="E7 prepared data not present")
def test_gold_hops_reproduce_answers():
    refs = json.load(gzip.open(DEV))
    checked, kinds = 0, set()
    for ref in refs.values():
        if not ref.get("hop_questions"):
            continue  # the data-preparation oracle rejected this question's gold decomposition
        graph = u.build("hops", u.parse(["\n".join(ref["hop_questions"])]), f"Answer: #{len(ref['hop_questions'])}")
        assert not graph.error
        answers = [h["answer"] for h in ref["gold_hops"]]
        got, values = u.execute(graph, lambda step, _: answers[int(step["id"][1:]) - 1])
        assert normalize(str(got)) == normalize(ref["answer"]["answer"]), ref["group"]
        if any(s["op"] == "compare_values" for s in graph.steps):
            kinds.add(ref["kind"])
        checked += 1
    assert checked >= 460
    assert kinds == {"comparison", "bridge_comparison"}


def test_compare_values():
    assert u.compare_values("Are A and B both located in the same country?", ["A", "B"], ["France", "france"]) == "yes"
    assert u.compare_values("Which film came out first, X or Y?", ["X", "Y"], ["1999", "2004"]) == "X"
    assert u.compare_values("Who was born later, X or Y?", ["X", "Y"], ["4 May 1950", "1 June 1949"]) == "X"
    assert u.compare_values("Which film came out first?", ["X", "Y"], ["1999", "1999"]) is None
    assert u.compare_values("Which one?", ["X", "Y"], ["1999", "2000"]) is None
    # An operator word inside a subject's name is not the operator (E7 A6000 run, December 5).
    assert u.compare_values("Who died earlier, Daniel Maynadier Henry or Richard Westmacott (The Younger)?",
                            ["Daniel Maynadier Henry", "Richard Westmacott (the younger)"],
                            ["August 31, 1899", "19 April 1872"]) == "Richard Westmacott (the younger)"


def test_musique_hops_unchanged():
    graph = u.build("hops", u.parse(["#1: Who founded X?\n#2: Where was #1 born?"]), "Answer: #2")
    assert [s["op"] for s in graph.steps] == ["read", "read"]
