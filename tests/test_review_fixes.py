"""Fixes from the teammate review of December 5 (REPORT 11.37, E10 endpoint 3):

- whole-question arms record the whole-output probability ("sequence") beside the last-line one ("own");
- the ProofWriter all-theory rule scores a code-produced "Unknown" by every translated line of its theory.
"""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "10-unified" / "analysis"))

import e4_frozen_dev as frozen  # noqa: E402
from slm_decomposition import unified_eval, unified_metrics as metrics  # noqa: E402


def drive(task):
    """Run one coroutine-style case to completion with a single canned generation."""
    requests = task.send(None)
    assert len(requests) == 1
    try:
        task.send([{"text": "Bob is big, and big things are kind.\nAnswer: True", "stop": "eos",
                    "line_logprob": math.log(0.999), "mean_logprob": math.log(0.8),
                    "input_tokens": 40, "output_tokens": 14, "seconds": 0.1}])
    except StopIteration as stop:
        return stop.value
    raise AssertionError("case did not finish")


def test_whole_question_records_last_line_and_whole_output():
    case = {"id": "rules/x/Q1", "task": "rules", "question": "Is Bob kind?",
            "units": [{"kind": "property", "source": "Bob is big."}, {"kind": "rule", "source": "Big things are kind."}]}
    result = drive(frozen.run_case(case, {}, "cot"))
    signals = result["events"][0]["signals"]
    assert result["answer"] == "True"
    assert abs(signals["own"] - 0.999) < 1e-9
    assert abs(signals["sequence"] - 0.8) < 1e-9


def test_whole_question_arms_offer_sequence_method():
    assert "sequence" in metrics.available_methods({"arm": "cot", "options": []})
    assert "sequence" in metrics.available_methods({"arm": "e4-b3-cot-sft", "options": []})
    assert "sequence" not in metrics.available_methods({"arm": "hybrid", "options": ["peer_translator"]})


def events_unknown():
    return [
        {"id": "line:0", "boundary": "translation", "code": True, "on_path": False, "signals": {"own": 0.9}},
        {"id": "line:1", "boundary": "translation", "code": True, "on_path": False, "signals": {"own": 0.4}},
        {"id": "step:lookup", "boundary": "step", "code": None, "on_path": True, "signals": {}},
    ]


def test_all_theory_rule_scores_unknown_by_every_theory_line():
    path = unified_eval.scored_path("rules", events_unknown())
    assert [e["id"] for e in path] == ["line:0", "line:1", "step:lookup"]
    assert unified_eval.ranked_score(path, "own") == (0.4, "line:1")


def test_all_theory_rule_only_for_proofwriter_and_only_when_no_line_is_on_path():
    assert [e["id"] for e in unified_eval.scored_path("kinship", events_unknown())] == ["step:lookup"]
    assert [e["id"] for e in unified_eval.scored_path("rules", events_unknown(), all_theory=False)] == ["step:lookup"]
    proved = events_unknown()
    proved[0]["on_path"] = True
    assert [e["id"] for e in unified_eval.scored_path("rules", proved)] == ["line:0", "step:lookup"]


def test_failed_code_lines_stay_on_the_path():
    events = events_unknown()
    events[1]["code"] = False
    path = unified_eval.scored_path("kinship", events)
    assert [e["id"] for e in path] == ["line:1", "step:lookup"]
