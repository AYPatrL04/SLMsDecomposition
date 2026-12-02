"""Regressions for public inference, early stopping and group-aware policy calibration."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from slm_decomposition import stepsolve, unified_eval as ue, unified_metrics as um
from slm_decomposition.common import read_json, write_json
from slm_decomposition.ladder import Ledger


def hop_case(id_):
    return {"id": id_, "task": "hops",
            "units": [{"prompt": f"Decompose {id_}", "source": f"Question {id_}", "kind": "decomposition"}],
            "paragraphs": [{"idx": 0, "title": "Team", "paragraph_text": "Lee plays for the Tigers."},
                           {"idx": 1, "title": "Sport", "paragraph_text": "The Tigers play baseball."}]}


class Reader:
    weights_id = "test-adapter"

    def __init__(self):
        self.solved = 0

    def generate(self, requests):
        results = []
        for r in requests:
            record = {"key": r["key"], "input_tokens": 10, "output_tokens": 2}
            if r["role"] == "translator":
                record.update(text="#1: Who does Lee play for?\n#2: What sport does #1 play?", mean_logprob=-0.1)
            else:
                self.solved += 1
                if "Tigers play?" in r["prompt"]:
                    record.update(text="Value: baseball", mean_logprob=-0.01)
                else:
                    record.update(text="Value: Tigers", mean_logprob=-1.0)
            results.append(record)
        return results


def test_early_stop_blocks_downstream_model_request():
    case = hop_case("dev")
    reader = Reader()
    full = stepsolve.drive({"full": ue.pipeline(case, "hybrid", set(), 10)}, reader, Ledger(), log=lambda _: None)
    assert reader.solved == 2 and full["full"]["answer"] == "baseball"
    reader = Reader()
    gated = stepsolve.drive({"online": ue.pipeline(case, "hybrid", set(), 10, ("own", 0.5))}, reader,
                            Ledger(), log=lambda _: None)["online"]
    assert reader.solved == 1
    assert gated["answer"] is None and gated["stopped"] == "execution" and gated["pointer"] == "step:#1"
    assert {s["id"]: s["value"] for s in gated["graph"]["steps"]} == {"#1": "Tigers", "#2": None}

    # This signal first becomes available when the reader produces an answer.
    reader = Reader()
    lexical = stepsolve.drive({"online": ue.pipeline(case, "hybrid", set(), 10, ("lexical", 1.0))}, reader,
                              Ledger(), log=lambda _: None)["online"]
    assert lexical["answer"] == "baseball" and reader.solved == 2


def test_structural_check_rejects_duplicate_hops_and_mismatched_parameters():
    case = hop_case("dev")
    graph, valid = ue.parse_units(case, ["#1: Who?\n#1: What?"], True)
    assert valid == [True] and not ue.structural_check(graph)
    case = {"task": "calculator", "question": "Compute: 1", "units": [{"kind": "parameter", "name": "height"}]}
    _, valid = ue.parse_units(case, ['Parameter: weight = [70, "kg"]'], True)
    assert valid == [False]


def test_grouped_threshold_keeps_ties_and_unanswered_items():
    rows = [{"id": str(i), "group": s, "answered": right is not None, "right": bool(right),
             "scores": {"own": (confidence, None)}} for i, (s, confidence, right) in enumerate(
                  [("A", 0.9, True), ("A", 0.8, False), ("B", 0.8, True), ("C", 0.95, None)])]
    assert um.threshold(rows, "own", 0.2) == 0.9
    assert not um.selected(rows[-1], "own", 0.9)
    cal, test = um.dev_split(rows)
    assert not ({r["group"] for r in cal} & {r["group"] for r in test})


def test_freeze_rejects_a_world_on_both_sides(tmp_path):
    row = hop_case("dev")
    dev, refs = tmp_path / "dev.json", tmp_path / "dev-key.json"
    test, test_refs = tmp_path / "test.json", tmp_path / "test-key.json"
    run = tmp_path / "run"
    write_json(dev, [row])
    gold = {"group": "same-world", "units": [["#1: Who does Lee play for?", "#2: What sport does #1 play?"]],
            "answer": {"answer": "baseball", "aliases": [], "hops": [{"answer": "Tigers"}, {"answer": "baseball"}]},
            "hop_questions": ["#1: Who does Lee play for?", "#2: What sport does #1 play?"]}
    write_json(refs, {"dev": gold})
    write_json(test, [hop_case("held")])
    write_json(test_refs, {"held": gold})
    cfg = Path(__file__).resolve().parents[1] / "configs/unified-translator.yaml"
    weights = tmp_path / "weights.pt"
    weights.write_text("stub")
    args = SimpleNamespace(inputs=dev, output=run, config=cfg, model="0.8b", arm="hybrid", translator=weights,
                           solver=weights, peer_translator=None, peer_solver=None, verifier=None, verifier_real=None,
                           self_review=False, policy=None, risk=None, keep=10, batch_size=2, tasks=None, limit=None)
    ue.run(args, runner=Reader())
    with pytest.raises(ValueError, match="Underlying worlds"):
        um.freeze(run, dev, refs, test, test_refs, "own", "synthetic fixture")
    gold = dict(read_json(test_refs)["held"], group="held-world")
    write_json(test_refs, {"held": gold})
    policy = um.freeze(run, dev, refs, test, test_refs, "own", "synthetic fixture")
    assert policy["thresholds"]["hops"]["0.1"] is not None
    policy_path = tmp_path / "policy.json"
    write_json(policy_path, policy)
    args.inputs, args.output, args.policy, args.risk = test, tmp_path / "held-run", policy_path, "0.1"
    ue.run(args, runner=Reader())
    _, rows = um.load_run(args.output, test, test_refs)
    assert rows[0]["right"] and rows[0]["answered"]
