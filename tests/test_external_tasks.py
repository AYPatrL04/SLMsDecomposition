"""CLUTRR and MedCalc-Bench Verified data, and the frozen direct-answer baseline (oracle in place of the model)."""

import json
from pathlib import Path

from slm_decomposition import clutrr, direct
from slm_decomposition.common import read_json, sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/translate.yaml"


def test_files_match_manifests():
    for name in ("clutrr", "medcalc"):
        manifest = read_json(ROOT / "data" / name / "manifest.json")
        for file, digest in manifest["files"].items():
            assert sha256(ROOT / "data" / name / file) == digest, file


def test_clutrr_gold_edges_solve_and_wording_is_held_out():
    train = read_json(ROOT / "data/clutrr/train.json.gz")
    seen = {c["template"] for row in train for c in row["reference"]["chunks"]}
    rules = {"child": {"child": "grand", "SO": "in-law", "sibling": "child"},
             "inv-child": {"child": "sibling", "inv-child": "inv-grand", "sibling": "inv-un"},
             "SO": {"inv-child": "inv-in-law", "grand": "grand", "child": "child"},
             "sibling": {"sibling": "sibling", "inv-grand": "inv-grand", "child": "un", "inv-child": "inv-child"},
             "grand": {"sibling": "grand"}}
    for split in ("dev", "test"):
        inputs = read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")
        references = read_json(ROOT / f"data/clutrr/{split}.references.json.gz")
        for row in inputs:
            ref = references[row["id"]]
            edges = [e for c in ref["chunks"] for e in c["edges"]]
            assert len(edges) == row["k"] and not {c["template"] for c in ref["chunks"]} & seen
            gender = dict(zip(ref["people"], ref["genders"]))[ref["query"][1]]
            assert clutrr.word(clutrr.compose(edges, ref["query"], rules), gender) == ref["answer"]
            assert all(name in row["document"] for name in ref["people"])


def test_medcalc_splits_share_no_note():
    notes = {}
    for split in ("dev", "test"):
        notes[split] = {r["note"] for r in read_json(ROOT / f"data/medcalc/{split}.inputs.json.gz")}
    notes["train"] = {r["note"] for r in read_json(ROOT / "data/medcalc/train.json.gz")}
    assert not notes["train"] & (notes["dev"] | notes["test"]) and not notes["dev"] & notes["test"]
    assert len(read_json(ROOT / "data/medcalc/test.inputs.json.gz")) == 1100


def test_answer_parsers():
    assert direct.clutrr_answer("Step 1 ... so she is his aunt.\nAnswer: grandmother") == "grandmother"
    assert direct.clutrr_answer("Son-in-law") == "son-in-law"
    assert direct.clutrr_answer("Answer: niece") == "neice"
    ref = {"output_type": "decimal", "answer": "25.2", "lower": "24", "upper": "26.5"}
    assert direct.medcalc_correct("... 30 mL/min first, then\nAnswer: 25.9 mL/min", ref)
    assert direct.medcalc_correct("Answer: 1,250", dict(ref, lower="1200", upper="1300"))
    assert direct.medcalc_correct("Answer: none", ref) is None
    date = {"output_type": "date", "answer": "09/11/2014", "lower": "09/11/2014", "upper": "09/11/2014"}
    assert direct.medcalc_correct("Answer: 9/11/2014", date) and not direct.medcalc_correct("Answer: 09/12/2014", date)
    weeks = {"output_type": "date", "answer": "('4 weeks', '3 days')", "lower": "", "upper": ""}
    assert direct.medcalc_correct("Answer: (4, 3)", weeks) and not direct.medcalc_correct("Answer: 4 weeks", weeks)


class Oracle:
    def __init__(self, answers):
        self.answers = answers

    def adapter_id(self, role):
        return "base"

    def generate(self, requests):
        return [{"key": r["key"], "role": r["role"], "text": self.answers(r["prompt"]), "input_tokens": 10,
                 "output_tokens": 5, "amortized_seconds": 0.01, "stop": "eos"} for r in requests]


def test_direct_run_and_score(tmp_path):
    rows = read_json(ROOT / "data/clutrr/dev.inputs.json.gz")[:20]
    references = read_json(ROOT / "data/clutrr/dev.references.json.gz")
    by_question = {r["question"]: references[r["id"]]["answer"].replace("neice", "niece") for r in rows}
    answer = lambda p: "Answer: " + next(a for q, a in by_question.items() if q in p)  # noqa: E731
    inputs = tmp_path / "in.json"
    inputs.write_text(json.dumps(rows))
    direct.run(CONFIG, "0.8b", "clutrr", "cot", inputs, tmp_path / "out", runner=Oracle(answer), log=lambda *_: None)
    result = direct.score(tmp_path / "out", ROOT / "data/clutrr/dev.references.json.gz")
    assert result["accuracy"]["all"]["accuracy"] == 1.0 and result["unparsed"] == 0
