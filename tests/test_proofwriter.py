"""Plan Section 22: ProofWriter NatLang as a translation task (canonical lines, solver, training, run and score)."""
import json
from pathlib import Path

from slm_decomposition import proofwriter as pw, xtasks
from slm_decomposition.common import load_config, read_json, select_model

ROOT = Path(__file__).resolve().parents[1]


class Gold:
    def __init__(self, answers):
        self.answers = answers

    def adapter_id(self, role):
        return "fake"

    def generate(self, requests):
        return [{"key": r["key"], "role": r["role"], "text": self.answers[r["prompt"]], "input_tokens": 10,
                 "output_tokens": 5, "amortized_seconds": 0.01, "stop": "eos"} for r in requests]


def test_lines_round_trip_and_order_does_not_matter():
    refs = read_json(ROOT / "data/proofwriter/dev.references.json.gz")
    for ref in refs.values():
        for gold in ref["gold"]:
            text = "\n".join(gold) or "None"
            assert pw.read_lines(text) is not None
            assert pw.lines_correct("\n".join(reversed(gold)) or "None", gold)
            assert pw.read_lines("\n".join(pw.statements(text)) or "None") == pw.read_lines(text)
    assert pw.lines_correct("If someone is round and kind then they are red.", ["If someone is kind and round then they are red."])
    assert not pw.lines_correct("If someone is kind then they are red.", ["If someone is kind and round then they are red."])
    assert pw.read_lines("Charlie is very kind.") is None


def test_solver_is_open_world():
    texts = ["Bob is kind.\nBob is round.", "If someone is kind and round then they are red.", "None"]
    qs = [{"id": "a", "question": "Bob is red."}, {"id": "b", "question": "Bob is not red."},
          {"id": "c", "question": "Bob is blue."}, {"id": "d", "question": "Bob is not blue."}]
    assert pw.solve(texts, qs) == ({"a": "True", "b": "False", "c": "Unknown", "d": "Unknown"}, "ok")
    assert pw.solve(texts + ["garbage"], qs)[1] == "1 unparsable"


def test_training_examples_cover_every_sentence():
    spec = load_config(ROOT / "configs/proofwriter.yaml")["training"]
    examples = xtasks.training_examples("proofwriter", ROOT / "data/proofwriter/train.json.gz", spec)
    assert len(examples) == 16619 and len({e["id"] for e in examples}) == len(examples)
    assert all(pw.read_lines(e["target"]) is not None for e in examples)


def test_run_and_score_with_gold_translations(tmp_path):
    rows = read_json(ROOT / "data/proofwriter/dev.inputs.json.gz")[:20]
    refs = read_json(ROOT / "data/proofwriter/dev.references.json.gz")
    answers = {p: "\n".join(g) or "None" for r in rows for p, g in zip(pw.prompts(r), refs[r["id"]]["gold"])}
    xtasks.run(ROOT / "configs/proofwriter.yaml", "0.8b", "proofwriter", None, ROOT / "data/proofwriter/dev.inputs.json.gz",
               tmp_path, limit=20, runner=Gold(answers), log=lambda *_: None)
    result = xtasks.score(tmp_path, ROOT / "data/proofwriter/dev.references.json.gz")
    assert result["answers"]["all"]["accuracy"] == 1.0 and result["steps"]["all"]["accuracy"] == 1.0
    assert result["answers"]["all"]["n"] == sum(len(r["questions"]) for r in rows)
    settings = select_model(load_config(ROOT / "configs/proofwriter.yaml"), "0.8b")["translation"]
    assert all(r["sample"] == 3 for r in xtasks.requests_for("proofwriter", rows[0], settings, None, sample=3))


def test_v3_units_flags_and_analysis_on_gold(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "3-translation" / "analysis"))
    import verify_pw
    from slm_decomposition import direct, verify
    from slm_decomposition.common import write_json
    refs = read_json(ROOT / "data/proofwriter/dev.references.json.gz")
    rows = read_json(ROOT / "data/proofwriter/dev.inputs.json.gz")
    gold = [{"id": r["id"], "texts": ["\n".join(g) or "None" for g in refs[r["id"]]["gold"]]} for r in rows]
    broken = json.loads(json.dumps(gold))
    for o in broken[::5]:  # 4B drops the last line of its first multi-line sentence
        i = next((k for k, t in enumerate(o["texts"]) if "\n" in t), None)
        if i is not None:
            o["texts"][i] = "\n".join(o["texts"][i].splitlines()[:-1])
    for folder in verify_pw.SOURCES.values():
        for size, outs in (("0.8b", gold), ("4b", broken if folder == "greedy" else gold)):
            write_json(tmp_path / "dev" / folder / size / "outputs.json", outs)
    entail, likelihood = verify.units("proofwriter", "dev", {"0.8b": str(tmp_path / "dev/greedy/0.8b/outputs.json"),
                                                            "4b": str(tmp_path / "dev/greedy/4b/outputs.json")})
    assert entail and likelihood
    write_json(tmp_path / "dev/scores/v0/units-proofwriter-dev.json", {k: 0.9 for k in entail})
    write_json(tmp_path / "dev/scores/logprob/likelihood-proofwriter-dev-0.8b.json", {k: -0.1 for k, v in likelihood.items() if v["size"] == "0.8b"})
    write_json(tmp_path / "dev/scores/logprob/likelihood-proofwriter-dev-4b.json", {k: -0.05 for k, v in likelihood.items() if v["size"] == "4b"})
    problems = verify_pw.load([tmp_path / "dev"], "dev")
    res = verify_pw.evaluate(problems, verify_pw.vc.read_v0([tmp_path / "dev"]))
    assert res["C0"]["accuracy"] == 1.0 and res["O2"]["accuracy"] == 1.0
    assert res["G4"]["accuracy"] < 1.0       # the dropped lines cost answers
    assert res["C10"]["accuracy"] == 1.0     # K < 1 for the incomplete 4B text, so V3 keeps the complete one
    assert res["C4"]["accuracy"] < 1.0       # likelihood alone prefers the (higher-L) incomplete 4B text
    assert verify.pw_flags("None", "Bob is kind.", "Bob is kind.") == ["none_with_name"]
    assert verify.pw_flags("Dave is kind.", "Bob is kind.", "Bob is kind.") == ["name_not_in_text", "named_person_missing"]
    assert direct.truth_answer("Let me think... so it holds.\nAnswer: true") == "True"
    assert len(direct.items("proofwriter", rows[:3])) == sum(len(r["questions"]) for r in rows[:3])
