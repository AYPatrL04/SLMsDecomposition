"""Phase 2 translation: the A3 training role, the runner (with an oracle in place of the model) and scoring."""

from pathlib import Path

import pytest

from slm_decomposition import fuzzy, translate
from slm_decomposition.common import load_config, read_json, select_model
from slm_decomposition.train import training_examples

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/translate.yaml"
DATA = ROOT / "data/phase2"


class Oracle:
    """Answers each prompt with a fixed text; `wrong` maps prompts to replacement answers."""

    def __init__(self, answers, wrong=None):
        self.answers, self.wrong, self.generated = answers, wrong or {}, 0

    def adapter_id(self, role):
        return "oracle"

    def generate(self, requests):
        self.generated += len(requests)
        return [{"key": r["key"], "role": r["role"], "text": self.wrong.get(r["prompt"], self.answers[r["prompt"]]),
                 "input_tokens": 10, "output_tokens": 5, "amortized_seconds": 0.01, "stop": "eos"} for r in requests]


def gold_answers(references):
    answers = {}
    for ref in references.values():
        answers.update((e["prompt"], e["target"]) for e in fuzzy.translation_examples(ref))
    return answers


def test_select_model():
    config = select_model(load_config(CONFIG), "0.8b")
    assert config["model"]["checkpoint"] == "Qwen/Qwen3.5-0.8B" and config["model"]["size"] == "0.8b"
    assert config["model"]["dtype"] == "auto"
    with pytest.raises(ValueError):
        select_model(load_config(CONFIG), "70b")


def test_translate_role_uses_every_passage():
    config = load_config(CONFIG)
    examples = training_examples(Path(config["data"]["train"]), config["training"])
    manifest = read_json(DATA / "manifest.json")["files"]["train.json.gz"]
    assert len(examples) == manifest["examples"] and len({e["id"] for e in examples}) == len(examples)
    assert {e["id"].rsplit("/", 1)[-1] for e in examples} == {"translate", "question"}
    assert sum(e["id"].endswith("/question") for e in examples) == config["training"]["parents"]
    bad = dict(config["training"], roles=["translate", "route"])
    with pytest.raises(ValueError):
        training_examples(Path(config["data"]["train"]), bad)


def adapter_file(tmp_path):
    path = tmp_path / "adapter.pt"
    path.write_bytes(b"stand-in")
    return path


def test_passages_with_gold_translations_solve_every_question(tmp_path):
    inputs = DATA / "D8-F2-dev.inputs.json.gz"
    references = read_json(DATA / "D8-F2-dev.references.json.gz")
    oracle = Oracle(gold_answers(references))
    out = tmp_path / "run"
    translate.run(CONFIG, "0.8b", adapter_file(tmp_path), inputs, out, limit=12, runner=oracle, log=lambda *_: None)
    scores = translate.score(out, DATA / "D8-F2-dev.references.json.gz")
    assert scores["answers"]["correct"] == scores["translation_correct"]["correct"] == 12
    assert scores["status"] == {"solved": 12} and scores["cost"]["calls"] == oracle.generated
    first = oracle.generated
    translate.run(CONFIG, "0.8b", adapter_file(tmp_path), inputs, out, limit=12, runner=oracle, log=lambda *_: None)
    assert oracle.generated == first  # resumed from the ledger


def test_a_flipped_sentence_is_scored_as_a_direction_error(tmp_path):
    inputs = DATA / "D8-F1-dev.inputs.json.gz"
    references = read_json(DATA / "D8-F1-dev.references.json.gz")
    answers = gold_answers(references)
    case = read_json(inputs)[0]
    ref = references[case["id"]]
    position = next(i for i, s in enumerate(ref["sentences"]) if " than " in s["gold"][0])
    example = fuzzy.translation_examples(ref)[position]
    flipped = example["target"].replace(" more than ", " fewer than ") if " more than " in example["target"] \
        else example["target"].replace(" fewer than ", " more than ")
    out = tmp_path / "run"
    translate.run(CONFIG, "2b", adapter_file(tmp_path), inputs, out, limit=1,
                  runner=Oracle(answers, {example["prompt"]: flipped}), log=lambda *_: None)
    scores = translate.score(out, DATA / "D8-F1-dev.references.json.gz")
    passage = scores["passages"][0]
    assert not passage["translation_correct"] and passage["sentence_correct"].count(False) == 1
    assert scores["sentence_errors"]["direction"] == 1


def test_sentence_test_runs_and_scores_by_stratum(tmp_path):
    inputs = DATA / "sentences.inputs.json.gz"
    rows = read_json(inputs)[:200]
    references = read_json(DATA / "sentences.references.json.gz")
    answers = {}
    for row in rows:
        req, = translate.requests_for(row, "sentences", load_config(CONFIG)["translation"])
        answers[req["prompt"]] = "\n".join(references[row["id"]]["gold"]) or "None"
    out = tmp_path / "run"
    translate.run(CONFIG, "4b", adapter_file(tmp_path), inputs, out, limit=200, runner=Oracle(answers),
                  log=lambda *_: None)
    scores = translate.score(out, DATA / "sentences.references.json.gz")
    assert scores["overall"]["correct"] == 200
    assert sum(s["n"] for s in scores["strata"].values()) == 200


def test_t0_solver_rejects_malformed_output():
    assert translate.solve(["Ava has seven mugs."], "How many mugs does Ava have more than Mia?") == (
        None, "malformed_statement")
    assert translate.solve(["Ava has 7 mugs.", "None", "Mia has 2 mugs fewer than Ava."],
                           "How many mugs does Ava have more than Mia?") == (2, "solved")
    assert translate.solve(["Ava has 7 mugs."], "How many mugs does Ava have more than Mia?") == (None, "unsolved")


def test_few_shot_prompt_uses_only_trained_wordings():
    task = fuzzy.translation_prompt(["Grace has 4 beds."], "Grace would need 18 more beds to match James.")
    shot = fuzzy.translation_prompt(["Grace has 4 beds."], "Grace would need 18 more beds to match James.", 8)
    assert shot.endswith(task) and shot.count("Output:") == 8
    for context, sentence, gold in fuzzy.SHOTS:
        assert "to match" not in " ".join(context + (sentence,))
        assert fuzzy.read_translation("\n".join(gold) or "None") is not None
    with pytest.raises(ValueError):
        fuzzy.translation_prompt([], "Emma has 8 cups.", len(fuzzy.SHOTS) + 1)


def test_probe_file_matches_its_builder():
    from slm_decomposition import probe
    from slm_decomposition.common import sha256
    rows = read_json(ROOT / "data/probes/to-match.inputs.json.gz")
    selected = probe.select(read_json(DATA / "sentences.inputs.json.gz"), read_json(DATA / "sentences.references.json.gz"))
    assert rows == selected and sum(probe.inverted(r["sentence"]) for r in rows) == 710
    manifest = read_json(ROOT / "data/probes/manifest.json")
    assert manifest["files"]["to-match.inputs.json.gz"] == sha256(ROOT / "data/probes/to-match.inputs.json.gz")


def test_base_model_runs_with_shots_in_the_manifest(tmp_path):
    rows = read_json(ROOT / "data/probes/to-match.inputs.json.gz")[:3]
    references = read_json(DATA / "sentences.references.json.gz")
    settings = load_config(CONFIG)["translation"]
    answers = {}
    for row in rows:
        prompt = fuzzy.translation_prompt(row["context"], row["sentence"], 8)
        answers[prompt] = "\n".join(references[row["id"]]["gold"]) or "None"
    inputs = tmp_path / "in.json"
    inputs.write_text(__import__("json").dumps(rows))
    translate.run(CONFIG, "0.8b", None, inputs, tmp_path / "out", runner=Oracle(answers), log=lambda *_: None, shots=8)
    receipt = read_json(tmp_path / "out/manifest.json")
    assert receipt["adapter"] == "none" and receipt["shots"] == 8
    assert all(row["text"] == answers[fuzzy.translation_prompt(r["context"], r["sentence"], 8)]
               for row, r in zip(read_json(tmp_path / "out/outputs.json"), rows))
    assert settings.get("shots", 0) == 0
