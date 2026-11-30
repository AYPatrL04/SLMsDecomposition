"""Phase 2 wording tiers, the T1a sentence-level test and translation scoring."""

from collections import Counter
from pathlib import Path
import json
import sys

from slm_decomposition import fuzzy
from slm_decomposition.common import read_json
from slm_decomposition.panels import existing_signatures, signatures

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phase2"
MANIFEST = json.loads((DATA / "manifest.json").read_text())


def gold_of(reference):
    return [g for s in reference["sentences"] for g in s["gold"]]


def test_number_words():
    assert [fuzzy.number_words(n) for n in (7, 20, 21, 100, 120)] == [
        "seven", "twenty", "twenty-one", "one hundred", "one hundred and twenty"]


def test_every_tier_renders_and_solves():
    for case, reference in fuzzy.draw_cases("test|fuzzy", 9, (4, 4), set()):
        for tier in fuzzy.TIERS:
            public, ref = fuzzy.render(case, reference, tier)  # render() validates
            assert fuzzy.solve_translation(gold_of(ref), ref["question_gold"]["gold"]) == reference["answer"]
            assert fuzzy.segment(public["document"]) == [s["text"] for s in ref["sentences"]]
            if tier == "F0":
                assert public["question"] == case["question"]
                assert {s["construction"] for s in ref["sentences"]} <= {"has", "more_than", "fewer_than", "less_than"}


def test_scoring_and_error_types():
    gold = ["Ava has 7 mugs more than Logan."]
    assert fuzzy.sentence_correct("Logan has 7 mugs fewer than Ava.", gold)
    assert fuzzy.sentence_correct("Logan has 7 mugs less than Ava.", gold)
    assert fuzzy.error_type("Ava has 7 mugs fewer than Logan.", gold) == "direction"
    assert fuzzy.error_type("Logan has 7 mugs more than Ava.", gold) == "subject_swap"
    assert fuzzy.error_type("Ava has 8 mugs more than Logan.", gold) == "wrong_number"
    assert fuzzy.error_type("Ava has 7 cups more than Logan.", gold) == "unit"
    assert fuzzy.error_type("Ava has 7 mugs more than Mia.", gold) == "wrong_name"
    assert fuzzy.error_type("None", gold) == "dropped"
    assert fuzzy.error_type("Ava has seven mugs more than Logan.", gold) == "malformed"
    assert fuzzy.sentence_correct("None", []) and fuzzy.error_type("Ava has 3 mugs.", []) == "invented"
    two = ["Ava has 3 mugs.", "Mia has 2 mugs fewer than Ava."]
    assert fuzzy.sentence_correct("Ava has 2 mugs more than Mia.\nAva has 3 mugs.", two)
    assert fuzzy.question_correct("How many mugs does Logan have less than Ava?",
                                  "How many mugs does Ava have more than Logan?")
    assert not fuzzy.question_correct("How many mugs does Logan have more than Ava?",
                                      "How many mugs does Ava have more than Logan?")


def test_files_match_manifest():
    import gzip
    import hashlib
    for name, info in MANIFEST["files"].items():
        with gzip.open(DATA / name, "rb") as handle:
            assert hashlib.sha256(handle.read()).hexdigest() == info["sha256"], name


def test_panels_share_cases_across_tiers_and_validate():
    for panel, (depths, n) in fuzzy.PANELS.items():
        canonical = []
        for tier in fuzzy.TIERS:
            inputs = read_json(DATA / f"{panel}-{tier}-dev.inputs.json.gz")
            references = read_json(DATA / f"{panel}-{tier}-dev.references.json.gz")
            assert len(inputs) == n and list(references) == [c["id"] for c in inputs]
            for case in inputs:
                ref = references[case["id"]]
                fuzzy.validate(case, ref)
                assert ref["tier"] == tier and ref["depths"] == list(depths)
            canonical.append([references[c["id"]]["canonical"]["id"] for c in inputs])
            assert Counter(r["sign"] for r in references.values()) == Counter(
                fuzzy.SIGNS[i % 3] for i in range(n))
        assert canonical[0] == canonical[1] == canonical[2]  # paired comparisons across tiers


def test_sentence_test_strata():
    inputs = read_json(DATA / "sentences.inputs.json.gz")
    references = read_json(DATA / "sentences.references.json.gz")
    assert len({i["id"] for i in inputs}) == len(inputs) == len(references)
    counts = Counter(r["stratum"] for r in references.values())
    assert set(counts) == fuzzy.expected_strata()
    assert set(counts.values()) == {fuzzy.PER_STRATUM}
    for item in inputs:
        gold = references[item["id"]]
        assert len(item["context"]) <= fuzzy.CONTEXT
        if item["kind"] == "question":
            assert fuzzy.question_correct(gold["gold"][0], gold["gold"][0])
        else:
            assert fuzzy.sentence_correct("\n".join(gold["gold"]) or "None", gold["gold"])


def test_training_has_no_held_out_wording_and_examples_fit():
    rows = read_json(DATA / "train.json.gz")
    for row in rows:
        ref = row["reference"]
        fuzzy.validate({k: row[k] for k in ("id", "document", "question")}, ref)
        assert max(ref["depths"]) <= fuzzy.TRAIN_DEPTH[1]
        used = {s["construction"] for s in ref["sentences"]} | {p for s in ref["sentences"] for p in s.get("parts", [])}
        assert not used & fuzzy.HELD_OUT and ref["question_gold"]["construction"] not in fuzzy.HELD_OUT
    examples = [e for row in rows for e in fuzzy.translation_examples(row["reference"])]
    assert len(examples) == MANIFEST["files"]["train.json.gz"]["examples"]


def test_disjoint_from_study_ladder_and_each_other():
    taken = existing_signatures([ROOT / "data/train.json.gz", ROOT / "data/inputs.json.gz",
                                 *sorted((ROOT / "data/ladder").glob("[!.]*.inputs.json.gz"))])
    seen = set()
    groups = [read_json(DATA / f"{p}-F0-dev.references.json.gz").values() for p in fuzzy.PANELS]
    groups.append(row["reference"] for row in read_json(DATA / "train.json.gz"))
    for group in groups:
        for ref in group:
            keys = {k for k in signatures(ref["canonical"]) if k is not None}
            assert not keys & taken and not keys & seen
            seen |= keys


def test_generator_reproduces_files(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["fuzzy", "--output", str(tmp_path)])
    fuzzy.main()
    assert json.loads((tmp_path / "manifest.json").read_text())["files"] == MANIFEST["files"]
