"""B3-CoT targets: every rendered reasoning text must re-derive the gold answer, and the evaluation parser must read
that answer back from the target."""
import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "10-unified" / "analysis"))

import e4_whole_sft as sft  # noqa: E402
import e4_frozen_dev as frozen  # noqa: E402
from slm_decomposition import clutrr, unified_metrics as metrics  # noqa: E402


def rows(name, n=150):
    return json.load(gzip.open(ROOT / "data" / f"{name}.json.gz"))[:n]


def check(task, built, golds=None):
    assert built
    for row in built:
        assert row["target"].count("\nAnswer: ") == 1
        parsed = frozen.answer(task, {"text": row["target"], "stop": "eos"})
        gold = golds[row["id"]] if golds else row["target"].rsplit("Answer: ", 1)[1]
        assert parsed is not None
        assert metrics.correct(task, parsed, gold if task != "quantity" else int(gold))


def test_mathgap_both_sources():
    for name in ("phase2/train", "train"):
        built = list(sft.examples("quantity", rows(name), "cot"))
        check("quantity", built)
        assert all("Find " in r["target"] for r in built)


def test_mathgap_arithmetic_is_consistent():
    reasoning, answer = sft.mathgap_cot(rows("phase2/train", 1)[0])
    assert reasoning.endswith(f"= {answer}.")


@pytest.mark.skipif(not (clutrr.SOURCE / "store" / "rules_store.yaml").exists(), reason="CLUTRR rule store not present")
def test_clutrr():
    check("kinship", list(sft.examples("kinship", rows("clutrr/train"), "cot", clutrr.load_rules())))


def test_proofwriter_derivations_match_solver():
    built = list(sft.examples("rules", rows("proofwriter/train", 40), "cot"))
    check("rules", built)
    assert {r["target"].rsplit("Answer: ", 1)[1] for r in built} == {"True", "False", "Unknown"}


def test_medcalc():
    source = rows("medcalc/train", 60)
    golds = {r["id"]: r["reference"] for r in source}  # judged within the reference range, as in evaluation
    check("calculator", list(sft.examples("calculator", source, "cot")), golds)


def test_direct_targets_unchanged():
    built = list(sft.examples("kinship", rows("clutrr/train", 5)))
    assert all(r["target"].startswith("Answer: ") and "Think step by step" not in r["prompt"] for r in built)
