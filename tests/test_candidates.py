"""Plan Sections 18-19: seeded samples, feedback re-translation and multi-source scoring units."""
import json
from pathlib import Path

from slm_decomposition import candidates, verify, xtasks
from slm_decomposition.common import load_config, read_json, select_model, write_json
from slm_decomposition.ladder import request_key

ROOT = Path(__file__).resolve().parents[1]


class Gold:
    """Fake runner: answers a (feedback) prompt with the gold translation of its sentence."""

    def __init__(self, answers):
        self.answers, self.seen = answers, []

    def adapter_id(self, role):
        return "fake"

    def generate(self, requests):
        self.seen += [r["prompt"] for r in requests]
        return [{"key": r["key"], "role": r["role"], "text": self.answers[r["prompt"].split("\n\nYour previous answer was:")[0]],
                 "input_tokens": 10, "output_tokens": 5, "amortized_seconds": 0.01, "stop": "eos"} for r in requests]


def gold_outputs(split):
    rows = read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/clutrr/{split}.references.json.gz")
    outs, answers = [], {}
    for row in rows:
        sentences, gold = xtasks.clutrr_gold(row["document"], refs[row["id"]])
        texts = ["\n".join(g) or "None" for g in gold]
        for i, s in enumerate(sentences):
            answers[xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], s)] = texts[i]
        outs.append({"id": row["id"], "texts": texts})
    return outs, answers


def test_samples_have_their_own_requests():
    settings = select_model(load_config(ROOT / "configs/clutrr.yaml"), "0.8b")["translation"]
    row = read_json(ROOT / "data/clutrr/dev.inputs.json.gz")[0]
    greedy = xtasks.requests_for("clutrr", row, settings, None)
    sampled = xtasks.requests_for("clutrr", row, settings, None, sample=2)
    assert all(r["sample"] is None for r in greedy) and all(r["sample"] == 2 for r in sampled)
    assert [r["prompt"] for r in greedy] == [r["prompt"] for r in sampled]
    assert {request_key("a", r) for r in greedy}.isdisjoint(request_key("a", r) for r in sampled)


def test_feedback_retranslates_only_open_steps_with_problems(tmp_path):
    outs, answers = gold_outputs("dev")
    broken = json.loads(json.dumps(outs))
    broken_at = set()
    for o in broken[::30]:  # 4B drops a line of a non-spouse relation (a spouse line implies its inverse)
        i = next((k for k, t in enumerate(o["texts"]) if t != "None" and not any(w in t for w in ("husband", "wife"))), None)
        if i is None:
            continue
        o["texts"][i] = o["texts"][i].splitlines()[0]
        broken_at.add((o["id"], i))
    write_json(tmp_path / "g08.json", outs)
    write_json(tmp_path / "g4.json", broken)
    v0 = {}
    for row in read_json(ROOT / "data/clutrr/dev.inputs.json.gz"):
        for (_, premise), text in zip(verify.clutrr_steps(row), next(o for o in outs if o["id"] == row["id"])["texts"]):
            for st in verify.clutrr_statements(text) or []:
                v0[verify.key(premise, st)] = 0.9
    write_json(tmp_path / "v0.json", v0)
    greedy = {"0.8b": str(tmp_path / "g08.json"), "4b": str(tmp_path / "g4.json")}
    redone = {}
    for size in ("4b", "0.8b"):
        runner = Gold(answers)
        candidates.feedback_run(ROOT / "configs/clutrr.yaml", size, __file__, "dev", greedy, tmp_path / "v0.json",
                                tmp_path / f"fb-{size}", runner=runner, log=lambda *_: None)
        result = read_json(tmp_path / f"fb-{size}" / "outputs.json")
        redone[size] = {(o["id"], i): t for o in result for i, t in enumerate(o["texts"]) if t is not None}
        assert len(redone[size]) == len(set(runner.seen))
    gold = {o["id"]: o["texts"] for o in outs}
    assert broken_at <= set(redone["4b"])  # every broken step is re-translated, and fixed
    assert all(t == gold[i][k] for (i, k), t in redone["4b"].items())
    # elsewhere both texts are the same gold text, so 0.8B re-translates only where 4B also does: gold steps that trip
    # a code check (e.g. 'None' for a sentence naming two people)
    assert set(redone["0.8b"]) <= set(redone["4b"])
    assert len(redone["4b"]) - len(redone["0.8b"]) <= len(broken_at)
    greedy_fb = str(tmp_path / "fb-4b" / "outputs.json")

    # scoring units: several sources per size, None skipped, one prompt per sentence
    entail, likelihood = verify.units("clutrr", "dev", {"0.8b": [greedy["0.8b"], greedy_fb],
                                                        "4b": [greedy["4b"]]})
    single, _ = verify.units("clutrr", "dev", {"0.8b": greedy["0.8b"], "4b": greedy["4b"]})
    assert set(single) <= set(entail)
    assert all(v["text"] is not None for v in likelihood.values())
