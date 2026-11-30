"""Plan Section 39 (SB): prompts, gold targets, checks and the step pipeline with an exact fake model."""

from collections import Counter
from pathlib import Path
import re

import pytest

from slm_decomposition import stepsolve as sb
from slm_decomposition.common import load_config, read_json
from slm_decomposition.source_check import parse_fact

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stepsolve.yaml"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def examples(config):
    return sb.all_parent_examples(config["data"]["train"], config["training"])


def test_training_mixture(examples, config):
    counts = Counter(e["kind"] for e in examples)
    assert counts["merge"] == counts["ws"] == counts["direct"] == counts["program"] == 512
    assert counts["node"] > 4000 and counts["insufficient"] > 200
    assert len(examples) - len({(e["prompt"], e["target"]) for e in examples}) < 10  # repeats only across parents
    assert {e["k"] for e in examples if e["kind"] == "node"} == set(config["training"]["ks"])
    plain = sb.training_examples(config["data"]["train"], config["training"])
    assert [set(e) for e in plain[:1]] == [{"id", "prompt", "target"}]


def test_training_answers_have_both_signs(examples):
    """About half the parents ask their comparison swapped, so their gold answer is negative (Section 39 B0 fix)."""
    for kind in ("merge", "ws", "direct"):
        rows = [e for e in examples if e["kind"] == kind]
        for e in rows:
            assert int(re.search(r"Answer: (-?\d+)\s*$", e["target"])[1]) == e["answer"]
            assert (e["answer"] < 0) == e["flipped"]
        assert 200 < sum(e["answer"] < 0 for e in rows) < 312
    for e in (e for e in examples if e["kind"] == "program" and e["flipped"]):
        names = re.findall(r"^answer = (\w+) - (\w+)$", e["target"], re.M)
        assert len(names) == 1
    for e in examples:
        if e["kind"] == "node":  # node prompts ask about one person, never the comparison
            assert re.search(r"^Question: How many .+ does \S+ have\?$", e["prompt"], re.M)


def test_gold_nodes_pass_the_check(config):
    parents = read_json(config["data"]["train"])
    checked = 0
    for row in parents[:64]:
        case = {k: row[k] for k in ("id", "document", "question")}
        unit, names, sign = sb.question_owners(case)
        by_name = {c["name"].casefold(): c for c in row["children"]}
        chains = [sb.chain_from_steps(by_name[n.casefold()]) for n in names]
        for chain in chains:
            depth = len(chain["path"]) - 1
            for k in (1, 2, 4):
                for m in range(len(sb.roles.chunk_spans(depth, k))):
                    start = sb.roles.chunk_spans(depth, k)[m][0]
                    spec = sb.node_spec(case, chain, k, m, unit, chain["values"][start] if m else None)
                    target = sb.node_target(spec, chain)
                    assert sb.check_node(target, spec) == 1, target
                    assert sb.parse_node(target, spec["owner"], unit) == (chain["values"][sb.roles.chunk_spans(depth, k)[m][1]], False)
                    checked += 1
        amounts = [c["values"][-1] for c in chains]
        text = sb.compare_text(names, amounts, sign, unit)
        assert sb.check_merge(text, names, amounts, sign, unit) == 1
        assert int(text.rsplit(" ", 1)[-1]) == row["answer"]
    assert checked > 300


def test_check_rejects_slips(config):
    row = read_json(config["data"]["train"])[1]
    case = {k: row[k] for k in ("id", "document", "question")}
    unit, names, _ = sb.question_owners(case)
    chain = next(sb.chain_from_steps(c) for c in row["children"] if len(c["steps"]) > 2)
    spec = sb.node_spec(case, chain, 4, 0, unit)
    target = sb.node_target(spec, chain)
    lines = target.splitlines()
    m = sb.LINE.fullmatch(lines[1])
    slip = lines[1][:m.start("value")] + str(int(m["value"]) + 1) + lines[1][m.end("value"):]
    assert sb.check_node("\n".join([lines[0], slip] + lines[2:]), spec) == 0
    flipped = lines[1].replace(" + ", " # ").replace(" - ", " + ").replace(" # ", " - ")
    assert sb.check_node("\n".join([lines[0], flipped] + lines[2:]), spec) == 0
    assert sb.check_node(sb.INSUFFICIENT, spec) == 0
    assert sb.parse_node("S1: x\nINSUFFICIENT", spec["owner"], unit) == (None, True)


def test_worked_examples(config):
    shots = sb.worked_examples(config["data"]["train"], config["training"], 3)
    for k in (1, 2, 4):
        assert len(shots[f"node{k}"]) == 3
        assert "Given:" not in shots[f"node{k}"][0][0] and all("Given:" in p for p, _ in shots[f"node{k}"][1:])
    assert [t for _, t in shots["review"]] == list(sb.REVIEW_CHOICES)
    assert all(len(shots[kind]) == 3 for kind in ("merge", "ws", "direct", "program"))
    for kind in ("merge", "ws", "direct"):
        answers = [int(re.search(r"Answer: (-?\d+)\s*$", t)[1]) for _, t in shots[kind]]
        assert any(a > 0 for a in answers) and any(a < 0 for a in answers)


def solve_prompt(prompt):
    """An exact solver for node and merge prompts, standing in for the model."""
    head = prompt.split("\n\n")[0].splitlines()
    question = next(line for line in head if line.startswith("Question: "))
    if question.startswith("Question: How many") and question.endswith(" have?") and "Statements:" in head:
        known, out = {}, []
        unit, owner = re.fullmatch(r"Question: How many (.+) does (\S+) have\?", question).groups()
        if head[0].startswith("Given: "):
            name, value = re.fullmatch(r"Given: (\S+) has (-?\d+) .+\.", head[0]).groups()
            known[name.casefold()] = (name, int(value))
        last = None
        for line in head:
            m = re.fullmatch(r"S(\d+): (.+)", line)
            if not m:
                continue
            fact = parse_fact(m[2])
            words = m[2].split()
            if fact.other is None:
                known[fact.subject] = (words[0], fact.amount)
                out.append(f"S{m[1]}: {words[0]} = {fact.amount} {unit}")
                last = fact.subject
                continue
            other = words[-1].rstrip(".")
            if fact.other in known:
                new, src, delta, name = fact.subject, fact.other, fact.amount, words[0]
            else:
                new, src, delta, name = fact.other, fact.subject, -fact.amount, other
            src_name, previous = known[src]
            known[new] = (name, previous + delta)
            out.append(f"S{m[1]}: {name} = {src_name} {previous} {'+' if delta >= 0 else '-'} {abs(delta)} = "
                       f"{previous + delta} {unit}")
            last = new
        return "\n".join(out + [f"Value: {owner} = {known[last][1]} {unit}"])
    if "Answer the question from these two amounts." in prompt:
        (a, x, unit), (b, y, _) = [re.fullmatch(r"(\S+) has (-?\d+) (.+)\.", line).groups() for line in head[:2]]
        sign = 1 if " more than " in question else -1
        return sb.compare_text([a, b], [int(x), int(y)], sign, unit)
    return "Answer: 0"


class ExactRunner:
    weights_id = "exact-fake"

    def generate(self, requests):
        rows = []
        for r in requests:
            if r["choices"]:
                rows.append({"key": r["key"], "choice_logprobs": [-0.1, -2.5]})
            else:
                rows.append({"key": r["key"], "text": solve_prompt(r["prompt"]), "line_logprob": -0.01, "mean_logprob": -0.01})
        return rows


@pytest.mark.parametrize("panel", ["D8-dev", "D16-dev"])
def test_exact_fake_model_reproduces_the_answers(tmp_path, panel):
    inputs = ROOT / "data" / "ladder" / f"{panel}.inputs.json.gz"
    references = read_json(ROOT / "data" / "ladder" / f"{panel}.references.json.gz")
    sb.run(CONFIG, "0.8b", None, inputs, tmp_path, ["step1", "step2", "step4", "exact", "direct", "vote4"],
           signals_ks=[2], limit=6, runner=ExactRunner(), log=lambda *_: None)
    rows = read_json(tmp_path / "outputs.json")
    for row in rows:
        gold = references[row["id"]]["answer"]
        assert row["exact"]["answer"] == gold
        for arm in ("step1", "step2", "step4"):
            assert row[arm]["answer"] == gold
            nodes = [n for c in row[arm]["chains"] for n in c["nodes"]] + [row[arm]["merge"]]
            assert all(n["C"] == 1 for n in nodes)
            assert all(("A" in n) == (arm == "step2") for n in nodes)
        assert len(row["step1"]["chains"][0]["nodes"]) == references[row["id"]]["depths"][0]
        assert row["vote4"]["answer"] == 0


class NoisyRunner(ExactRunner):
    """Gets a share of nodes wrong (by key hash) and is less confident on those."""

    def __init__(self, name, rate):
        self.weights_id, self.rate = name, rate

    def generate(self, requests):
        import hashlib
        rows = []
        for r in requests:
            h = int(hashlib.sha256((self.weights_id + r["key"]).encode()).hexdigest()[:8], 16) / 2 ** 32
            if r["choices"]:
                rows.append({"key": r["key"], "choice_logprobs": [-0.1, -2.5] if h > 0.3 else [-2.5, -0.1],
                             "input_tokens": 10, "seconds": 0.01})
                continue
            text = solve_prompt(r["prompt"])
            wrong = h < self.rate and r["role"] == "node"
            if wrong:
                head, value = text.rsplit(" = ", 1)
                number, unit = value.split(" ", 1)
                text = f"{head} = {int(number) + 1} {unit}"
            rows.append({"key": r["key"], "text": text, "line_logprob": -0.001, "mean_logprob": -1.5 if wrong else -0.05 - h / 10,
                         "input_tokens": 50, "output_tokens": 20, "seconds": 0.01})
        return rows


def test_analysis_end_to_end(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("verify_sb", ROOT / "experiments" / "4-step-solving" / "analysis" / "verify_sb.py")
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    refs = ROOT / "data" / "ladder" / "D16-dev.references.json.gz"
    runs = []
    for split, limit in (("D16-dev", 40), ("D16-B", 40)):
        for size, regime, rate in (("0.8b", "F", 0.2), ("0.8b", "T", 0.01), ("4b", "F", 0.05), ("4b", "T", 0.005)):
            out = tmp_path / f"{split}-{size}-{regime}"
            sb.run(CONFIG, size, None, ROOT / "data" / "ladder" / "D16-dev.inputs.json.gz", out,
                   ["step1", "step2", "step4", "ws", "direct", "exact"], signals_ks=[1, 2, 4], limit=limit,
                   runner=NoisyRunner(f"{size}{regime}{split}", rate), log=lambda *_: None)
            runs.append(f"{split}:{size}:{regime}={out}")
    args = type("A", (), {"references": [f"D16-dev={refs}", f"D16-B={refs}"], "run": runs, "primary": "0.8b:T",
                          "output": str(tmp_path / "sb.json")})
    vs.analyse(args)
    result = read_json(tmp_path / "sb.json")
    assert result["rules"]["bar"]["regime"] == "F" and result["rules"]["signal"] in ("P", "A", "R")
    assert set(result["tests"]) == {"HS1", "HS2", "HS3"} and all("holm_p" in t for t in result["tests"].values())
    nodes = result["splits"]["D16-B"]["nodes"]["0.8b:F:step1"]
    assert 0.7 < nodes["local_accuracy"] < 0.9 and nodes["auroc"]["P"] > 0.9
    assert result["splits"]["D16-B"]["arms"]["0.8b:T:exact"]["accuracy"] == 1.0


def test_test_panel_builder_excludes_earlier_cases():
    """Uses a different seed label ('sbtest'), so the real D8-B and D16-B stay unbuilt until the freeze."""
    from slm_decomposition import sb_panels
    from slm_decomposition.panels import generate, signatures
    taken, sources, excluded = sb_panels.exclusions(ROOT)
    assert excluded > 4000 and "data/train.json.gz" in sources
    before = set(taken)
    cases, references = generate("D16", "sbtest", 6, (16, 16), taken)
    assert len(cases) == 6 and len({r["sign"] for r in references.values()}) == 3
    for case in cases:
        assert not any(k in before for k in signatures(case) if k is not None)
        assert sb.supplied_chains(case) is not None


def tiny_model(config):
    """A randomly initialised Qwen3.5 with the 0.8B's tokenizer, vocabulary and tied embeddings, but tiny."""
    import json
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from slm_decomposition.model import TextModel
    options = config["model"]
    try:
        path = hf_hub_download(options["checkpoint"], "config.json", revision=options["revision"], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(options["checkpoint"], revision=options["revision"], local_files_only=True)
    except Exception:
        pytest.skip("the 0.8B tokenizer is not cached")
    text = json.loads(Path(path).read_text())["text_config"]
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
                linear_value_head_dim=16, mtp_num_hidden_layers=0, layer_types=None)
    text.pop("model_type", None)
    torch.manual_seed(0)
    lm = Qwen3_5ForCausalLM(Qwen3_5ForCausalLM.config_class(**text)).float()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return TextModel(lm, options["checkpoint"], options["revision"]), tokenizer


@pytest.mark.parametrize("full", [False, True])
def test_training_and_loading_paths(tmp_path, monkeypatch, full):
    """Two updates of LoRA or full fine-tuning on a tiny model; the saved weights load back for inference."""
    import torch
    from slm_decomposition import train as trainer
    from slm_decomposition.common import select_model
    config = select_model(load_config(CONFIG), "0.8b")
    config["model"]["device"] = "cpu"
    made = {}

    def fake_load(options):
        made["model"], made["tok"] = tiny_model(config)
        return made["model"], made["tok"]

    monkeypatch.setattr(trainer, "load_model", fake_load)
    monkeypatch.delenv("SLM_DTYPE", raising=False)
    trainer.train(config, Path(config["data"]["train"]), tmp_path, max_updates=2, save_at=(1,), full=full)
    saved = torch.load(tmp_path / "smoke-adapter.pt", weights_only=True)
    assert ("full" in saved) == full and ("adapter" in saved) != full
    assert (tmp_path / "checkpoint-1.pt").exists()
    if full:
        assert "lm_head.weight" not in saved["full"]  # tied to the embeddings
        wrapper, _ = tiny_model(config)
        before = wrapper.lm.model.embed_tokens.weight.detach().clone()
        sb.load_weights(wrapper, tmp_path / "smoke-adapter.pt")
        after = wrapper.lm.model.embed_tokens.weight
        assert not torch.equal(before, after)
        assert torch.equal(after, saved["full"]["model.embed_tokens.weight"].float())
        assert wrapper.lm.lm_head.weight.data_ptr() == after.data_ptr()
