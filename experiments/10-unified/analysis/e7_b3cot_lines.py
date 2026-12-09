"""E7-B3-CoT hop-line pointing (user, December 5, 8:40 pm; follow-up to the teammate review and REPORT 11.37).

B3-CoT (the 0.8B fine-tuned on 2WikiMultiHopQA whole questions to write the gold hops, then the answer) writes one line
per hop, "<hop question> <answer>.", so its own per-line probability could point at a wrong hop as the pipeline's
weakest element does. This measures that, with the pipeline's rules wherever they apply:

  prepare  (CPU) join each of B3-CoT's 500 dev outputs to its generated text (inference cache key rebuilt from the
           evaluation prompt, the B3-CoT adapter and the 512-token cap; must be exact and complete).
  score    (GPU) teacher-force each generated text after its prompt with the same B3-CoT adapter and record the mean
           token log-probability of every line (a token belongs to the line holding its first non-newline character).
           Checks: the whole-text mean and the last-line mean agree with the values logged at generation.
  readout  (CPU) label B3-CoT's reading lines like the pipeline's reading hops (`unified_metrics.event_labels`): line i
           is labelled only if its question has the gold template of hop i (B3-CoT's own earlier answers
           substituted), and it is right if its answer has token F1 >= 0.8 with the gold hop answer. Comparison lines
           stay unlabelled, as the pipeline's code comparisons are. Pointing = the weakest reading line (primary; the
           pipeline's comparisons carry no score) or the weakest reasoning line (secondary) is a wrong one, among
           wrong answers with a labelled wrong reading line; chance and the bootstrap as in
           `e1_verification_readout.step_pointing`. Reported on the U2 assessment half and all 500, beside the
           pipeline's hops-only pointing (own and cross) on the same questions. Also AURC of B3-CoT's weakest line.

    python experiments/10-unified/analysis/e7_b3cot_lines.py prepare --run runs/a6000/e7-b3-a6000-1/out \
        --output runs/local/future-e7/b3cot-lines/texts.json.gz
    python experiments/10-unified/analysis/e7_b3cot_lines.py score --panels {out}/panels --texts {out}/texts.json.gz \
        --config {out}/train/cot.yaml --adapter {out}/adapter.pt --output {out}/lines.json       (A6000)
    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e7_b3cot_lines.py readout \
        --lines runs/a6000/e7-b3cot-lines-a6000-1/out/lines.json --run runs/a6000/e7-a6000-1/out \
        --seed2 runs/a6000/e7-a6000-seed2-1/out/tr-s2 --output experiments/10-unified/results/e7_b3cot_lines.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE)]

from slm_decomposition import stepsolve, unified as u, unified_metrics as metrics  # noqa: E402
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json  # noqa: E402
import e4_frozen_dev as frozen  # noqa: E402

CAP = 512


def prepare(args):
    cases = read_json(args.run / "panels" / "inputs.json.gz")
    adapter = args.run / "cot" / "adapter" / "adapter.pt"
    weights_id = hashlib.sha256(json.dumps({"whole": sha256(adapter)}, sort_keys=True).encode()).hexdigest()
    gens = {}
    with open(args.run / "cot" / "eval" / "generations.jsonl") as handle:
        for line in handle:
            if line.strip():
                g = json.loads(line)
                gens[g["key"]] = g
    outputs = {o["id"]: o for o in read_json(args.run / "cot" / "eval" / "outputs.json")}
    rows = []
    for case in cases:
        prompt = frozen.prompt(case, {}, "cot")
        g = gens.get(stepsolve.request_key(weights_id, frozen.inference.req("whole", prompt, CAP)))
        if g is None:
            raise ValueError(f"{case['id']}: no generation under the rebuilt cache key")
        if frozen.answer("hops", g) != outputs[case["id"]]["answer"]:
            raise ValueError(f"{case['id']}: generation and output disagree")
        rows.append({"id": case["id"], "prompt": prompt, "text": g["text"], "stop": g["stop"],
                     "logged": {"mean_logprob": g.get("mean_logprob"), "line_logprob": g.get("line_logprob")}})
    if len(rows) != len(outputs):
        raise ValueError("not every output was joined")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from slm_decomposition.panels import write_gz
    write_gz(args.output, rows)
    print(f"joined {len(rows)} generations; adapter {sha256(adapter)[:12]}")


def score(args):
    import torch
    config = select_model(load_config(args.config), "0.8b")
    runner = stepsolve.Runner(config, args.adapter, 8)
    lm, tok = runner.wrapper.lm, runner.tokenizer
    device = next(lm.parameters()).device
    rows = read_json(args.texts)
    out = []
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        seqs = []
        for r in batch:
            prompt = stepsolve.encode(tok, r["prompt"], [])
            enc = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)
            seqs.append((prompt, enc["input_ids"], enc["offset_mapping"]))
        width = max(len(p) + len(t) for p, t, _ in seqs)
        ids = torch.tensor([p + t + [tok.pad_token_id] * (width - len(p) - len(t)) for p, t, _ in seqs], device=device)
        mask = torch.tensor([[1] * (len(p) + len(t)) + [0] * (width - len(p) - len(t)) for p, t, _ in seqs],
                            device=device)
        with torch.inference_mode():
            states = lm.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
            for b, (r, (p, t, offsets)) in enumerate(zip(batch, seqs)):
                logits = lm.lm_head(states[b, len(p) - 1:len(p) + len(t) - 1]).float()
                lp = torch.log_softmax(logits, dim=-1).gather(1, torch.tensor(t, device=device)[:, None])[:, 0].tolist()
                text = r["text"]
                line_of = []
                for s, e in offsets:
                    k = s
                    while k < e and text[k] == "\n":
                        k += 1
                    line_of.append(text.count("\n", 0, min(k, len(text))))
                lines = text.split("\n")
                means = []
                for i in range(len(lines)):
                    chosen = [v for v, li in zip(lp, line_of) if li == i]
                    means.append(sum(chosen) / len(chosen) if chosen else None)
                last = max(i for i, m in enumerate(means) if m is not None)
                out.append({"id": r["id"], "lines": lines, "line_mean_logprob": means, "tokens": len(t),
                            "mean_logprob": sum(lp) / len(lp), "last_line_logprob": means[last],
                            "logged": r["logged"]})
        print(f"{min(start + args.batch, len(rows))}/{len(rows)}", flush=True)
    gaps = [abs(o["mean_logprob"] - o["logged"]["mean_logprob"]) for o in out if o["logged"]["mean_logprob"] is not None]
    lgaps = [abs(o["last_line_logprob"] - o["logged"]["line_logprob"]) for o in out
             if o["logged"]["line_logprob"] is not None]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"adapter_sha256": sha256(args.adapter), "texts_sha256": sha256(args.texts),
                             "check": {"mean_logprob_abs_gap_max": max(gaps), "mean_logprob_abs_gap_mean": sum(gaps) / len(gaps),
                                       "last_line_abs_gap_max": max(lgaps), "last_line_abs_gap_mean": sum(lgaps) / len(lgaps)},
                             "rows": out})
    print(json.dumps({"mean_gap_max": max(gaps), "last_line_gap_max": max(lgaps)}))


def split_line(line):
    """'<question>? <answer>.' -> (question, answer); comparison lines and others -> None."""
    line = line.strip()
    if " Comparing " in line or line.startswith("Answer:"):
        return None
    at = line.find("? ")
    if at < 0:
        return None
    return line[:at + 1], re.sub(r"\.$", "", line[at + 2:].strip())


def labelled_lines(row, ref):
    """Index -> right/wrong for B3-CoT's reading lines, by the pipeline's hop rule; plus every reasoning line."""
    questions, gold = ref.get("hop_questions") or [], ref.get("gold_hops") or []
    labels, reading, reasoning, answers = {}, [], [], {}
    for i, line in enumerate(row["lines"]):
        if not line.strip() or line.strip().startswith("Answer:"):
            continue
        reasoning.append(i)
        parts = split_line(line)
        if parts is None:
            continue
        hop = len(answers)
        reading.append(i)
        q, a = parts
        answers[hop + 1] = a
        if hop < len(questions) and hop < len(gold) and "The two relevant values" not in questions[hop]:
            template = questions[hop].split(": ", 1)[1]
            if metrics.normalize(u.substitute(template, answers)) == metrics.normalize(q):
                labels[i] = metrics.token_f1(a, gold[hop]["answer"]) >= 0.8
    return labels, reading, reasoning


def pointing(items, which, replications=5000, seed=17):
    import numpy as np
    hits, chance, wrong = [], [], 0
    for it in items:
        if it["right"] or not it["labels"] or all(it["labels"].values()):
            continue
        wrong += 1
        candidates = [(m, i) for m, i in it["scores"] if i in it[which] and m is not None]
        if not candidates:
            continue
        pointer = min(candidates)[1]
        if pointer not in it["labels"]:
            continue
        hits.append(int(not it["labels"][pointer]))
        chance.append(sum(not v for v in it["labels"].values()) / len(it["labels"]))
    diff = np.array(hits, dtype=float) - np.array(chance)
    rng = np.random.default_rng(seed)
    draws = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(replications)] if len(diff) else []
    return {"wrong_with_labelled_error": wrong, "eligible": len(diff), "hit": float(np.mean(hits)) if hits else None,
            "chance": float(np.mean(chance)) if chance else None, "difference": float(diff.mean()) if len(diff) else None,
            "ci95": np.percentile(draws, [2.5, 97.5]).tolist() if draws else None}


def readout(args):
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("e1_verification_readout", HERE / "e1_verification_readout.py")
    verification = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verification)
    data = read_json(args.lines)
    inputs, refs_path = args.run / "panels" / "inputs.json.gz", args.run / "panels" / "references.json.gz"
    refs = read_json(refs_path)
    _, b3 = metrics.load_run(Path(args.b3), inputs, refs_path)
    right = {r["id"]: r for r in b3}
    items = []
    for row in data["rows"]:
        labels, reading, reasoning = labelled_lines(row, refs[row["id"]])
        base = right[row["id"]]
        scores = [(math.exp(m) if m is not None else None, i) for i, m in enumerate(row["line_mean_logprob"])]
        weakest = min((s for s, i in scores if i in reasoning and s is not None), default=None)
        items.append({"id": row["id"], "group": base["group"], "right": base["right"], "answered": base["answered"],
                      "labels": labels, "reading": reading, "reasoning": reasoning, "scores": scores,
                      "kind": refs[row["id"]]["kind"],
                      "rank": {"weakest line": (weakest, None), "whole output": (math.exp(row["mean_logprob"]), None)}})
    by_id = {it["id"]: it for it in items}
    fit, test = metrics.dev_split(b3)
    test_ids = {r["id"] for r in test}
    report = {"check": data["check"], "labelled": {}, "pointing": {}, "pipeline_hops_only": {}, "ranking": {}}
    for name, chosen in (("assessment", [by_id[i] for i in test_ids]), ("all_500", items)):
        report["labelled"][name] = {"items": len(chosen), "with_labelled_line": sum(bool(it["labels"]) for it in chosen),
                                    "wrong": sum(not it["right"] for it in chosen),
                                    "wrong_with_labelled_wrong_line": sum(bool((not it["right"]) and it["labels"]
                                                                               and not all(it["labels"].values()))
                                                                          for it in chosen)}
        report["pointing"][name] = {"weakest reading line": pointing(chosen, "reading"),
                                    "weakest reasoning line": pointing(chosen, "reasoning")}
    for pipe, folder in (("pipeline", args.run / "tr"), ("pipeline seed 2", args.seed2)):
        rows = verification.add_scores(metrics.load_run(Path(folder), inputs, refs_path)[1])
        _, ptest = metrics.dev_split(rows)
        report["pipeline_hops_only"][pipe] = {
            name: {m: verification.step_pointing(chosen, m) for m in ("own_step", "cross_step")}
            for name, chosen in (("assessment", ptest), ("all_500", rows))}
    test_rows = []
    for r in test:
        it = by_id[r["id"]]
        test_rows.append(dict(r, scores=it["rank"]))
    report["ranking"]["assessment"] = {m: {"aurc": metrics.aurc(test_rows, m), "auroc": metrics.auroc(
        [(metrics.score_of(r, m), r["right"]) for r in test_rows if r["answered"] and metrics.score_of(r, m) is not None])}
        for m in ("weakest line", "whole output")}
    write_json(args.output, report)

    print("check:", json.dumps(report["check"]))
    for name in ("assessment", "all_500"):
        print(f"== {name}: {json.dumps(report['labelled'][name])}")
        for m, p in report["pointing"][name].items():
            ci = p["ci95"]
            print(f"  B3-CoT {m:24s} " + ("no eligible answers" if p["hit"] is None else
                  f"{100 * p['hit']:.1f} vs {100 * p['chance']:.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] "
                  f"(n {p['eligible']} of {p['wrong_with_labelled_error']})"))
        for pipe, d in report["pipeline_hops_only"].items():
            for m, p in d[name].items():
                ci = p["ci95"]
                print(f"  {pipe:15s} hops only, {m:10s} {100 * p['hit']:.1f} vs {100 * p['chance']:.1f} "
                      f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] (n {p['eligible']} of {p['wrong_with_labelled_error']})")
    for m, v in report["ranking"]["assessment"].items():
        print(f"  ranking, assessment: {m:12s} AURC {v['aurc']:.3f} AUROC {v['auroc']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    s = commands.add_parser("score")
    for name in ("panels", "texts", "config", "adapter", "output"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--batch", type=int, default=8)
    r = commands.add_parser("readout")
    for name in ("lines", "run", "seed2", "output"):
        r.add_argument(f"--{name}", type=Path, required=True)
    r.add_argument("--b3", type=Path, default=Path("runs/a6000/e7-b3-a6000-1/out/cot/eval"))
    args = parser.parse_args()
    {"prepare": prepare, "score": score, "readout": readout}[args.command](args)


if __name__ == "__main__":
    main()
