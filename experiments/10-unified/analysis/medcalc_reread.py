"""MedCalc re-read of the least confident parameter (development only; user, December 8).

On MedCalc every wrong answer of the final version has at least one parameter extracted wrong (none is a code error),
and in about 60% of the wrong answers with exactly one wrong parameter that parameter is the least confident one
(REPORT 11.54). This study re-reads only that parameter and lets code recompute the answer.

`generate` (GPU): for every MedCalc development question and each final-version seed (17 and 2):
  - the baseline: the seed's translator extracts every parameter (greedy, the hybrid's prompts and caps);
  - the least confident parameter (lowest own probability) is read again by three candidates:
      peer      the other seed's translator, greedy
      task      the MedCalc-only (task-specific) translator, greedy, its own prompt format
      samples   4 samples of the same translator (temperature sampling as in E3)
  Texts and probabilities are saved; nothing is scored on the GPU.

`score` (CPU): rebuilds each answer with code from the saved texts under several rules (replace always; replace
when the candidate is more confident; only below a confidence threshold tau; the most confident of all; the samples'
majority), picks the rule and tau on the fit half of the group split (best accuracy, repairs at least twice the
damages), and reports it on the assessment half and on all 548, with paired 95% group intervals. Also reported:
the oracle (the gold value for the least confident parameter).

    python experiments/10-unified/analysis/medcalc_reread.py generate --inputs PANEL/inputs.json.gz \\
        --t17 S17.pt --t2 S2.pt --task-specific CALC.pt --output OUT
    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/medcalc_reread.py score --run OUT \\
        --inputs PANEL/inputs.json.gz --references PANEL/references.json.gz --output RESULT.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from slm_decomposition import stepsolve, unified as u, unified_eval as inference, unified_metrics as metrics, xtasks
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger

CONFIG = Path("configs/unified-translator.yaml")
K = 4
SEEDS = {"s17": ("t17", "t2"), "s2": ("t2", "t17")}


def tagged_prompt(item):
    return inference.unit_prompt("calculator", item, True)


def as_tagged(item, text):
    """The task-specific translator answers in its own format; convert it to the tagged line the parser expects."""
    ok, value = xtasks.read_value(text)
    return u.parameter_target(item["name"], value) if ok else ""


def generate(args):
    cases = [c for c in read_json(args.inputs) if c["task"] == "calculator"][:args.limit]
    cfg = select_model(load_config(CONFIG), "0.8b")
    runner = inference.MixedAdapterRunner(cfg, {"t17": args.t17, "t2": args.t2, "tsc": args.task_specific}, 8)
    cap = inference.CAPS["parameter"]

    def one(case, own, peer):
        units = case["units"]
        rows = yield [inference.req(own, tagged_prompt(item), cap) for item in units]
        texts = [r["text"] for r in rows]
        probs = [inference.probability(r) for r in rows]
        k = min(range(len(units)), key=lambda i: probs[i] if probs[i] is not None else -1)
        item = units[k]
        extra = yield [inference.req(peer, tagged_prompt(item), cap), inference.req("tsc", item["prompt"], cap),
                       *(stepsolve.request(own, tagged_prompt(item), cap, sample=s) for s in range(K))]
        cand = {"peer": (extra[0]["text"], inference.probability(extra[0])),
                "task": (as_tagged(item, extra[1]["text"]), inference.probability(extra[1]))}
        for s in range(K):
            cand[f"sample{s}"] = (extra[2 + s]["text"], inference.probability(extra[2 + s]))
        return {"id": case["id"], "texts": texts, "probs": probs, "weakest": k, "candidates": cand}

    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    tasks = {(seed, c["id"]): one(c, *roles) for seed, roles in SEEDS.items() for c in cases}
    results = stepsolve.drive(tasks, runner, Ledger(args.output / "generations.jsonl"))
    write_json(args.output / "reread.json", {seed: [results[(seed, c["id"])] for c in cases] for seed in SEEDS})
    write_json(args.output / "manifest.json", {
        "inputs": sha256(args.inputs), "adapters": {"t17": sha256(args.t17), "t2": sha256(args.t2),
                                                    "task_specific": sha256(args.task_specific)},
        "k": K, "code": sha256(Path(__file__)), "seconds": time.perf_counter() - start})


def answer(case, texts):
    graph, _ = inference.parse_units(case, texts, True)
    if graph.error or not inference.structural_check(graph):
        return None
    try:
        return u.execute(graph)[0]
    except Exception:  # a malformed value the calculator cannot use counts as no answer
        return None


def norm_line(text):
    return " ".join((text or "").split())


def score(args):
    cases = {c["id"]: c for c in read_json(args.inputs) if c["task"] == "calculator"}
    refs = read_json(args.references)
    data = read_json(args.run / "reread.json")
    report = {}
    for seed, rows in data.items():
        items = []
        for r in rows:
            case, ref = cases[r["id"]], refs[r["id"]]
            k = r["weakest"]
            right = lambda texts: metrics.correct("calculator", answer(case, texts), ref["answer"])
            swap = lambda text: r["texts"][:k] + [text] + r["texts"][k + 1:]
            c = r["candidates"]
            samples = [norm_line(c[f"sample{s}"][0]) for s in range(K)]
            majority, votes = Counter(samples).most_common(1)[0]
            gold = ref["units"][k]
            gold_line = u.parameter_target(case["units"][k]["name"], gold) if gold is not None else None
            items.append({"id": r["id"], "group": ref["group"], "p0": r["probs"][k] or 0.0,
                          "base": right(r["texts"]),
                          "cand": {name: {"right": right(swap(c[name][0])), "p": c[name][1] or 0.0}
                                   for name in ("peer", "task")},
                          "majority": {"right": right(swap(majority)), "agree": votes / K},
                          "oracle": right(swap(gold_line)) if gold_line else None})
        fit, assess = metrics.dev_split([dict(i, right=i["base"]) for i in items])
        fit_ids, assess_ids = {i["id"] for i in fit}, {i["id"] for i in assess}

        def policy(name, tau):
            def choose(i):
                if i["p0"] >= tau:
                    return i["base"]
                if name in ("peer", "task"):
                    c = i["cand"][name]
                    return c["right"] if c["p"] > i["p0"] else i["base"]
                if name == "peer-always":
                    return i["cand"]["peer"]["right"]
                if name == "majority":
                    return i["majority"]["right"] if i["majority"]["agree"] >= 0.75 else i["base"]
                if name == "best":
                    best = max(("base", i["p0"]), *((n, i["cand"][n]["p"]) for n in ("peer", "task")), key=lambda x: x[1])
                    return i["base"] if best[0] == "base" else i["cand"][best[0]]["right"]
            return choose

        def stats(choose, subset):
            rows_ = [i for i in items if i["id"] in subset]
            d = [int(choose(i)) - int(i["base"]) for i in rows_]
            return {"accuracy": float(np.mean([choose(i) for i in rows_])), "base": float(np.mean([i["base"] for i in rows_])),
                    "difference": float(np.mean(d)), "ci95": metrics.clustered_interval(rows_, d),
                    "repairs": d.count(1), "damages": d.count(-1)}
        grid = {f"{n}@{t}": stats(policy(n, t), fit_ids) for n in ("peer", "task", "majority", "best", "peer-always")
                for t in (0.5, 0.7, 0.9, 0.99, 1.01)}
        eligible = {k_: v for k_, v in grid.items() if v["repairs"] >= 2 * v["damages"] and v["repairs"] > 0}
        chosen = max(eligible, key=lambda k_: (eligible[k_]["accuracy"], -float(k_.split("@")[1]))) if eligible else None
        all_ids = {i["id"] for i in items}
        out = {"fit_grid": grid, "chosen_on_fit": chosen,
               "oracle_all": float(np.mean([i["oracle"] if i["oracle"] is not None else i["base"] for i in items])),
               "base_all": float(np.mean([i["base"] for i in items]))}
        if chosen:
            n, t = chosen.split("@")
            out["assessment"] = stats(policy(n, float(t)), assess_ids)
            out["all"] = stats(policy(n, float(t)), all_ids)
        out["every_rule_assessment"] = {k_: stats(policy(k_.split("@")[0], float(k_.split("@")[1])), assess_ids)
                                        for k_ in grid}
        report[seed] = out
    write_json(args.output, report)
    print(json.dumps({s: {k: v for k, v in r.items() if k in ("chosen_on_fit", "assessment", "all", "oracle_all",
                                                                 "base_all")} for s, r in report.items()}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    for name in ("inputs", "t17", "t2", "task-specific", "output"):
        g.add_argument(f"--{name}", type=Path, required=True)
    g.add_argument("--limit", type=int, help="first N questions only (smoke tests)")
    s = sub.add_parser("score")
    for name in ("run", "inputs", "references", "output"):
        s.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    generate(args) if args.command == "generate" else score(args)


if __name__ == "__main__":
    main()
