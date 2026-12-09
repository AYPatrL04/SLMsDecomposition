"""2b: which line scores help rank answers? (NEXT_STEP_FEEDBACK_DRAFT.md 2b; FUTURE_EXPERIMENTS.md 2b)

On saved outputs, CPU only. The answers, refusals, ties and assessment groups stay fixed; only the score that ranks
the answers changes. Each score combines the per-element probabilities q(e) (the producing adapter's "own", or the
two-seed "cross") over one of two event sets:
  path   unified_eval.scored_path: the elements the answer was derived from, plus any element that failed code
         (ProofWriter's all-theory rule for code-produced "Unknown"); E10's set
  all    every scored element of the output (off-path translated lines included)
with one of five rules:
  min        min q                      E10's primary formal score (own, path)
  mean       mean q
  product    prod q                     ranks as the summed negative log-probability
  geomean    exp(mean log q)            the per-element average of log q
  tokens     exp(sum n_e log q / sum n_e) over translated lines, n_e = the line text's token count: the whole
             translation's length-normalised likelihood (each line's q is its mean token probability, so n_e log q
             is that line's total log-probability up to tokenisation of the saved text)
Every rule keeps the frozen zero rule: a score of 0 when an element of the set failed code (both sets contain every
failed element, so the rule is identical across sets). Refusals rank last; tied scores share their average error.

First the script reproduces E3's published own (path, min) AURC on the assessment halves (e3_final_version.json).
Then, per task and seed: AURC, AUROC among answered items, error count, risk at 20/50/80% coverage; paired AURC
difference of each variant minus E10's primary, two-seed mean, with e3_final_version.py's group bootstrap
(default_rng(17), 2,000 draws). Pointing is reported separately (the weakest element of each set, own and cross),
because only a minimum names an element.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e2b_scores.py --dev \\
        --output experiments/10-unified/results/e2b_scores_dev.json
    # E10 (descriptive, only after the primary scoring): --e10
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from slm_decomposition import unified_eval as U, unified_metrics as M
from slm_decomposition.common import read_json, write_json

TASKS = ("quantity", "kinship", "rules", "calculator", "hops")
SEEDS = (17, 2)
RULES = ("min", "mean", "product", "geomean", "tokens")
SETS = ("path", "all")
SIGNALS = ("own", "cross")
PRIMARY = "own_path_min"
COVERAGES = (0.2, 0.5, 0.8)
REPLICATIONS = 2000


def sources(mode):
    if mode == "e10":
        inputs, refs = Path("data/e10/panel/inputs.json.gz"), Path("runs/local/e10-keys/panel/references.json.gz")
        part = {"quantity": "qh", "hops": "qh", "kinship": "kc", "calculator": "kc", "rules": "rules"}
        return {(t, s): (Path(f"runs/v100/e10-1g-hybrid-s{s}-{part[t]}/out/hybrid/{t}"), inputs, refs)
                for t in TASKS for s in SEEDS}
    root = Path("runs/a6000/e3e5-e2d-a6000-1/out")
    inputs, refs = root / "panels/inputs.json.gz", root / "panels/references.json.gz"
    return {(t, s): (root / ("full" if s == 17 else "full-s2"), inputs, refs) for t in TASKS for s in SEEDS}


_TOKENIZER = None


def token_count(text):
    global _TOKENIZER
    if _TOKENIZER is None:
        import yaml
        from transformers import AutoTokenizer
        cfg = yaml.safe_load(Path("configs/unified-translator.yaml").read_text())["model"]
        _TOKENIZER = AutoTokenizer.from_pretrained(cfg["checkpoint"], revision=cfg["revision"], local_files_only=True)
    return max(1, len(_TOKENIZER.encode(text or "", add_special_tokens=False)))


def combine(events, signal, rule):
    if not events:
        return None
    if any(e["code"] is False for e in events):
        return 0.0
    if rule == "tokens":
        pairs = [(token_count(e.get("text")), e["signals"].get(signal)) for e in events
                 if e["boundary"] == "translation" and e["signals"].get(signal)]
        if not pairs:
            return None
        return math.exp(sum(n * math.log(q) for n, q in pairs) / sum(n for n, _ in pairs))
    qs = [e["signals"][signal] for e in events if e["signals"].get(signal) is not None]
    if not qs:
        return None
    if rule == "min":
        return min(qs)
    if rule == "mean":
        return float(np.mean(qs))
    if rule == "product":
        return float(np.prod(qs))
    return math.exp(float(np.mean([math.log(max(q, 1e-300)) for q in qs])))


def weakest(events, signal):
    scored = [e for e in events if e["signals"].get(signal) is not None]
    failed = next((e["id"] for e in events if e["code"] is False), None)
    return failed or (min(scored, key=lambda e: e["signals"][signal])["id"] if scored else None)


def load(source, task, assessment):
    folder, inputs, refs = source
    _, items = M.load_run(folder, inputs, refs, all_theory=True)
    items = [r for r in items if r["task"] == task]
    raw = {r["id"]: r for r in read_json(folder / "outputs.json") if r["task"] == task}
    for item in items:
        sets = {"path": item["events"], "all": [e for e in raw[item["id"]]["events"]]}
        for signal in SIGNALS:
            for name, events in sets.items():
                for rule in RULES:
                    item["scores"][f"{signal}_{name}_{rule}"] = (combine(events, signal, rule), None)
                item["scores"][f"{signal}_{name}_pointer"] = (None, weakest(events, signal))
    if assessment:
        _, items = M.dev_split(items)
    return items


def risk_at(rows, method, coverage):
    """Error rate among the top `coverage` share, ties broken at random in expectation, refusals last."""
    groups = defaultdict(list)
    for r in rows:
        s = M.score_of(r, method)
        groups[s if r["answered"] and s is not None else -1].append(not r["right"])
    target, n, errors = coverage * len(rows), 0, 0.0
    for _, group in sorted(groups.items(), reverse=True):
        take = min(len(group), target - n)
        if take <= 0:
            break
        errors += take * (sum(group) / len(group))
        n += take
    return errors / n if n else None


def task_report(by_seed, methods):
    out = {"per_seed": {}, "diff_vs_primary": {}}
    for s, rows in by_seed.items():
        answered = [r for r in rows if r["answered"]]
        out["per_seed"][f"seed{s}"] = {
            "n": len(rows), "errors": sum(not r["right"] for r in rows),
            "aurc": {m: M.aurc(rows, m) for m in methods},
            "auroc_answered": {m: M.auroc([(M.score_of(r, m), r["right"]) for r in answered
                                           if M.score_of(r, m) is not None]) for m in methods},
            "risk_at": {m: {str(c): risk_at(rows, m, c) for c in COVERAGES} for m in methods},
            "pointing": {f"{sig}_{name}": M.pointing(rows, f"{sig}_{name}_pointer")
                         for sig in SIGNALS for name in SETS}}
    groups = defaultdict(lambda: {s: [] for s in by_seed})
    for s, rows in by_seed.items():
        for r in rows:
            groups[r["group"]][s].append(r)
    keys = list(groups)
    rng = np.random.default_rng(17)
    boots = defaultdict(list)
    for _ in range(REPLICATIONS):
        pick = rng.integers(0, len(keys), len(keys))
        a = {s: {m: M.aurc([r for i in pick for r in groups[keys[i]][s]], m) for m in methods} for s in by_seed}
        for m in methods:
            boots[m].append(np.mean([a[s][m] - a[s][PRIMARY] for s in by_seed]))
    for m in methods:
        point = float(np.mean([out["per_seed"][f"seed{s}"]["aurc"][m] - out["per_seed"][f"seed{s}"]["aurc"][PRIMARY]
                               for s in by_seed]))
        out["diff_vs_primary"][m] = {"point": point, "ci95": list(map(float, np.percentile(boots[m], [2.5, 97.5])))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--e10", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.e10 and not Path("experiments/10-unified/results/e10_primary.json").exists():
        raise SystemExit("E10's primary scoring has not run; 2b reads E10's keys only afterwards")
    src = sources("e10" if args.e10 else "dev")
    methods = [f"{sig}_{name}_{rule}" for sig in SIGNALS for name in SETS for rule in RULES] + ["final"]
    report = {"mode": "e10 (descriptive, all items)" if args.e10 else "development (A6000 e3e5, assessment halves)",
              "primary": PRIMARY, "tasks": {}, "reproduction": {}}
    published = read_json(Path("experiments/10-unified/results/e3_final_version.json"))["tasks"] if args.dev else {}
    for task in TASKS:
        by_seed = {s: load(src[(task, s)], task, assessment=args.dev) for s in SEEDS}
        if args.dev:
            for s in SEEDS:
                mine, theirs = M.aurc(by_seed[s], PRIMARY), published[task]["aurc"][f"seed{s}"]["own"]
                report["reproduction"][f"{task}/seed{s}"] = {"published_own": theirs, "here": mine,
                                                             "equal": abs(mine - theirs) < 1e-12}
        report["tasks"][task] = task_report(by_seed, methods)
    write_json(args.output, report)
    if report["reproduction"]:
        bad = [k for k, v in report["reproduction"].items() if not v["equal"]]
        print("reproduces E3's published own AURC:", "all" if not bad else f"NOT for {bad}")
    for task, t in report["tasks"].items():
        print(f"== {task}")
        for m in methods:
            d = t["diff_vs_primary"][m]
            aurc = np.mean([t["per_seed"][f"seed{s}"]["aurc"][m] for s in SEEDS])
            flag = " *" if d["ci95"][1] < 0 else " +" if d["ci95"][0] > 0 else ""
            print(f"  {m:20s} AURC {aurc:.4f}  minus primary {d['point']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]{flag}")
        p = {k: (round(v['hit'] - v['chance'], 3) if v['hit'] is not None else None, v['eligible'])
             for k, v in t["per_seed"]["seed17"]["pointing"].items()}
        print(f"  pointing minus chance (seed 17, eligible): {p}")


if __name__ == "__main__":
    main()
