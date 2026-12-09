"""E1-d-CoT readout (December 6, development only, CPU, saved V100 outputs).

E1-d-CoT is the 0.8B whole-question model trained on E1-d's 19,938 MuSiQue questions with the gold hop trace before
the answer (`make_e1_cot.py`), its checkpoint chosen on the fit half (`e1-cot-selection-1`). On the 250 assessment
questions, paired with every saved V100 run on the same questions:

  E1's chosen pipeline   `e1-cross-dev-2/out/arms/assessment/greedy` (U1's decomposer, seed-17 E1 reader)
  first version          `e1-cross-dev-2/out/arms/assessment/u1`
  frozen 4B CoT, 512     `e1-cross-dev-2/out/frozen/assessment/4b`
  frozen 4B CoT, 8,192   `e4-frozen-4b-cot8k-spliced` (500 dev questions; the assessment half is taken)
  E1-d (direct)          `e1-whole-s17-selection/out/evaluation/assessment` when present

Also: answers in another surface form (`musique_surface.kind`); gate AUROC of the last line ("final") and the whole
output ("sequence"); the written trace against the gold hops (hop count, first wrong hop); and, when a run with
per-line log-probabilities is given (`--lines`, `e1-cot-lines-1`), whether the least probable hop line points at
the first wrong hop, against the pipeline's weakest read on the same questions.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e1_cot_readout.py \
        [--lines runs/v100/e1-cot-lines-1/out] --output experiments/10-unified/results/e1_cot_readout.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from musique_surface import kind  # noqa: E402
from slm_decomposition import unified_metrics as metrics  # noqa: E402
from slm_decomposition.common import read_json, write_json  # noqa: E402
from slm_decomposition.musique import normalize_answer as norm, read_answer  # noqa: E402

E1 = Path("runs/v100/e1-cross-dev-2/out")
COT = Path("runs/v100/e1-cot-selection-1/out/evaluation/assessment")
WHOLE = Path("runs/v100/e1-whole-s17-selection/out/evaluation/assessment")
SPLICED = Path("runs/v100/e4-frozen-4b-cot8k-spliced")
U1_PANELS = Path("runs/v100/u1-v100-eval-1/out/panels")
PANEL = E1 / "panels" / "assessment"


def load(folder, inputs=PANEL / "inputs.json.gz", refs=PANEL / "references.json.gz"):
    answers = {r["id"]: r["answer"] for r in read_json(folder / "outputs.json")}
    return {r["id"]: dict(r, answer_text=answers[r["id"]])
            for r in metrics.load_run(folder, inputs, refs)[1] if r["task"] == "hops"}


def texts(folder):
    """Each output's generation, joined on (input tokens, output tokens, answer); the join must be one to one."""
    gens = [json.loads(line) for line in (folder / "generations.jsonl").read_text().splitlines() if line.strip()]
    by = Counter((g["input_tokens"], g["output_tokens"], read_answer(g["text"]) or None) for g in gens)
    index = {(g["input_tokens"], g["output_tokens"], read_answer(g["text"]) or None): g for g in gens}
    out = {}
    for r in read_json(folder / "outputs.json"):
        key = (r["cost"]["input_tokens"], r["cost"]["output_tokens"], r["answer"])
        if by[key] != 1:
            raise ValueError(f"{r['id']}: generation join is not one to one")
        out[r["id"]] = index[key]
    return out


def paired(a, b, ids):
    rows = [a[i] for i in ids]
    delta = [int(a[i]["right"]) - int(b[i]["right"]) for i in ids]
    return {"difference": float(np.mean(delta)), "ci95": metrics.clustered_interval(rows, delta),
            "only_first": delta.count(1), "only_second": delta.count(-1)}


def hop_lines(text):
    return [line for line in text.split("\n") if line.strip() and not line.strip().startswith("Answer")]


def trace(text, hops):
    """Hop count, and the first hop whose gold answer does not appear in its written line (None if all appear)."""
    lines = hop_lines(text)
    if len(lines) != len(hops):
        return len(lines), "count"
    for k, (line, hop) in enumerate(zip(lines, hops)):
        answer = line.split("?", 1)[1] if "?" in line else line
        if norm(hop["answer"]) not in norm(answer) or not norm(hop["answer"]):
            return len(lines), k
    return len(lines), None


def hop_right(text, hop):
    return bool(norm(hop["answer"])) and norm(hop["answer"]) in norm(text or "")


def summarize(records):
    """records: (row, labels, values) for wrong answers with the gold hop count and at least one wrong hop.
    'any': the least probable hop is a wrong one (the paper's pointing); 'first': it is the first wrong hop.
    Each against picking a hop at random, with a paired 95% interval over questions."""
    if not records:
        return {"n": 0}
    rows = [r for r, _, _ in records]
    out = {"n": len(records)}
    for name, hit, chance in (
            ("any", lambda l, v: float(l[int(np.argmin(v))]), lambda l: sum(l) / len(l)),
            ("first", lambda l, v: float(int(np.argmin(v)) == l.index(True)), lambda l: 1 / len(l))):
        h = [hit(l, v) for _, l, v in records]
        c = [chance(l) for _, l, _ in records]
        out[name] = {"points": float(np.mean(h)), "chance": float(np.mean(c)),
                     "difference_ci95": metrics.clustered_interval(rows, [a - b for a, b in zip(h, c)])}
    return out


def pointing_cot(gens, refs, items):
    """E1-d-CoT: hop lines (the Answer line excluded) scored by their mean token log-probability."""
    records = []
    for i, item in items.items():
        hops = refs[i]["answer"]["hops"]
        scored = [(t, v) for t, v in gens[i].get("line_logprobs", []) if not t.startswith("Answer")]
        if item["right"] or len(scored) != len(hops):
            continue
        labels = [not hop_right(t.split("?", 1)[1] if "?" in t else t, h) for (t, _), h in zip(scored, hops)]
        if any(labels):
            records.append((item, labels, [v for _, v in scored]))
    return summarize(records)


def pointing_pipeline(items, refs, signal):
    """The pipeline's reading hops scored by `signal`, on the same population and labelling rule."""
    records = []
    for i, item in items.items():
        hops = refs[i]["answer"]["hops"]
        reads = [e for e in item["events"] if e.get("boundary") == "step" and e.get("op") == "read"]
        values = [e["signals"].get(signal) for e in reads]
        if item["right"] or len(reads) != len(hops) or any(v is None for v in values):
            continue
        labels = [not hop_right(e.get("value"), h) for e, h in zip(reads, hops)]
        if any(labels):
            records.append((item, labels, values))
    return summarize(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lines", type=Path, help="e1-cot-lines-1/out (per-line log-probabilities)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refs = read_json(PANEL / "references.json.gz")
    cot = load(COT)
    ids = sorted(cot)
    runs = {"E1's chosen pipeline": load(E1 / "arms" / "assessment" / "greedy"),
            "first version": load(E1 / "arms" / "assessment" / "u1"),
            "frozen 4B CoT, 512": load(E1 / "frozen" / "assessment" / "4b"),
            "frozen 4B CoT, 8,192": load(SPLICED, U1_PANELS / "inputs.json.gz", U1_PANELS / "references.json.gz")}
    if (WHOLE / "outputs.json").exists():
        runs["E1-d (direct)"] = load(WHOLE)
    report = {"n": len(ids), "E1-d-CoT": {
        "accuracy": float(np.mean([cot[i]["right"] for i in ids])),
        "ci95": metrics.clustered_interval([cot[i] for i in ids], [int(cot[i]["right"]) for i in ids]),
        "seconds_per_question": float(np.mean([cot[i]["cost"]["batch_seconds_share"] for i in ids])),
        "output_tokens": float(np.mean([cot[i]["cost"]["output_tokens"] for i in ids]))}}
    report["others"] = {}
    for name, rows in runs.items():
        missing = set(ids) - set(rows)
        if missing:
            raise ValueError(f"{name}: {len(missing)} assessment questions missing")
        report["others"][name] = {"accuracy": float(np.mean([rows[i]["right"] for i in ids])),
                                  "seconds_per_question": float(np.mean([rows[i]["cost"].get("batch_seconds_share", 0)
                                                                         for i in ids])),
                                  "E1-d-CoT minus this": paired(cot, rows, ids)}
    golds = {i: [refs[i]["answer"]["answer"], *refs[i]["answer"]["aliases"]] for i in ids}
    report["surface"] = {name: dict(Counter(kind(read_answer_of(rows[i]), golds[i]) for i in ids))
                         for name, rows in {"E1-d-CoT": cot, **runs}.items()}
    def gate(rows, m):
        """AUROC over answered questions, and AURC over all (unanswered rank last), on the same 250 questions."""
        sel = [rows[i] for i in ids]
        return {"auroc": metrics.auroc([(metrics.score_of(r, m), r["right"]) for r in sel
                                        if r["answered"] and metrics.score_of(r, m) is not None]),
                "aurc": metrics.aurc(sel, m)}
    report["gate"] = {"E1-d-CoT": {m: gate(cot, m) for m in ("final", "sequence")},
                      "E1's chosen pipeline": {m: gate(runs["E1's chosen pipeline"], m)
                                               for m in ("final", "cross") if m in
                                               runs["E1's chosen pipeline"][ids[0]]["scores"]},
                      "frozen 4B CoT, 512": {m: gate(runs["frozen 4B CoT, 512"], m) for m in ("final", "sequence")
                                             if m in runs["frozen 4B CoT, 512"][ids[0]]["scores"]}}
    gens = texts(COT)
    traces = {i: trace(gens[i]["text"], refs[i]["answer"]["hops"]) for i in ids}
    count_ok = [i for i in ids if traces[i][1] != "count"]
    report["trace"] = {
        "hop_count_matches": len(count_ok) / len(ids),
        "accuracy_when_count_matches": float(np.mean([cot[i]["right"] for i in count_ok])),
        "accuracy_when_count_differs": float(np.mean([cot[i]["right"] for i in ids if i not in count_ok])),
        "all_hops_right": sum(traces[i][1] is None for i in ids) / len(ids),
        "first_wrong_hop": dict(Counter(str(traces[i][1]) for i in ids))}
    if args.lines:
        lines_rows = load(args.lines / "assessment")
        lines_gens = texts(args.lines / "assessment")
        same = sum(lines_rows[i]["right"] == cot[i]["right"] and lines_gens[i]["text"] == gens[i]["text"] for i in ids)
        report["pointing"] = {"rerun_identical": same, "of": len(ids)}
        fit_panel = E1 / "panels" / "fit"
        fit_args = (fit_panel / "inputs.json.gz", fit_panel / "references.json.gz")
        halves = {"assessment": (refs, lines_rows, lines_gens, runs["E1's chosen pipeline"]),
                  "fit": (read_json(fit_args[1]), load(args.lines / "fit", *fit_args), texts(args.lines / "fit"),
                          load(E1 / "arms" / "fit" / "greedy", *fit_args))}
        both = {k: {**halves["assessment"][j], **halves["fit"][j]} if j else {**halves["assessment"][0], **halves["fit"][0]}
                for j, k in enumerate(("refs", "cot", "gens", "pipe"))}
        for name, (r, c, g, pipe) in {"assessment": halves["assessment"],
                                      "all 500": tuple(both[k] for k in ("refs", "cot", "gens", "pipe"))}.items():
            report["pointing"][name] = {"E1-d-CoT, least probable hop line": pointing_cot(g, r, c),
                                        **{f"E1's pipeline, weakest read ({s})": pointing_pipeline(pipe, r, s)
                                           for s in ("own", "cross")}}
    write_json(args.output, report)
    print(json.dumps(report, indent=1))


def read_answer_of(item):
    return item.get("answer_text")


if __name__ == "__main__":
    main()
