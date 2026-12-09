"""MuSiQue routing replay: answer with the 0.8B pipeline, and send its least confident questions to the frozen 4B
(teammate review, December 5, item 2.3; CPU only, from saved outputs; development only).

Saved runs, all on the V100 cluster:
  pipeline  E1's chosen arm (greedy; U1's decomposer, seed-17 reader), `e1-cross-dev-2/out/arms/{fit,assessment}/greedy`
  4B, 512   frozen 4B CoT, same run and questions, `e1-cross-dev-2/out/frozen/{fit,assessment}/4b`
  4B, 2,048 frozen 4B CoT with 2,048 tokens, `e4-frozen-4b-cot-merged` (same 500 questions)
  4B, 8,192 the same with its cut-off answers rerun at 8,192 tokens, `e4-frozen-4b-cot8k-spliced` (added December 6,
            after the rule was fixed; the rule is unchanged)

Rule, fixed before reading the assessment half:
  - Router score: the pipeline's final-hop probability ("final"; E10's restated multi-hop gate score), which costs
    nothing beyond generation. Questions with no answer from the pipeline are always sent to the 4B.
  - A question is sent to the 4B when its score is below tau; tau is chosen on the fit half as the smallest value
    whose cascade accuracy on the fit half reaches the 4B's own fit-half accuracy ("match 4B"), and separately the
    tau that maximizes fit-half accuracy ("best").
  - Compute per question: the pipeline's generation batch time on every question, plus the 4B's batch time on the
    questions sent to it (both measured on the V100; the cross-scoring passes are not needed for "final").
  - Reported on the assessment half: accuracy, share sent, compute against the 4B alone, the paired difference
    against the 4B alone (group bootstrap), and the same share sent at random (expected accuracy) as the baseline.
  - Secondary: the full curve over the share sent, for "final" and "cross" (cross charged its scoring passes).

Added December 6, 10:50 pm (teammate review): the same rule with E1-d-CoT as the small model (the 0.8B trained on
E1's questions to write the gold hops, `e1-cot-lines-1/out/{fit,assessment}`, the selected checkpoint's outputs),
scored by its whole output ("sequence") or its last line ("final"), and the paired difference between the two
cascades at each 4B budget and operating point.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/musique_deferral.py \
        --output experiments/10-unified/results/musique_deferral.json
"""
import argparse
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as metrics
from slm_decomposition.common import write_json

E1 = Path("runs/v100/e1-cross-dev-2/out")
BIG = {"4b2048": Path("runs/v100/e4-frozen-4b-cot-merged"), "4b8192": Path("runs/v100/e4-frozen-4b-cot8k-spliced")}
U1_PANELS = Path("runs/v100/u1-v100-eval-1/out/panels")
COT = Path("runs/v100/e1-cot-lines-1/out")
SMALL = {"pipeline": (lambda half: E1 / "arms" / half / "greedy", ("final", "cross")),
         "E1-d-CoT": (lambda half: COT / half, ("sequence", "final"))}


def load(half, bigs, small="pipeline"):
    inp, ref = E1 / "panels" / half / "inputs.json.gz", E1 / "panels" / half / "references.json.gz"
    _, pipe = metrics.load_run(SMALL[small][0](half), inp, ref)
    _, small4b = metrics.load_run(E1 / "frozen" / half / "4b", inp, ref)
    s4 = {r["id"]: r for r in small4b}
    rows = []
    for r in pipe:
        scored = {m: metrics.score_of(r, m) if r["answered"] and m in r["scores"] else None
                  for m in ("final", "cross", "sequence")}
        rows.append({"id": r["id"], "group": r["group"], "pipe_right": r["right"], **scored,
                     "pipe_seconds": r["cost"].get("batch_seconds_share", 0.0),
                     "cross_seconds": r["cost"].get("cross_batch_seconds_share", 0.0),
                     "4b512_right": s4[r["id"]]["right"], "4b512_seconds": s4[r["id"]]["cost"]["batch_seconds_share"],
                     **{f"{k}_{f}": v for k, by in bigs.items()
                        for f, v in (("right", by[r["id"]]["right"]), ("seconds", by[r["id"]]["cost"]["batch_seconds_share"]))}})
    return rows


def cascade(rows, score, tau, big):
    """Per-question right/seconds when questions with score < tau (or no score) go to the 4B."""
    sent = [r[score] is None or r[score] < tau for r in rows]
    right = [r[f"{big}_right"] if s else r["pipe_right"] for r, s in zip(rows, sent)]
    extra = "cross_seconds" if score == "cross" else None
    seconds = [r["pipe_seconds"] + (r[extra] if extra else 0.0) + (r[f"{big}_seconds"] if s else 0.0)
               for r, s in zip(rows, sent)]
    return np.array(right, float), np.array(seconds), np.array(sent)


def taus(rows, score):
    values = sorted({r[score] for r in rows if r[score] is not None})
    return [-1.0] + values + [2.0]


def choose(rows, score, big):
    target = np.mean([r[f"{big}_right"] for r in rows])
    grid = taus(rows, score)
    acc = [cascade(rows, score, t, big)[0].mean() for t in grid]
    match = next((t for t, a in zip(grid, acc) if a >= target), grid[-1])
    best = grid[int(np.argmax(acc))]
    return {"match 4B": match, "best": best}


def summary(rows, score, tau, big, replications=5000, seed=17):
    right, seconds, sent = cascade(rows, score, tau, big)
    alone = np.array([r[f"{big}_right"] for r in rows], float)
    pipe = np.array([r["pipe_right"] for r in rows], float)
    share = float(sent.mean())
    groups = sorted({r["group"] for r in rows})
    gid = np.array([groups.index(r["group"]) for r in rows])
    rng = np.random.default_rng(seed)
    diff = right - alone
    draws = []
    for _ in range(replications):
        w = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[gid]
        draws.append(float(np.dot(w, diff) / w.sum()))
    random_share = (1 - share) * pipe.mean() + share * alone.mean()
    return {"tau": tau, "accuracy": float(right.mean()), "sent_to_4b": share,
            "seconds_per_question": float(seconds.mean()),
            "seconds_4b_alone": float(np.mean([r[f"{big}_seconds"] for r in rows])),
            "minus_4b_alone": float(diff.mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "random_routing_same_share": float(random_share), "pipeline_alone": float(pipe.mean()),
            "4b_alone": float(alone.mean())}


def paired(a_rows, a_score, a_tau, b_rows, b_score, b_tau, big, replications=5000, seed=17):
    """Cascade A minus cascade B on the same questions (group bootstrap)."""
    if [r["id"] for r in a_rows] != [r["id"] for r in b_rows]:
        raise ValueError("cascades are not on the same questions")
    ra, sa, _ = cascade(a_rows, a_score, a_tau, big)
    rb, sb, _ = cascade(b_rows, b_score, b_tau, big)
    groups = sorted({r["group"] for r in a_rows})
    gid = np.array([groups.index(r["group"]) for r in a_rows])
    rng = np.random.default_rng(seed)
    diff = ra - rb
    draws = [float(np.dot(w, diff) / w.sum()) for w in
             (np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[gid]
              for _ in range(replications))]
    return {"difference": float(diff.mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "only_first": int(((ra == 1) & (rb == 0)).sum()), "only_second": int(((ra == 0) & (rb == 1)).sum()),
            "seconds": [float(sa.mean()), float(sb.mean())]}


def curve(rows, score, big):
    out = []
    for share in np.linspace(0, 1, 11):
        ranked = sorted(rows, key=lambda r: -1 if r[score] is None else r[score])
        k = int(round(share * len(rows)))
        sent_ids = {r["id"] for r in ranked[:k]}
        right = [r[f"{big}_right"] if r["id"] in sent_ids else r["pipe_right"] for r in rows]
        seconds = [r["pipe_seconds"] + (r["cross_seconds"] if score == "cross" else 0)
                   + (r[f"{big}_seconds"] if r["id"] in sent_ids else 0) for r in rows]
        out.append({"share_sent": float(share), "accuracy": float(np.mean(right)), "seconds": float(np.mean(seconds))})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bigs = {}
    for key, path in BIG.items():
        _, big_rows = metrics.load_run(path, U1_PANELS / "inputs.json.gz", U1_PANELS / "references.json.gz")
        bigs[key] = {r["id"]: r for r in big_rows if r["task"] == "hops"}
    fit, test = load("fit", bigs), load("assessment", bigs)
    report = {"n": {"fit": len(fit), "assessment": len(test)}, "operating_points": {}, "curves": {}}
    for big in ("4b512", "4b2048", "4b8192"):
        for score in ("final", "cross"):
            chosen = choose(fit, score, big)
            report["operating_points"][f"{big} {score}"] = {name: summary(test, score, tau, big)
                                                            for name, tau in chosen.items()}
            report["curves"][f"{big} {score}"] = curve(test, score, big)
    cot_fit, cot_test = load("fit", bigs, "E1-d-CoT"), load("assessment", bigs, "E1-d-CoT")
    if [r["id"] for r in cot_test] != [r["id"] for r in test]:
        cot_test = sorted(cot_test, key=[r["id"] for r in test].index)
    report["E1-d-CoT"] = {"operating_points": {}, "curves": {}, "minus pipeline (final)": {}}
    for big in ("4b512", "4b2048", "4b8192"):
        pipe_chosen = choose(fit, "final", big)
        for score in ("sequence", "final"):
            chosen = choose(cot_fit, score, big)
            report["E1-d-CoT"]["operating_points"][f"{big} {score}"] = {name: summary(cot_test, score, tau, big)
                                                                        for name, tau in chosen.items()}
            report["E1-d-CoT"]["curves"][f"{big} {score}"] = curve(cot_test, score, big)
            report["E1-d-CoT"]["minus pipeline (final)"][f"{big} {score}"] = {
                name: paired(cot_test, score, chosen[name], test, "final", pipe_chosen[name], big) for name in chosen}
    write_json(args.output, report)

    for key, points in report["operating_points"].items():
        for name, p in points.items():
            print(f"{key:14s} {name:9s} tau {p['tau']:.4f} | acc {100 * p['accuracy']:.1f} (pipeline {100 * p['pipeline_alone']:.1f}, "
                  f"4B {100 * p['4b_alone']:.1f}, random same share {100 * p['random_routing_same_share']:.1f}) | sent "
                  f"{100 * p['sent_to_4b']:.0f}% | {p['seconds_per_question']:.2f} s vs 4B alone {p['seconds_4b_alone']:.2f} s | "
                  f"minus 4B {100 * p['minus_4b_alone']:+.1f} [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}]")
    for key, points in report["E1-d-CoT"]["operating_points"].items():
        for name, p in points.items():
            d = report["E1-d-CoT"]["minus pipeline (final)"][key][name]
            print(f"CoT {key:15s} {name:9s} | acc {100 * p['accuracy']:.1f} (alone {100 * p['pipeline_alone']:.1f}, 4B "
                  f"{100 * p['4b_alone']:.1f}) | sent {100 * p['sent_to_4b']:.0f}% | {p['seconds_per_question']:.2f} s | "
                  f"minus 4B {100 * p['minus_4b_alone']:+.1f} [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] | "
                  f"minus pipeline cascade {100 * d['difference']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
                  f" ({d['only_first']} vs {d['only_second']}; {d['seconds'][0]:.2f} vs {d['seconds'][1]:.2f} s)")
    for key in ("4b512 final", "4b2048 final", "4b8192 final"):
        print(key, " ".join(f"{int(100 * c['share_sent'])}%:{100 * c['accuracy']:.1f}/{c['seconds']:.1f}s"
                            for c in report["curves"][key]))


if __name__ == "__main__":
    main()
