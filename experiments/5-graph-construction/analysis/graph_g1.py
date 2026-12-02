"""Plan Section 40.1, G1: does the neural half of the review (probabilities of fixed texts, never a model's own
review) catch the graph's value errors that the code checks miss?

Reads T1a's translations, the G1 candidates (make_g1.py) and the scores from the V100 jobs (g1-a3-*, g1-icl-4b-*),
and reports, per translator (0.8B primary; 2B and 4B secondary), pooled over the F1 and F2 dev panels:
- sentence AUROC of each signal for "this on-path comparison sentence is wrong", and for direction errors alone;
- passages ranked by their weakest on-path sentence: AURC and accuracy at 50% and 80% coverage, against random,
  by the signal alone and after the code checks (K1-K4 flagged passages ranked last);
- pointing: how often a wrong passage's weakest on-path sentence is a wrong one, against chance;
- repair rules r1-r3: replace on-path sentences where the scorers prefer a direction flip, rebuild and solve.
"On the paths" uses the graph built from the translation and the translated question (no gold).

    python experiments/5-graph-construction/analysis/graph_g1.py --scores runs/v100 \
        --output experiments/5-graph-construction/results/graph_g1.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_g0 as g0  # noqa: E402
import make_g1 as mk  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402
from slm_decomposition.fuzzy import error_type, normalize, read_translation, segment, solve_translation  # noqa: E402
from slm_decomposition.source_check import query  # noqa: E402

SIZES = ("0.8b", "2b", "4b")
SCORERS = ("a3-0.8b", "a3-2b", "a3-4b", "icl-4b")
SIGNALS = ("P_own", "P_other", "P_icl", "M_own", "M_other", "M_icl", "M_min", "Agree")
RULES = ("r1", "r2", "r3")


def load_scores(root):
    scores = {s: {} for s in SCORERS}
    for path in sorted(Path(root).glob("g1-*/out/scores/*.json")):
        if path.name.startswith(("receipt", "._")):
            continue
        label = next(s for s in SCORERS if path.stem.endswith(s))
        scores[label].update(read_json(path))
    return scores


def auroc(values, positive):
    """AUROC: P(a random positive (right) scores higher than a random negative (wrong)); ties count one half."""
    values, positive = np.asarray(values, float), np.asarray(positive, bool)
    pos, neg = values[positive], values[~positive]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="stable")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rank_pos = ranks[:len(pos)].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def risk_curve(confidence, error):
    """Expected errors among the k most confident, k = 1..n, ties in random order."""
    confidence, error = np.asarray(confidence, float), np.asarray(error, float)
    out, done, wrong = [], 0, 0.0
    for value in sorted(set(confidence), reverse=True):
        group = error[confidence == value]
        for m in range(1, len(group) + 1):
            out.append((wrong + m * group.mean()) / (done + m))
        done, wrong = done + len(group), wrong + group.sum()
    return np.array(out)


def ranking(confidence, error):
    curve = risk_curve(confidence, error)
    n = len(curve)
    at = lambda share: float(1 - curve[max(0, int(round(share * n)) - 1)])  # noqa: E731
    return {"aurc": float(curve.mean()), "random": float(np.mean(error)), "acc_at_50": at(0.5), "acc_at_80": at(0.8)}


def on_path_sentences(per_sentence, question):
    """Sentences with a comparison between consecutive people on the built paths to the two queried people;
    None if the paths cannot be built."""
    asked = query({"question": question})
    if asked is None:
        return None
    unit, left, right, _ = asked
    facts = [f for fs in per_sentence if fs for f in fs]
    graph, anchors = g0.adjacency(facts, unit)
    pairs = set()
    for person in (left, right):
        got = g0.path_to(graph, anchors, person)
        if got is None:
            return None
        pairs |= {frozenset(p) for p in zip(got[0], got[0][1:])}
    return {i for i, fs in enumerate(per_sentence) if fs and any(
        f.other and f.unit == unit and frozenset((f.subject, f.other)) in pairs for f in fs)}


def sentence_signals(size, pid, i, texts, scores):
    """Signals for translator `size`'s translation of sentence i (higher = more confident), or None."""
    got = mk.candidates(texts[size])
    if got is None:
        return None
    text, flips = got
    k = mk.key(pid, i, text)
    flip_keys = [mk.key(pid, i, f) for f in flips]
    if any(k not in scores[s] or any(f not in scores[s] for f in flip_keys) for s in SCORERS):
        return "missing"
    own, others = f"a3-{size}", [f"a3-{s}" for s in SIZES if s != size]
    margin = {s: scores[s][k] - max(scores[s][f] for f in flip_keys) for s in SCORERS}
    facts = {s: read_translation(t) for s, t in texts.items()}
    agree = all(facts[s] is not None for s in SIZES) and \
        len({frozenset(Counter(map(normalize, facts[s])).items()) for s in SIZES}) == 1
    return {
        "P_own": scores[own][k], "P_other": float(np.mean([scores[s][k] for s in others])), "P_icl": scores["icl-4b"][k],
        "M_own": margin[own], "M_other": float(np.mean([margin[s] for s in others])), "M_icl": margin["icl-4b"],
        "M_min": min(margin.values()), "Agree": float(agree),
        "_margin": margin, "_flips": flips, "_flip_scores": {s: [scores[s][f] for f in flip_keys] for s in SCORERS},
        "_others": others,
    }


def repaired_text(rule, sig):
    m, fs = sig["_margin"], sig["_flip_scores"]
    if rule == "r1":
        fire, by = m["icl-4b"] < 0, ["icl-4b"]
    elif rule == "r2":
        fire, by = all(m[s] < 0 for s in sig["_others"]), sig["_others"]
    else:
        fire, by = sum(v < 0 for v in m.values()) >= 3, list(SCORERS)
    if not fire:
        return None
    best = int(np.argmax([sum(fs[s][j] for s in by) for j in range(len(sig["_flips"]))]))
    return sig["_flips"][best]


def analyse(size, panels, args, scores):
    sentences, passages, missing = [], [], 0
    for panel in panels:
        depth, tier, _ = panel.split("-")
        refs = read_json(args.data / f"{panel}.references.json.gz")
        outs = {s: {o["id"]: o["T0"] for o in read_json(args.runs / s / f"{depth.lower()}-{tier.lower()}" / "outputs.json")}
                for s in SIZES}
        for public in read_json(args.data / f"{panel}.inputs.json.gz"):
            pid, ref, out = public["id"], refs[public["id"]], outs[size][public["id"]]
            per_sentence = [read_translation(t) for t in out["sentences"]]
            row = g0.passage(public, ref, out)
            on = on_path_sentences(per_sentence, out["question"])
            sigs = {}
            for i in range(len(out["sentences"])):
                sig = sentence_signals(size, pid, i, {s: outs[s][pid]["sentences"][i] for s in SIZES}, scores)
                if sig == "missing":
                    missing += 1
                elif sig is not None:
                    sigs[i] = sig
            focus = [i for i in sigs if on is None or i in on]
            wrong = {i for i, s in enumerate(ref["sentences"]) if error_type(out["sentences"][i], s["gold"]) != "correct"}
            for i in focus:
                label = error_type(out["sentences"][i], ref["sentences"][i]["gold"])
                sentences.append({"wrong": label != "correct", "direction": label == "direction",
                                  **{k: sigs[i][k] for k in SIGNALS}})
            passage = {"right": row["answer_right"], "flagged": row["flagged"], "focus": len(focus),
                       "weakest_wrong": {}, "chance": len(wrong & set(focus)) / len(focus) if focus else None}
            for k in SIGNALS:
                passage[k] = min((sigs[i][k] for i in focus), default=1e9)  # no scored sentence: most confident
                if focus:  # ties: the share of wrong sentences among the tied weakest
                    low = min(sigs[i][k] for i in focus)
                    tied = [i for i in focus if sigs[i][k] == low]
                    passage["weakest_wrong"][k] = sum(i in wrong for i in tied) / len(tied)
            for rule in RULES:
                texts = list(out["sentences"])
                for i in focus:
                    new = repaired_text(rule, sigs[i])
                    if new is not None:
                        texts[i] = new
                statements = [line for t in texts for line in mk.lines_of(t) if line.casefold().rstrip(".") != "none"]
                passage[rule] = solve_translation(statements, out["question"]) == ref["answer"]
            passages.append(passage)
    result = {"passages": len(passages), "sentences": len(sentences), "missing_scores": missing,
              "answer_right": float(np.mean([p["right"] for p in passages])),
              "sentence_auroc_wrong": {}, "sentence_auroc_direction": {}, "ranking": {}, "ranking_after_code_checks": {},
              "pointing": {}, "repair": {}}
    good = [s for s in sentences if not s["wrong"]]
    for k in SIGNALS:
        result["sentence_auroc_wrong"][k] = auroc([s[k] for s in sentences], [not s["wrong"] for s in sentences])
        flips = [s for s in sentences if s["direction"]]
        result["sentence_auroc_direction"][k] = auroc([s[k] for s in good + flips], [True] * len(good) + [False] * len(flips))
        err = [not p["right"] for p in passages]
        result["ranking"][k] = ranking([p[k] for p in passages], err)
        shifted = [p[k] - (1e12 if p["flagged"] else 0) for p in passages]
        result["ranking_after_code_checks"][k] = ranking(shifted, err)
        wrong_p = [p for p in passages if not p["right"] and k in p["weakest_wrong"] and p["chance"]]
        result["pointing"][k] = {"n": len(wrong_p), "hit": float(np.mean([p["weakest_wrong"][k] for p in wrong_p])) if wrong_p else None,
                                 "chance": float(np.mean([p["chance"] for p in wrong_p])) if wrong_p else None}
    for rule in RULES:
        before, after = [p["right"] for p in passages], [p[rule] for p in passages]
        result["repair"][rule] = {"right_before": sum(before), "right_after": sum(after),
                                  "repaired": sum(a and not b for a, b in zip(after, before)),
                                  "damaged": sum(b and not a for a, b in zip(after, before))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/a6000/t1a-sweep-1/out"))
    parser.add_argument("--data", type=Path, default=Path("data/phase2"))
    parser.add_argument("--scores", type=Path, default=Path("runs/v100"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scores = load_scores(args.scores)
    print("scores loaded: " + ", ".join(f"{s} {len(v)}" for s, v in scores.items()))
    result = {}
    for size in SIZES:
        for name, panels in (("all", mk.PANELS), ("F1", [p for p in mk.PANELS if "-F1-" in p]),
                             ("F2", [p for p in mk.PANELS if "-F2-" in p])):
            r = analyse(size, panels, args, scores)
            result[f"{size} {name}"] = r
            print(f"\n== translator {size}, {name}: {r['passages']} passages ({r['answer_right'] * 100:.1f}% right), "
                  f"{r['sentences']} on-path comparison sentences, missing scores {r['missing_scores']}")
            for k in SIGNALS:
                a, d, rk, rc, pt = (r["sentence_auroc_wrong"][k], r["sentence_auroc_direction"][k], r["ranking"][k],
                                    r["ranking_after_code_checks"][k], r["pointing"][k])
                fmt = lambda x: "  -  " if x is None else f"{x:.3f}"  # noqa: E731
                print(f"  {k:8s} AUROC wrong {fmt(a)} dir {fmt(d)} | AURC {rk['aurc']:.3f} (random {rk['random']:.3f}) "
                      f"acc@50 {rk['acc_at_50'] * 100:5.1f} acc@80 {rk['acc_at_80'] * 100:5.1f} | after checks AURC "
                      f"{rc['aurc']:.3f} | pointing {fmt(pt['hit'])} (chance {fmt(pt['chance'])}, n {pt['n']})")
            for rule, v in r["repair"].items():
                print(f"  repair {rule}: right {v['right_before']} -> {v['right_after']} (repaired {v['repaired']}, damaged {v['damaged']})")
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
