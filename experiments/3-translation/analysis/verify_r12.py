"""Plan Section 37 analysis (R1 and R2, pre-registered): answers with a checked derivation, and escalating before
abstaining, on CLUTRR.

Candidates, flags, S, K and L are read as in verify_candidates.py (Lb, when --cross folders are given, as in
verify_cross_test.py). Each step's choice is V3 (S x K x L after all code flags, K over the pool in use), as in
r0_ledger.py. Arms:
  C10          the greedy pair (agreeing pairs keep the 0.8B text)
  N4u/N8u/N16u greedy + samples 1..n of both translators on every step
  cascade      per step: the greedy pair (C10's choice); if the step is open (verify_candidates.py's gate) or its pair
               score is below t, the full pool (greedy + all samples of both translators, V3). t is the 5th percentile
               of the pair scores of dev's closed steps (chosen on dev, plan Section 37). A 4-sample middle rung
               (plan Section 32.5's first sketch) lost accuracy on dev and was dropped.
  general only, Lb   Lb after the parse check only, full pool (with --cross)
  rules first  the frozen hand-written rules when they answer, else the arm (hybrids; the rules' code is checked by hash)
A story's confidence is its lowest chosen step score (rules answers rank above every neural one).

R1 readouts, per neural arm (stories; the *path* is the set of sentences the solver's derivation used,
derivation.clutrr_path; a story the solver cannot answer has every sentence as its path):
  1 faithfulness   replace one chosen translation by the first pool candidate with different relations: share of
                   changes on the path that change the answer, and off the path that leave it unchanged
  2 pointing       wrong answers whose lowest-scoring path sentence is a wrong translation (top-1; top-2), against
                   chance = the share of wrong translations among the path's sentences
  3 one-fix        wrong answers that become right when only that sentence is replaced by its gold translation
  4 explanation    right answers whose path uses only right translations; path precision and recall against the
                   gold translations' path
  5 calibration    expected calibration error (10 equal-width bins) of V3, S, L and Lb as the chance a chosen node is right
  6 coverage       dev thresholds applied with the path minimum and with the all-sentence minimum; wrong answered
                   stories that have a below-threshold sentence off the path
Tests (Section 37; one-sided bootstrap lower bounds over stories, 10,000 replicates, Bonferroni within R1 and within R2,
so 97.5%):
  HR1  N8u: top-1 pointing minus chance >= 30 points (lower bound)
  HR2  N8u: one-fix repair among wrong answers >= 35% (lower bound)
  HR3  cascade vs N16u at full coverage: accuracy difference > -0.5 points (lower bound), and the cascade's
       translator generations <= 50% of N16u's
  HR4  the same with rules first: cascade-with-rules vs rules-then-N16u, accuracy difference > -0.5 points, and
       generations <= 50%
Every set other than test6 was used before; readouts on them are exploratory.

    python experiments/3-translation/analysis/verify_r12.py --dir test6=RUNS/r12-test6-08-g1-1/out/test6 ... \
        --dir dev=... --cross test6=RUNS/r12-test6-score-1/out/test6 --cross dev=... \
        --split test6 --samples 16 --output experiments/3-translation/results/verify_r12_test6.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_ledger as r0  # noqa: E402
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
import verify_cross_test as vt  # noqa: E402
import verify_hybrid as vh  # noqa: E402
from slm_decomposition import derivation, rulebased as rb, verify, xtasks  # noqa: E402

REPS = 10_000
LOWER = 2.5  # percentile: one-sided 97.5% lower bound (Bonferroni over two tests)


def prepare(roots, split, samples, cross=None):
    problems, v0 = vc.load(roots, split), vc.read_v0(roots)
    if cross:
        vt.add_lb(problems, cross)
    sizes = [n for n in (4, 8, 16) if n <= samples]
    pools = {"pair": ["g"], **{f"s{n}": ["g"] + [f"s{i}" for i in range(1, n + 1)] for n in sizes}}
    for p in problems:
        for st in p["steps"]:
            have = {c["src"] for c in st["cands"]}
            for name, srcs in pools.items():
                missing = [s for s in srcs if s not in have]
                if missing:
                    raise SystemExit(f"{split} {p['id']}: no candidates from {missing}")
                pool = [c for c in st["cands"] if c["src"] in srcs]
                texts = [c["text"] for c in pool]
                for c in pool:
                    c.setdefault("K", {})[name] = verify.completeness(c["text"], texts, st["premise"], v0)
    return problems, pools


def choose(step, pool_name, srcs, signals=("S", "K", "L"), task_flags=True):
    def score(c):
        x = 1.0
        for s in signals:
            x *= c["K"][pool_name] if s == "K" else c[s]
        return x
    if pool_name == "pair" and step["agree"]:
        return step["g08"], score(step["g08"])
    pool = [c for c in step["cands"] if c["src"] in srcs]
    passing = [c for c in pool if not (c["flags"] if task_flags else "format" in c["flags"])] or pool
    best = max(passing, key=lambda c: (score(c), c["src"] == "g", c["size"] == "0.8b"))
    return best, score(best)


def run_arm(problems, pools, arm, t=None):
    """Per story: chosen [(cand, score)], generations, rung reached per step."""
    top = max(pools, key=lambda k: 0 if k == "pair" else int(k[1:]))
    n_top = 0 if top == "pair" else int(top[1:])
    out = []
    for p in problems:
        chosen, gens, rungs = [], 0, []
        for st in p["steps"]:
            if arm == "cascade":
                c, s = choose(st, "pair", pools["pair"])
                rung, g = 0, 2
                if st["open"] or s < t:
                    c, s = choose(st, top, pools[top])
                    rung, g = 1, 2 + 2 * n_top
            elif arm == "general only, Lb":
                (c, s), g, rung = choose(st, top, pools[top], ("Lb",), False), 2 + 2 * n_top, None
            else:
                name = "pair" if arm == "C10" else f"s{arm[1:-1]}"
                (c, s), rung = choose(st, name, pools[name]), None
                g = 2 if name == "pair" else 2 + 2 * int(name[1:])
            chosen.append((c, s))
            gens += g
            rungs.append(rung)
        out.append({"chosen": chosen, "gens": gens, "rungs": rungs})
    return out


def is_right(got, p):
    return got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"]))


def gold_texts(p):
    _, gold = xtasks.clutrr_gold(p["row"]["document"], p["ref"])
    return ["\n".join(g) or "None" for g in gold]


def stories(problems, arm_rows):
    rows = []
    for p, a in zip(problems, arm_rows):
        texts = [c["text"] for c, _ in a["chosen"]]
        scores = [s for _, s in a["chosen"]]
        got, status, path = derivation.clutrr_path(texts, p["row"]["question"])
        on = path or list(range(len(texts)))
        rows.append({"correct": is_right(got, p), "conf": min(scores, default=1.0),
                     "conf_path": min((scores[j] for j in on), default=1.0), "path": path, "on": on,
                     "texts": texts, "scores": scores, "ok": [c["right"] for c, _ in a["chosen"]], "gens": a["gens"]})
    return rows


def lower(values, fn=np.mean, seed=0):
    values = np.asarray(values, float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(REPS, len(values)))
    return float(np.percentile(fn(values[idx], axis=1), LOWER))


def r1(problems, rows, pools, arm_rows, t95_all, t95_path):
    wrong = [(p, r) for p, r in zip(problems, rows) if not r["correct"]]
    top1, top2, chance, fix = [], [], [], []
    for p, r in wrong:
        order = sorted(r["on"], key=lambda j: (r["scores"][j], j))
        top1.append(not r["ok"][order[0]])
        top2.append(any(not r["ok"][j] for j in order[:2]))
        chance.append(sum(not r["ok"][j] for j in r["on"]) / len(r["on"]))
        texts = list(r["texts"])
        texts[order[0]] = gold_texts(p)[order[0]]
        fix.append(is_right(xtasks.clutrr_solve(texts, p["row"]["question"])[0], p))
    diff = np.array(top1, float) - np.array(chance, float)
    out = {"wrong": len(wrong), "top1": float(np.mean(top1)) if wrong else None, "top2": float(np.mean(top2)) if wrong else None,
           "chance": float(np.mean(chance)) if wrong else None, "pointing_minus_chance": float(diff.mean()) if wrong else None,
           "pointing_minus_chance_lower": lower(diff), "one_fix": float(np.mean(fix)) if wrong else None,
           "one_fix_lower": lower(np.array(fix, float))}
    # 1 faithfulness by intervention
    top = max(pools, key=lambda k: 0 if k == "pair" else int(k[1:]))
    on_changed, off_kept = [], []
    for p, r in zip(problems, rows):
        if not r["path"]:
            continue
        got0 = derivation.clutrr_path(r["texts"], p["row"]["question"])[0]
        for j, st in enumerate(p["steps"]):
            mine = xtasks.read_relations(r["texts"][j])
            alt = next((c for c in st["cands"] if c["src"] in pools[top] and (rel := xtasks.read_relations(c["text"])) is not None
                        and set(rel) != set(mine or [])), None)
            if alt is None:
                continue
            texts = list(r["texts"])
            texts[j] = alt["text"]
            changed = xtasks.clutrr_solve(texts, p["row"]["question"])[0] != got0
            (on_changed if j in r["path"] else off_kept).append(changed if j in r["path"] else not changed)
    out["faithfulness"] = {"on_path_changes": len(on_changed), "on_path_answer_changed": float(np.mean(on_changed)) if on_changed else None,
                           "off_path_changes": len(off_kept), "off_path_answer_kept": float(np.mean(off_kept)) if off_kept else None}
    # 4 explanation correctness
    right = [(p, r) for p, r in zip(problems, rows) if r["correct"]]
    clean, prec, rec = [], [], []
    for p, r in right:
        clean.append(all(r["ok"][j] for j in r["on"]))
        gpath = set(derivation.clutrr_path(gold_texts(p), p["row"]["question"])[2])
        mine = set(r["path"])
        if gpath and mine:
            prec.append(len(mine & gpath) / len(mine))
            rec.append(len(mine & gpath) / len(gpath))
    out["explanation"] = {"right": len(right), "path_all_right": float(np.mean(clean)) if clean else None,
                          "path_precision": float(np.mean(prec)) if prec else None, "path_recall": float(np.mean(rec)) if rec else None}
    # 5 calibration of the chosen nodes
    nodes = [(c, s) for a in arm_rows for c, s in a["chosen"]]
    ok = np.array([c["right"] for c, _ in nodes], float)
    out["calibration_ece"] = {name: ece(np.array([f(c, s) for c, s in nodes], float), ok) for name, f in
                              (("V3", lambda c, s: s), ("S", lambda c, s: c["S"]), ("L", lambda c, s: c["L"]),
                               ("Lb", lambda c, s: c.get("Lb", np.nan)))}
    # 6 coverage: path minimum vs all-sentence minimum at the dev 95%-accuracy thresholds
    cov = {}
    for name, key, t in (("all sentences", "conf", t95_all), ("path", "conf_path", t95_path)):
        if t is None:
            cov[name] = None
            continue
        ans = [r for r in rows if r[key] >= t]
        cov[name] = {"threshold": t, "coverage": len(ans) / len(rows),
                     "accuracy": sum(r["correct"] for r in ans) / len(ans) if ans else None}
    if t95_path is not None:
        passed_wrong = [r for r in rows if r["conf_path"] >= t95_path and not r["correct"]]
        cov["wrong answered with a below-threshold sentence off the path"] = sum(
            any(r["scores"][j] < t95_path for j in range(len(r["scores"])) if j not in r["path"]) for r in passed_wrong)
        cov["wrong answered (path minimum)"] = len(passed_wrong)
    out["coverage"] = cov
    return out


def ece(conf, ok, bins=10):
    keep = ~np.isnan(conf)
    if not keep.any():
        return None
    conf, ok = np.clip(conf[keep], 0, 1), ok[keep]
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[idx == b].mean() - ok[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def rules(problems):
    vh.check_frozen()
    genders = rb.gazetteer()
    got = [xtasks.clutrr_solve(rb.clutrr_story(p["row"], genders), p["row"]["question"])[0] for p in problems]
    return np.array([is_right(g, p) for g, p in zip(got, problems)], float), np.array([g is not None for g in got])


def operating(dev_rows, test_rows, key="conf"):
    dc, dk = np.array([r["correct"] for r in dev_rows], float), np.array([r[key] for r in dev_rows])
    tc, tk = np.array([r["correct"] for r in test_rows], float), np.array([r[key] for r in test_rows])
    t70, t95 = r0.threshold_coverage(dk), r0.threshold_accuracy(dc, dk)
    return {"accuracy": float(tc.mean()), "aurc": r0.aurc(tc, tk), "at70": r0.at(tc, tk, t70), "at95": r0.at(tc, tk, t95),
            "t70": float(t70), "t95": None if t95 is None else float(t95)}, t95


def hybrid(rows, rule_ok, answered):
    out = []
    for r, ok, a in zip(rows, rule_ok, answered):
        out.append(dict(r, correct=bool(ok), conf=2.0, conf_path=2.0, gens=0) if a else r)
    return out


def analyse(test, dev, samples):
    (tp, tpools), (dp, dpools) = test, dev
    full = f"N{samples}u"
    arms = ["C10", "N4u"] + (["N8u"] if samples >= 8 else []) + ([full] if samples > 8 else [])
    dev_rows = {a: stories(dp, run_arm(dp, dpools, a)) for a in arms}
    closed = sorted(choose(st, "pair", dpools["pair"])[1] for p in dp for st in p["steps"] if not st["open"])
    t = closed[int(0.05 * (len(closed) - 1))]
    dev_rows["cascade"] = stories(dp, run_arm(dp, dpools, "cascade", t))
    has_lb = all("Lb" in c for p in tp[:1] for st in p["steps"] for c in st["cands"]) and \
        all("Lb" in c for p in dp[:1] for st in p["steps"] for c in st["cands"])
    names = arms + ["cascade"] + (["general only, Lb"] if has_lb else [])
    if has_lb:
        dev_rows["general only, Lb"] = stories(dp, run_arm(dp, dpools, "general only, Lb"))
    test_arm = {a: run_arm(tp, tpools, a, t) for a in names}
    test_rows = {a: stories(tp, test_arm[a]) for a in names}
    d_ok, d_ans = rules(dp)
    t_ok, t_ans = rules(tp)
    report = {"stories": len(tp), "escalation_threshold_t": t, "rules_answered": float(t_ans.mean()),
              "rules_accuracy_when_answering": float(t_ok[t_ans].mean()), "arms": {}}
    for a in names:
        op, t95 = operating(dev_rows[a], test_rows[a])
        opp, t95p = operating(dev_rows[a], test_rows[a], "conf_path")
        hy, _ = operating(hybrid(dev_rows[a], d_ok, d_ans), hybrid(test_rows[a], t_ok, t_ans))
        report["arms"][a] = {"neural": op, "path_minimum": opp, "rules_first": hy,
                             "generations_per_story": float(np.mean([r["gens"] for r in test_rows[a]])),
                             "generations_rules_first": float(np.mean([0 if an else r["gens"] for r, an in zip(test_rows[a], t_ans)]))}
        if a != "C10":
            report["arms"][a]["r1"] = r1(tp, test_rows[a], tpools, test_arm[a], t95, t95p)
    rungs = [x for r in test_arm["cascade"] for x in r["rungs"]]
    report["cascade_rungs"] = {"pair": rungs.count(0) / len(rungs), "full pool": rungs.count(1) / len(rungs)}
    # tests
    c = np.array([r["correct"] for r in test_rows["cascade"]], float)
    f = np.array([r["correct"] for r in test_rows[full]], float)
    hc = np.where(t_ans, t_ok, c)
    hf = np.where(t_ans, t_ok, f)
    gc, gf = report["arms"]["cascade"]["generations_per_story"], report["arms"][full]["generations_per_story"]
    hgc, hgf = report["arms"]["cascade"]["generations_rules_first"], report["arms"][full]["generations_rules_first"]
    r1p = report["arms"]["N8u"]["r1"] if "N8u" in report["arms"] else None
    tests = {}
    if r1p:
        tests["HR1: N8u pointing minus chance >= 30 points"] = {
            "value": r1p["pointing_minus_chance"], "lower": r1p["pointing_minus_chance_lower"],
            "holds": r1p["pointing_minus_chance_lower"] is not None and r1p["pointing_minus_chance_lower"] >= 0.30}
        tests["HR2: N8u one-fix repair >= 35%"] = {"value": r1p["one_fix"], "lower": r1p["one_fix_lower"],
                                                   "holds": r1p["one_fix_lower"] is not None and r1p["one_fix_lower"] >= 0.35}
    for name, (x, y, gx, gy) in {f"HR3: cascade vs {full}": (c, f, gc, gf),
                                 f"HR4: rules first, cascade vs {full}": (hc, hf, hgc, hgf)}.items():
        lo = lower(x - y)
        tests[name] = {"difference": float((x - y).mean()), "lower": lo, "generation_ratio": gx / gy,
                       "mcnemar": va.mcnemar([bool(v) for v in x], [bool(v) for v in y]),
                       "holds": lo > -0.005 and gx / gy <= 0.5}
    report["tests"] = tests
    return report


def show(r):
    print(f"==== {r['split']}: {r['stories']} stories; t = {r['escalation_threshold_t']:.4f}; rules answer "
          f"{r['rules_answered'] * 100:.1f}% at {r['rules_accuracy_when_answering'] * 100:.1f}%")
    f = lambda d: "none" if d is None or d["accuracy"] is None else f"{d['coverage'] * 100:.0f}%/{d['accuracy'] * 100:.1f}"  # noqa: E731
    for a, x in r["arms"].items():
        n, h = x["neural"], x["rules_first"]
        print(f"  {a:17s} acc {n['accuracy'] * 100:.1f} AURC {n['aurc']:.3f} @70 {f(n['at70'])} @95 {f(n['at95'])} | path-min @95 "
              f"{f(x['path_minimum']['at95'])} | rules first {h['accuracy'] * 100:.1f} @95 {f(h['at95'])} | gens/story "
              f"{x['generations_per_story']:.1f} ({x['generations_rules_first']:.1f} rules first)")
        if "r1" in x:
            q = x["r1"]
            fa = q["faithfulness"]
            print(f"      R1: {q['wrong']} wrong; top-1 {q['top1'] * 100:.0f}% top-2 {q['top2'] * 100:.0f}% chance {q['chance'] * 100:.0f}% "
                  f"(diff lower {q['pointing_minus_chance_lower'] * 100:.1f}); one-fix {q['one_fix'] * 100:.0f}% (lower "
                  f"{q['one_fix_lower'] * 100:.1f}); faithful on-path {fa['on_path_answer_changed']:.3f} ({fa['on_path_changes']}), "
                  f"off-path kept {fa['off_path_answer_kept']} ({fa['off_path_changes']}); explanation {q['explanation']}; "
                  f"ECE {q['calibration_ece']}; coverage {q['coverage']}")
    print(f"  cascade rungs: {r['cascade_rungs']}")
    for name, t in r["tests"].items():
        print(f"  {name}: {t}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", action="append", required=True, help="split=folder (repeatable)")
    parser.add_argument("--cross", action="append", default=[], help="split=folder with both-translator scores")
    parser.add_argument("--dev", default="dev")
    parser.add_argument("--split", required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots, cross = {}, {}
    for s, p in (x.split("=", 1) for x in args.dir):
        roots.setdefault(s, []).append(Path(p))
    for s, p in (x.split("=", 1) for x in args.cross):
        cross.setdefault(s, []).append(Path(p))
    dev = prepare(roots[args.dev], args.dev, args.samples, cross.get(args.dev))
    test = prepare(roots[args.split], args.split, args.samples, cross.get(args.split))
    report = dict(split=args.split, samples=args.samples, **analyse(test, dev, args.samples))
    show(report)
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
