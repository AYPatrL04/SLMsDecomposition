"""Rebuild the paired estimates, uncertainty intervals and fixed-answer ranking analysis."""
import argparse
import csv
from fractions import Fraction
import hashlib
import lzma
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("cases.tsv.xz")
DIGEST = "a83222382b3fad46e3e6eeca291eadc2e1e322205eb17c689bb3b492c3d4850d"
TASKS = {"quantity": "MathGAP", "kinship": "CLUTRR"}


def read(path):
    data = lzma.decompress(path.read_bytes())
    archived = hashlib.sha256(data).hexdigest() == DIGEST
    if path.resolve() == DATA.resolve() and not archived:
        raise ValueError("Bundled measurements differ from the archived table")
    rows = list(csv.DictReader(data.decode("ascii").splitlines(), delimiter="\t"))
    cols = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        if key.endswith(("_random", "_chance")):
            values = [0. if v == "-" else float(Fraction(v)) for v in values]
        elif key not in ("panel", "task", "stratum"):
            values = [0 if v == "-" else int(v) for v in values]
        cols[key] = np.array(values)
    x = np.rec.fromarrays(list(cols.values()), names=list(cols))
    assert len(x) == 7560
    for t, n, d, size, devsize in [("quantity", 1280, 72, 4, 3), ("kinship", 1800, 48, 1, 1)]:
        schema = None
        for p, s in [("dev", 17), ("e10", 17), ("e10", 2), ("quantity", 3)]:
            if s == 3 and t != "quantity":
                continue
            z = x[(x.panel == p) & (x.task == t) & (x.seed == s)]
            assert np.array_equal(z.case, np.arange(d if p == "dev" else n))
            assert np.all(np.bincount(z.group) == (devsize if p == "dev" else size))
            if p != "dev":
                signature = z[["group", "case", "stratum", "reworded"]]
                if schema is not None:
                    assert np.array_equal(schema, signature)
                schema = signature
    assert np.array_equal(x.a_state[x.seed == 3], x.b_state[x.seed == 3])
    return x, archived


def interval(x, value, mask=None, equal_seeds=False):
    """Resample all original groups jointly, including groups with no shared failure."""
    use = np.ones(len(x), bool) if mask is None else mask
    if not use.any():
        return np.full(3, np.nan)
    _, ix = np.unique(x.group, return_inverse=True)
    seeds = [x.seed == s for s in (17, 2)] if equal_seeds else [np.ones(len(x), bool)]
    z = np.stack([np.bincount(ix, weights=use * seed * v) for seed in seeds
                  for v in (value, 1)], axis=-1)
    rng = np.random.default_rng(46)
    samples = np.vstack([z[rng.integers(len(z), size=(100, len(z)))].sum(axis=1) for _ in range(20)])
    valid = samples[(samples[:, 1::2] > 0).all(axis=1)]
    def estimate(a):
        return (a[..., ::2] / a[..., 1::2]).mean(axis=-1)
    limits = np.quantile(estimate(valid), [.025, .975]) if len(valid) >= 1950 else [np.nan]*2
    return 100 * np.array([estimate(z.sum(axis=0)), *limits])


def contrast(x, what="accuracy", equal=False):
    if what == "accuracy":
        return interval(x, (x.a_state == 2).astype(int) - (x.b_state == 2))
    diff = ((x.a_picked == 2).astype(int) - (x.b_picked == 2) if what == "hit"
            else x.a_restored - x.b_restored)
    return interval(x, diff, (x.a_state != 2) & (x.b_state != 2), equal)


def ranking(x, arm):
    state, rank, ptr, chance = [x[arm+"_"+k] for k in ("state", "rank", "pointer", "chance")]
    # Dense ranks preserve all ties. Rank zero includes every refusal and missing score.
    count = np.bincount(rank)
    wrong = np.bincount(rank, weights=state != 2)
    risk = np.repeat((wrong / count.clip(min=1))[::-1], count[::-1]).cumsum()
    auc = ((count-wrong)[1:] * (wrong[1:].cumsum()-wrong[1:]/2)).sum()
    denominator = wrong[1:].sum() * (count-wrong)[1:].sum()
    return dict(correct=int(sum(state == 2)), curve=risk/np.arange(1, len(x)+1), aurc=(risk/np.arange(1, len(x)+1)).mean(),
                auroc=auc/denominator if denominator else np.nan, half=risk[len(x)//2-1],
                eligible=int(sum(ptr > 0)), hits=int(sum(ptr == 2)),
                chance=chance[ptr > 0].mean() if ptr.any() else np.nan)


def ci(arr):
    return f"{arr[0]:+.2f} [{arr[1]:+.2f}, {arr[2]:+.2f}]" if np.isfinite(arr).all() else "—"


def render(data, archived, out):
    from plots import figures
    lines = ["# Sentence and whole-passage translation with a shared executor", "",
             "Qwen3.5-0.8B · MathGAP and CLUTRR · E10 reconstruction", "",
             "Each method translates a problem into indexed relations for the same parser and deterministic executor. "
             "One generates a unit at a time with up to three preceding sentences. The other generates all lines together. "
             "We count refusals as errors. The E10 questions and earlier summaries were already known.", ""]
    def table(title, columns, rows):
        lines.extend(["## "+title, "", "| "+columns+" |", "|"+"---|"*(columns.count("|")+1)])
        lines.extend("| "+" | ".join(map(str, row))+" |" for row in rows)
        lines.append("")

    main, per, strata, shared, edits, coverage, scores, points, effects, diagnostics = ([] for _ in range(10))
    cross = []
    for task, label in TASKS.items():
        x = data[(data.task == task) & (data.panel == "e10")]
        a, b = x.a_state == 2, x.b_state == 2
        main.append([label, len(x)//2, f"{a.mean():.2%}", f"{b.mean():.2%}", ci(contrast(x))])
        coverage.append([label, sum(a & ~b), sum(~a & b), sum(x.b_state == 0)-sum(x.a_state == 0),
                         sum(x.b_state == 1)-sum(x.a_state == 1)])
        effects.append([contrast(x, k) for k in ("accuracy","hit","recovery")])
        for level in ("D8","D16","D32","short","medium","long"):
            z = x[x.stratum == level]
            if len(z):
                strata.append([label, level, len(z)//2, f"{(z.a_state==2).mean():.2%}",
                               f"{(z.b_state==2).mean():.2%}", ci(contrast(z))])
        for panel, seed in (("dev",17),("e10",17),("e10",2)):
            z = data[(data.panel == panel) & (data.task == task) & (data.seed == seed)]
            u, v = z.a_state == 2, z.b_state == 2
            name = f"{panel.upper()} / {seed} / {label}"
            delta = contrast(z)
            per.append([name, f"{u.sum()}/{len(z)}", f"{v.sum()}/{len(z)}", sum(u & ~v), sum(v & ~u), ci(delta)])
            points.append((name, 100*u.mean(), 100*v.mean()))
            for key, method in (("a", "Sentence"), ("b", "Whole")):
                ranked = ranking(z, key)
                fail = z[z[key+"_state"] != 2]
                diagnostics.append([name, method, sum(fail[key+"_state"] == 0), len(fail),
                                    f"{ranked['aurc']:.4f}", f"{ranked['hits']}/{ranked['eligible']}" if ranked["eligible"] else "—",
                                    sum(fail[key+"_picked"] == 2), f"{fail[key+'_random'].sum():.1f}", sum(fail[key+"_restored"])])
        z = x[~a & ~b]
        for k, title in (("a","Sentence"),("b","Whole")):
            shared.append([label, title, len(z), sum(z[k+"_picked"] == 2), f"{z[k+'_random'].sum():.1f}",
                           sum(z[k+"_bad"] == 1), sum(z[k+"_bad"] >= 2), sum(z[k+"_restored"])])
        edits.append([label, ci(contrast(x, "hit")), ci(contrast(x, "recovery")), ci(contrast(x, "recovery", True))])

    table("Answer accuracy", "Task | Questions | Sentence | Whole | Difference in pp [95% CI]", main)
    lines += ["Differences are sentence minus whole. Both seeds receive equal weight for each question. "
              "We resample 320 MathGAP worlds or 1,800 CLUTRR stories with all associated observations together "
              "(2,000 paired bootstrap draws, seed 46). Intervals condition on the fitted models.", ""]
    if archived:
        lines += ["The local differences of +15.47 and +26.81 percentage points compare with +16.1 and +17.4 in the original Table 11. "
                  "Both directions reproduced. The CLUTRR whole model was weaker here. On seed 17 alone it refused 647 stories "
                  "with missing chains, compared with 518 in the archived run.", ""]
    lines += ["![Paired differences for three outcomes](findings.svg)", ""]
    table("Where the answer difference comes from", "Task | Only sentence correct | Only whole correct | Net fewer refusals | Net fewer wrong answers given", coverage)
    lines += ["Counts are seed–question pairs. The last two columns are differences of marginal counts. "
              "Their sum equals the first column of wins minus losses.", ""]
    table("Depth and story length", "Task | Stratum | Questions | Sentence | Whole | Difference in pp [95% CI]", strata)
    lines += ["MathGAP depth counts updates per operand. CLUTRR groups follow sentence-count terciles with ties kept together. "
              "The systems differ in input scope, output length, task mix and training exposure. These contrasts cannot isolate an attention mechanism.", ""]
    table("Per-seed comparisons", "Panel / seed / task | Sentence | Whole | Sentence only | Whole only | Difference in pp [95% CI]", per)
    lines += ["The 120 previously used development questions are a pipeline check. Only E10 contributes to the main comparison.",
              "", "![Accuracy and paired differences by seed](comparison.svg)", ""]
    table("Diagnostics on each system’s own failures",
          "Panel / seed / task | Method | Refusals | Failures | AURC | Pointer hits / eligible | Line hits | Random lines | Restored", diagnostics)
    lines += ["The pointer prioritizes failed structural checks. A dash means no eligible pointer. The line-only procedure "
              "always looks for a scorable translated unit. These denominators and the failure sets of the two methods differ.", ""]
    table("Inspection on common failures", "Task | Method | Both failed | Line hits | Random expectation | One bad unit | Multiple bad units | Answers restored", shared)
    lines += ["Each method nominates the lowest-confidence scorable translation on the answer path, or among all units on refusal. "
              "A missing suggestion counts as a miss. Random inspection samples uniformly within the same scope. We count incorrect "
              "units across the full translation. The recovery diagnostic replaces only the nominated line with its reference translation "
              "and runs the executor again. This requires a supplied correct edit.", ""]
    table("Effects on common failures, percentage points [95% CI]", "Task | Hit difference | Recovery per event | Recovery, equal seeds", edits)
    lines += ["The planned comparison weights shared seed–question failures equally. The last column averages the two seed-specific differences "
              "for comparison with the paper. The hit comparison and error multiplicity analysis are exploratory.", ""]
    if archived:
        lines += ["The whole translator found more erroneous lines in both tasks. In MathGAP, a supplied correction restored more answers "
                  "for the sentence system. Its failures more often contained just one incorrect unit. Multiple errors can make it easier to "
                  "find a fault while making one change insufficient. This pattern is descriptive. The CLUTRR recovery interval includes zero.", ""]
    for label, flag in (("All",None),("Base",0),("Reworded",1)):
        for seed, arm, title in [(17,"a","17 own"),(2,"a","2 own"),(3,"a","3 own"),(3,"b","3 cross")]:
            x = data[(data.seed == seed) & (data.task == "quantity") & (data.panel != "dev")]
            if flag is not None:
                x = x[x.reworded == flag]
            r = ranking(x, arm)
            if seed == 3 and flag is None:
                cross.append(r)
            scores.append([label,title,f"{r['correct']}/{len(x)}",f"{r['aurc']:.4f}",f"{r['auroc']:.4f}",
                           f"{r['hits']}/{r['eligible']}",f"{r['chance']:.1%}",f"{r['hits']}/{len(x)-r['correct']}",
                           f"{r['half']:.1f}/{len(x)//2}"])
    table("MathGAP ranking and localization", "Text | Signal | Correct | AURC | AUROC | Hits / eligible | Chance | Hits / failures | Errors at half coverage", scores)
    lines += ["AURC is the area under the risk–coverage curve (lower is better). AUROC ranks answered cases. Refusals rank last, "
              "with fractional errors for tied scores. Eligible failures contain a labelled error and a pointer to a labelled element. "
              "The pointer prioritizes failed structural checks. Its random baseline covers all labelled events, unlike the line-only diagnostic above.", "",
              "Cross scoring takes the geometric mean of length-normalized probabilities from the seed-3 producer and the seed-2 adapter "
              "on exactly the same seed-3 translations. The retained sets can differ at half coverage. Base and reworded rows use "
              "the E10 frame assignments. This is separate from the earlier 640-item development comparison.", "",
              "![Fixed-answer risk and pointer coverage](ranking.svg)", ""]
    if archived:
        lines += ["Seed 3 was a relatively weak producer. Cross scoring reduced errors among the 640 retained answers from 63 to 2 "
                  "and improved pointer hits from 181 to 311 of 317 eligible failures. Both rankings started with the same 895 correct answers. "
                  "These results measure selective answering and diagnosis on a single producer.", "",
                  "## Execution record", "",
                  "The local RTX 5080 run used BF16, SDPA and greedy decoding. The five-task sentence models used 10,000 updates. "
                  "Whole models used the original two-task 4,000-step schedule stopped at the published development choices "
                  "(seed 17 at 1,000 and seed 2 at 2,000). No E10 checkpoint selection was performed.", "",
                  "The archived run reused the seed-17 sentence adapter, development generations and one E10 request. "
                  "It added 23,000 updates, 118,903 generation requests including development (2 capped), and 55,028 scoring sequences. "
                  "It consumed 22,857,270 new prompt tokens and generated 3,570,344 tokens. Generation took 8,217 seconds and peer scoring "
                  "327 seconds, excluding training and other overhead. A fresh run without historical caches incurs different costs.", ""]
    out.mkdir(parents=True, exist_ok=True)
    figures(out, points, effects, [r[2] for r in shared[::2]], cross)
    (out/"RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    render(*read(args.data), args.output)
