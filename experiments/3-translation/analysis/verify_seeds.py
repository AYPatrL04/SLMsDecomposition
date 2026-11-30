"""Plan Section 24 analysis: do V3 (H1) and V4 (H4) hold for translators trained with other seeds?

One study = one server (V100 cluster). For each training seed, the candidates are that seed's two CLUTRR translators'
greedy texts and seeded samples 1-4 on test3, with V0 and that seed's translator log-probabilities. Candidates, flags,
S x K x L and the solver are exactly those of verify_candidates.py (Sections 16 and 18).

Conditions: T08 and T4 (each translator's greedy text alone), C4 (pair, higher L), C10 (V3 on the pair), N4 (greedy +
4 samples per translator, open steps), N4u (every step); oracles O2, O4.
Tests per new seed (frozen in Section 24 before any seed-2 or seed-3 translator exists): H1-S C10 > C4 and
H4-S N4 > C10, McNemar on stories, Holm over the four tests (2 hypotheses x seeds 2 and 3). A hypothesis is robust to
the training seed if it holds (Holm p < 0.05, same direction) on both new seeds. Seed 17 (the X2-2 translators, from the
V6 test3 runs) is shown beside them; its tests were already reported in Section 21.

    python experiments/3-translation/analysis/verify_seeds.py --seed 17=RUN/out/test3 --seed 17=RUN2/out/test3 \
        --seed 2=SEED2/out/test3 --seed 3=SEED3/out/test3 --new 2 3 --output OUT.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
from slm_decomposition import xtasks  # noqa: E402

SAMPLES = ["g", "s1", "s2", "s3", "s4"]
POOLS = {"C4": ["g"], "C10": ["g"], "N4": SAMPLES, "N4u": SAMPLES}
ORACLES = {"O2": ["g"], "O4": SAMPLES}
TESTS = {"H1-S: C10 vs C4": ("C10", "C4"), "H4-S: N4 vs C10": ("N4", "C10")}


def alone(problems, size):
    solve = vc.solver("test3")
    out = []
    for p in problems:
        texts = [next(c for c in st["cands"] if c["src"] == "g" and c["size"] == size)["text"] for st in p["steps"]]
        got, _ = solve(texts, p["row"]["question"])
        out.append(got in (p["ref"]["answer"], xtasks.spell(p["ref"]["answer"])))
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", action="append", required=True, help="seed=folder holding test3 (repeatable)")
    parser.add_argument("--new", nargs="+", required=True, help="the seeds under test (Holm over these)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {}
    for seed, path in (x.split("=", 1) for x in args.seed):
        roots.setdefault(seed, []).append(Path(path))
    report = {}
    for seed, rs in roots.items():
        problems = vc.load(rs, "test3")
        missing = [s for s in SAMPLES if not any(c["src"] == s for st in problems[0]["steps"] for c in st["cands"])]
        if missing:
            raise SystemExit(f"seed {seed}: no candidates from {missing}")
        v0 = vc.read_v0(rs)
        res = vc.evaluate(problems, "test3", v0, POOLS, ORACLES)
        res["T08"] = {"correct": alone(problems, "0.8b")}
        res["T4"] = {"correct": alone(problems, "4b")}
        acc = {c: sum(d["correct"]) / len(d["correct"]) for c, d in res.items()}
        r = {"stats": vc.stats(problems), "accuracy": acc,
             "tests": {name: va.mcnemar(res[a]["correct"], res[b]["correct"]) for name, (a, b) in TESTS.items()},
             "secondary": {"N4u vs N4 (gate)": va.mcnemar(res["N4u"]["correct"], res["N4"]["correct"]),
                           "T08 vs T4": va.mcnemar(res["T08"]["correct"], res["T4"]["correct"])}}
        report[seed] = r
    keys = [(s, name) for s in args.new for name in TESTS]
    adjusted = holm([report[s]["tests"][name]["p"] for s, name in keys])
    verdict = {}
    for (s, name), p in zip(keys, adjusted):
        t = report[s]["tests"][name]
        t["p_holm"] = p
        t["holds"] = p < 0.05 and t["first_only"] > t["second_only"]
    for name in TESTS:
        verdict[name] = "robust to the training seed" if all(report[s]["tests"][name]["holds"] for s in args.new) else \
            "not robust: fails on seed(s) " + ", ".join(s for s in args.new if not report[s]["tests"][name]["holds"])
    report["verdict"] = verdict
    for seed in roots:
        r = report[seed]
        print(f"\n==== seed {seed}{' (new)' if seed in args.new else ''}: {r['stats']}")
        print("  accuracy: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r["accuracy"].items()))
        for name, t in {**r["tests"], **r["secondary"]}.items():
            print(f"  {name}: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}"
                  + (f", Holm {t['p_holm']:.3g}" if "p_holm" in t else ""))
    print("\n" + "\n".join(f"{k}: {v}" for k, v in verdict.items()))
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
