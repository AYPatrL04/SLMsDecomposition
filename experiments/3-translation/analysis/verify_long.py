"""Plan Sections 29 (L4) and 30 (PWL), exploratory: translators trained on their full planned schedule.

L4 (CLUTRR 4B, 660 updates; one run per training seed): dev accuracy (all stories, k >= 10) by checkpoint and the stop
chosen by the k >= 10 rule; on test3, T08, T4, C4, C10, N4, N4u and the oracles with the new 4B against the same seed's
earlier 4B (candidates, flags, S x K x L and the solver as in verify_seeds.py); McNemar new vs earlier for T4, C10, N4.
PWL (ProofWriter, 2,078 updates): dev accuracy by checkpoint, the chosen checkpoint, and test accuracy of each
translator alone against Section 22's (McNemar on questions).
PWS (Section 34, --seeds; seed 17 is the --pwl run): per seed and size, dev accuracy by checkpoint, the chosen checkpoint
and greedy test accuracy (questions, theories with every question right, sentences, unparsable); across seeds, each
size's spread and 4B vs 0.8B per seed (McNemar on questions).

    python experiments/3-translation/analysis/verify_long.py --l4 17=L4RUN/out --old 17=V6RUN/out/test3 ... \
        --pwl PWLRUN/out --pw-old P1RUN/out --seeds 2=PWS2/out --seeds 3=PWS3/out --output OUT.json
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
import verify_candidates as vc  # noqa: E402
import verify_seeds as vs  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402


def update_of(path, final="final"):
    m = re.search(r"checkpoint-(\d+)\.pt$", str(path))
    return int(m.group(1)) if m else final


def pw_test(path):
    s = read_json(path)
    items = s["items"]
    return {"questions": s["answers"]["all"]["accuracy"], "theories": sum(all(i["correct"].values()) for i in items) / len(items),
            "sentences": s["steps"]["all"]["accuracy"], "unparsable": sum(i["status"] != "ok" for i in items)}


def dev_curve(folder, prefix):
    out = {}
    for d in sorted(Path(folder).glob(f"{prefix}/dev-update-*"), key=lambda p: int(p.name.rsplit("-", 1)[1])):
        s = read_json(d / "scores.json")
        row = {"all": s["answers"]["all"]["accuracy"]}
        long = [i["correct"] for i in s["items"] if i["group"].startswith("k=") and int(i["group"][2:]) >= 10]
        if long:
            row["k>=10"] = sum(long) / len(long)
        out[d.name.rsplit("-", 1)[1]] = row
    return out


def test3(roots):
    problems = vc.load(roots, "test3")
    res = vc.evaluate(problems, "test3", vc.read_v0(roots), vs.POOLS, vs.ORACLES)
    res["T08"] = {"correct": vs.alone(problems, "0.8b")}
    res["T4"] = {"correct": vs.alone(problems, "4b")}
    return {c: d["correct"] for c, d in res.items()}


def questions(path):
    return {(i["id"], q): ok for i in read_json(path)["items"] for q, ok in i["correct"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--l4", action="append", default=[], help="seed=folder: an L4 run's out/ folder")
    parser.add_argument("--old", action="append", default=[], help="seed=folder holding that seed's earlier test3 (repeatable)")
    parser.add_argument("--pwl", type=Path, help="the PWL run's out/ folder")
    parser.add_argument("--pw-old", type=Path, help="Section 22's ProofWriter run out/ folder")
    parser.add_argument("--seeds", action="append", default=[], help="seed=folder: a PWS run's out/ folder (stop at 1,000)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = {}
    for seed, path in (x.split("=", 1) for x in args.old):
        old.setdefault(seed, []).append(Path(path))
    report = {}
    for seed, folder in (x.split("=", 1) for x in args.l4):
        folder = Path(folder)
        chosen = read_json(folder / "chosen" / "clutrr-4b.json")
        new, before = test3([folder / "test3"]), test3(old[seed])
        r = {"dev": dev_curve(folder, "clutrr-4b"), "chosen_update": update_of(chosen["chosen"]),
             "test3_new": {c: sum(v) / len(v) for c, v in new.items()},
             "test3_earlier": {c: sum(v) / len(v) for c, v in before.items()},
             "new_vs_earlier": {c: va.mcnemar(new[c], before[c]) for c in ("T4", "C10", "N4")}}
        report[f"L4 seed {seed}"] = r
        print(f"\n==== L4 seed {seed}: chosen update {r['chosen_update']}")
        print("  dev: " + "  ".join(f"{u}: {d['all'] * 100:.1f}/{d.get('k>=10', 0) * 100:.1f}" for u, d in r["dev"].items())
              + "  (all / k>=10)")
        for label in ("test3_earlier", "test3_new"):
            print(f"  {label}: " + "  ".join(f"{c} {v * 100:.1f}" for c, v in r[label].items()))
        for c, t in r["new_vs_earlier"].items():
            print(f"  {c} new vs earlier: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    if args.pwl:
        for size in ("0.8b", "4b"):
            chosen = read_json(args.pwl / "chosen" / f"pw-{size}.json")
            new = questions(args.pwl / "test" / "greedy" / size / "scores.json")
            before = questions(args.pw_old / "test" / "greedy" / size / "scores.json")
            keys = sorted(set(new) & set(before))
            r = {"dev": dev_curve(args.pwl, f"pw-{size}"), "chosen_update": update_of(chosen["chosen"]),
                 "test_new": sum(new[k] for k in keys) / len(keys), "test_earlier": sum(before[k] for k in keys) / len(keys),
                 "questions": len(keys), "new_vs_earlier": va.mcnemar([new[k] for k in keys], [before[k] for k in keys])}
            report[f"PWL {size}"] = r
            t = r["new_vs_earlier"]
            print(f"\n==== PWL {size}: chosen update {r['chosen_update']}")
            print("  dev: " + "  ".join(f"{u}: {d['all'] * 100:.1f}" for u, d in r["dev"].items()))
            print(f"  test: {r['test_earlier'] * 100:.1f} -> {r['test_new'] * 100:.1f} ({len(keys)} questions); "
                  f"{t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    if args.seeds:
        report["PWS"] = seeds_readout(([("17", args.pwl)] if args.pwl else []) + [(k, Path(v)) for k, v in (x.split("=", 1) for x in args.seeds)])
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nWrote {args.output}")


def seeds_readout(runs):
    out = {"seeds": {}}
    for seed, folder in runs:
        r = {}
        for size in ("0.8b", "4b"):
            chosen = read_json(folder / "chosen" / f"pw-{size}.json")
            r[size] = {"dev": {u: d["all"] for u, d in dev_curve(folder, f"pw-{size}").items()},
                       "chosen_update": update_of(chosen["chosen"], 1000 if seed != "17" else 2078),
                       "test": pw_test(folder / "test" / "greedy" / size / "scores.json")}
        q = {size: questions(folder / "test" / "greedy" / size / "scores.json") for size in ("0.8b", "4b")}
        keys = sorted(set(q["0.8b"]) & set(q["4b"]))
        r["4b_vs_0.8b"] = va.mcnemar([q["4b"][k] for k in keys], [q["0.8b"][k] for k in keys])
        out["seeds"][seed] = r
        print(f"\n==== PWS seed {seed}")
        for size in ("0.8b", "4b"):
            d = r[size]
            t = d["test"]
            print(f"  {size}: dev " + "  ".join(f"{u}: {a * 100:.1f}" for u, a in d["dev"].items())
                  + f"; chosen {d['chosen_update']}; test questions {t['questions'] * 100:.1f}, theories {t['theories'] * 100:.1f}, "
                  f"sentences {t['sentences'] * 100:.1f}, unparsable {t['unparsable']}")
        t = r["4b_vs_0.8b"]
        print(f"  4B vs 0.8B: {t['first_only']} vs {t['second_only']} discordant, p={t['p']:.3g}")
    out["spread"] = {}
    for size in ("0.8b", "4b"):
        acc = [r[size]["test"]["questions"] for r in out["seeds"].values()]
        out["spread"][size] = {"min": min(acc), "max": max(acc), "mean": sum(acc) / len(acc)}
    out["4b_better_every_seed"] = all(r["4b_vs_0.8b"]["first_only"] > r["4b_vs_0.8b"]["second_only"] and r["4b_vs_0.8b"]["p"] < 0.05
                                      for r in out["seeds"].values())
    print("\n  spread of test questions: " + "  ".join(
        f"{s} {d['min'] * 100:.1f}-{d['max'] * 100:.1f} (mean {d['mean'] * 100:.1f})" for s, d in out["spread"].items()))
    print(f"  4B significantly better on every seed: {out['4b_better_every_seed']}")
    return out


if __name__ == "__main__":
    main()
