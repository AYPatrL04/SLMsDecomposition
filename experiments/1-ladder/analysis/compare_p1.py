"""Compare the P1 retrained-A0 panel run with the archived study aggregates.

Run from the repository root after fetching P1:
    python experiments/1-ladder/analysis/compare_p1.py [runs/a6000/p1-environment-1/out/panel]

It recomputes per-question costs from P1's outputs.json with the study scorer's own rules,
checks that their sums match P1's scores.json, and prints the Markdown tables used in
P1_ARCHIVED_COMPARISON.md. The archived run kept only per-arm totals (experiments/0-original-study/results/mathgap.json),
so averages over correctly answered questions exist for P1 only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from slm_decomposition.common import load_config, read_json  # noqa: E402
from slm_decomposition.prompts import answer  # noqa: E402
from slm_decomposition.score import score_children  # noqa: E402

ARMS = [
    ("frozen_direct", "Frozen Direct"), ("direct", "Trained Direct"), ("review", "Whole Review"),
    ("flat_full", "Flat Full"), ("compact", "Nested Compact"), ("full", "Nested Full"),
    ("review_no_check", "Review without checker feedback"),
    ("full_no_check", "Nested Full without checker feedback"),
    ("cert_review", "Whole Review + certification"), ("cert_compact", "Nested Compact + certification"),
    ("cert_full", "Nested Full + certification"),
]


def per_question(run):
    cfg = load_config("configs/study.yaml")["evaluation"]
    rows = read_json(run / "outputs.json")
    cases = read_json("data/inputs.json.gz")[:len(rows)]
    keys = read_json("data/references.json.gz")
    arms = cfg["arms"]
    costs = dict(arms, cert_full=arms["full"], cert_compact=arms["compact"], cert_review=arms["review"])
    per = {name: [] for name, _ in ARMS}
    for case, row in zip(cases, rows):
        key = keys[case["id"]]
        native = {arm: answer(row[arm]["text"]) for arm in arms}
        _, _, external, _ = score_children(case, row, key, native)
        for name, pred in (native | external).items():
            if name in per:
                calls = [row[s] for s in costs[name]]
                per[name].append({
                    "correct": pred == key["answer"],
                    "input": sum(c["input_tokens"] for c in calls),
                    "output": sum(c["output_tokens"] for c in calls),
                    "seconds": sum(c["amortized_seconds"] for c in calls),
                })
    scores = read_json(run / "scores.json")["arms"]
    for name, items in per.items():
        s = scores[name]
        assert sum(i["correct"] for i in items) == s["correct"], name
        assert sum(i["input"] for i in items) == s["input_tokens"], name
        assert sum(i["output"] for i in items) == s["output_tokens"], name
        assert abs(sum(i["seconds"] for i in items) - s["batch_seconds"]) < 1e-6, name
    return per


def mean(items, field):
    return sum(i[field] for i in items) / len(items)


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/a6000/p1-environment-1/out/panel")
    per = per_question(run)
    archived = json.loads(Path("experiments/0-original-study/results/mathgap.json").read_text())["core_panel"]["groups"]["all"]["arms"]

    print("### Accuracy\n")
    print("| Arm | Archived | P1 | Change (questions) | Change (points) |")
    print("|---|---:|---:|---:|---:|")
    for name, label in ARMS:
        a, items = archived[name], per[name]
        n = len(items)
        p = sum(i["correct"] for i in items)
        print(f"| {label} | {a['correct']:,} ({100 * a['correct'] / a['n']:.1f}%) | {p:,} ({100 * p / n:.1f}%) "
              f"| {p - a['correct']:+d} | {100 * (p - a['correct']) / n:+.1f} |")

    print("\n### Average tokens per question, all questions\n")
    print("| Arm | Archived input | P1 input | Archived output | P1 output | Archived total | P1 total |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, label in ARMS:
        a, items = archived[name], per[name]
        ai, ao = a["input_tokens"] / a["n"], a["output_tokens"] / a["n"]
        pi, po = mean(items, "input"), mean(items, "output")
        print(f"| {label} | {ai:,.1f} | {pi:,.1f} | {ao:,.1f} | {po:,.1f} | {ai + ao:,.1f} | {pi + po:,.1f} |")

    print("\n### Average tokens per correctly answered question (P1 only)\n")
    print("| Arm | Correct | Input | Output | Total | Total, all questions | Difference |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, label in ARMS:
        items = per[name]
        good = [i for i in items if i["correct"]]
        gt = mean(good, "input") + mean(good, "output")
        at = mean(items, "input") + mean(items, "output")
        print(f"| {label} | {len(good):,} | {mean(good, 'input'):,.1f} | {mean(good, 'output'):,.1f} "
              f"| {gt:,.1f} | {at:,.1f} | {gt - at:+.1f} |")

    print("\n### Average generation seconds per question\n")
    print("| Arm | Archived, all | P1, all | P1 / archived | P1, correct only | P1 time on correct questions (s) |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, label in ARMS:
        a, items = archived[name], per[name]
        good = [i for i in items if i["correct"]]
        asec, psec = a["gpu_seconds"] / a["n"], mean(items, "seconds")
        print(f"| {label} | {asec:.2f} | {psec:.2f} | {psec / asec:.2f}x | {mean(good, 'seconds'):.2f} "
              f"| {sum(i['seconds'] for i in good):,.0f} |")


if __name__ == "__main__":
    main()
