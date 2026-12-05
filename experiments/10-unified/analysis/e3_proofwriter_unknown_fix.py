"""Dev comparison of zero-extra-compute scoring rules for ProofWriter code-produced 'Unknown' answers.

When ProofWriter's deterministic forward chainer finds no proof for a query, the lookup step has
no proof-tree premises (`lines: []`), so every sentence event has `on_path=False` and pipeline
signals return `None` (unless a sentence had a syntax error `code=False`).

This script compares candidate fallback rules on U2's ProofWriter outputs + E3's uncertainty pilot
on U2's group-disjoint 60/40 dev split without modifying PROTOCOL_FILES:
  - baseline: current `on_path` filter (unscored Unknowns ranked last as one block)
  - all_theory: every translation unit of the theory (exact dependency set of a negative fixpoint)
  - rules_only: only parsed rule lines of the theory (fallback to all if none parsed)
  - entity_and_rules: source sentences naming the queried entity plus rule sentences

    .venv/bin/python experiments/10-unified/analysis/e3_proofwriter_unknown_fix.py
"""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from slm_decomposition import unified as u, unified_metrics as M
from slm_decomposition.common import read_json
from slm_decomposition.unified_eval import ranked_score

U = Path("runs/v100/u2-v100-eval-1/out")
E3_SAMPLES = Path("runs/v100/e3-u1-rules-pilot-1/out/uncertainty/samples.json")
OUT = Path("experiments/10-unified/results/e3_proofwriter_unknown_fix.json")


def _has_rule_line(event):
    for line in (event.get("text") or "").splitlines():
        if line.strip() and u.parse_line(line).kind == "rule":
            return True
    return False


def path_baseline(case, row):
    return [e for e in row["events"] if e.get("on_path", True) or e["code"] is False]


def path_all_theory(case, row):
    path = path_baseline(case, row)
    if not any(e["boundary"] == "translation" for e in path):
        path = [e for e in row["events"] if e["boundary"] == "translation"] + path
    return path


def path_rules_only(case, row):
    path = path_baseline(case, row)
    if not any(e["boundary"] == "translation" for e in path):
        rel = [e for e in row["events"] if e["boundary"] == "translation" and _has_rule_line(e)]
        path = (rel or [e for e in row["events"] if e["boundary"] == "translation"]) + path
    return path


def path_entity_and_rules(case, row):
    path = path_baseline(case, row)
    if not any(e["boundary"] == "translation" for e in path):
        match = re.match(r"Is ([A-Za-z]+) ", case["question"])
        entity = match.group(1).casefold() if match else ""
        rel = []
        for e in row["events"]:
            if e["boundary"] == "translation" and "source" in e:
                src = case["units"][e["source"]]["source"].casefold()
                if (
                    (entity and re.search(rf"\b{re.escape(entity)}\b", src))
                    or _has_rule_line(e)
                    or re.search(r"\b(if|all|things|people|something|someone)\b", src)
                ):
                    rel.append(e)
        path = (rel or [e for e in row["events"] if e["boundary"] == "translation"]) + path
    return path


def evaluate(pw_results, cases, refs, samples, unscored_ids, path_fn):
    items = []
    for row in pw_results:
        case, ref = cases[row["id"]], refs[row["id"]]
        path = path_fn(case, row)
        scores = {m: ranked_score(path, m) for m in ("own", "cross", "combined", "final")}
        scores["self_consistency"] = (samples[row["id"]]["agreement"], None)
        scores["p_true"] = (samples[row["id"]]["p_true"], None)
        items.append(
            dict(
                id=row["id"],
                group=ref["group"],
                answered=row["answer"] is not None,
                answer=row["answer"],
                right=M.correct("rules", row["answer"], ref["answer"]),
                scores=scores,
                labels=M.event_labels(case, row, ref),
            )
        )
    fit, test = M.dev_split(items)
    methods = ("final", "own", "cross", "self_consistency", "p_true")
    sub_unscored = [r for r in test if r["id"] in unscored_ids]

    groups = defaultdict(list)
    for r in test:
        groups[r["group"]].append(r)
    keys = list(groups)
    rng = np.random.default_rng(17)
    pairs = [("cross", "self_consistency"), ("cross", "own"), ("cross", "final"), ("own", "self_consistency")]
    boots = defaultdict(list)
    for _ in range(2000):
        pick = rng.integers(0, len(keys), len(keys))
        samp = [r for i in pick for r in groups[keys[i]]]
        a = {m: M.aurc(samp, m) for m in methods}
        for x, y in pairs:
            boots[(x, y)].append(a[x] - a[y])

    assess_aurc = {m: M.aurc(test, m) for m in methods}
    diff = {
        f"{x}-{y}": [assess_aurc[x] - assess_aurc[y], *np.percentile(boots[(x, y)], [2.5, 97.5]).tolist()]
        for x, y in pairs
    }

    operating = {}
    for target in (0.01, 0.02, 0.05):
        operating[f"{target:.2f}"] = {}
        for m in ("cross", "own", "self_consistency"):
            cut = M.threshold(fit, m, target)
            op = M.operating_point(test, np.array([M.selected(r, m, cut) for r in test]))
            operating[f"{target:.2f}"][m] = dict(cutoff=cut, coverage=op["coverage"], error=op["error"])

    return dict(
        fit_aurc={m: M.aurc(fit, m) for m in methods},
        assess_aurc=assess_aurc,
        assess_prev_unscored_aurc={m: M.aurc(sub_unscored, m) for m in methods},
        assess_auroc={
            m: M.auroc([(r["scores"][m][0], r["right"]) for r in test if r["scores"][m][0] is not None])
            for m in ("own", "cross", "self_consistency")
        },
        assess_diff_ci95=diff,
        assess_pointing_cross=M.pointing(test, "cross"),
        operating_points=operating,
    )


def main():
    cases = {r["id"]: r for r in read_json(U / "panels/inputs.json.gz")}
    refs = read_json(U / "panels/references.json.gz")
    results = read_json(U / "full/outputs.json")
    samples = {r["id"]: r for r in json.loads(E3_SAMPLES.read_text())}
    pw_results = [r for r in results if r["task"] == "rules"]

    base_items = []
    for row in pw_results:
        path = path_baseline(cases[row["id"]], row)
        base_items.append(
            dict(
                id=row["id"],
                group=refs[row["id"]]["group"],
                cross=ranked_score(path, "cross")[0],
            )
        )
    _, base_test = M.dev_split(base_items)
    unscored_ids = {r["id"] for r in base_test if r["cross"] is None}

    variants = {
        "baseline": path_baseline,
        "all_theory": path_all_theory,
        "rules_only": path_rules_only,
        "entity_and_rules": path_entity_and_rules,
    }
    out = {"assess_n": len(base_test), "assess_prev_unscored_n": len(unscored_ids), "variants": {}}
    for name, fn in variants.items():
        res = evaluate(pw_results, cases, refs, samples, unscored_ids, fn)
        out["variants"][name] = res
        print(f"=== {name} ===")
        print("  fit    AURC:", {k: round(v, 5) for k, v in res["fit_aurc"].items()})
        print("  assess AURC:", {k: round(v, 5) for k, v in res["assess_aurc"].items()})
        print("  unsc   AURC:", {k: round(v, 5) for k, v in res["assess_prev_unscored_aurc"].items()})
        print("  diff  CI95 :", {k: [round(x, 5) for x in v] for k, v in res["assess_diff_ci95"].items()})
        print("  pointing   :", res["assess_pointing_cross"])
        print("  cov@5%     :", {k: (round(v["coverage"], 3), round(v["error"], 4) if v["error"] is not None else None)
                                for k, v in res["operating_points"]["0.05"].items()})
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
