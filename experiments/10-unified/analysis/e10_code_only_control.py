"""Path-matched code-only control (E10 endpoint 3b), computed from the hybrid's saved outputs (December 7, CPU).

E10 asks for a code-only comparison "using the same translated lines, path-based parse eligibility, retry policy, and
formal execution as the hybrid", with structural refusal alone compared against refusal followed by score-based
selection. The archived B5 arm (`e4_formal.py`) is not that control: it re-translates, retries a failed parse once,
rejects a whole translation when any line fails to parse (on or off the answer path), and skips the hybrid's graph
shape check.

Rule (fixed here, before any held-out data): the code-only system keeps the hybrid's answer when the hybrid answered
and every event on its answer path ran in code (`code` true on every `on_path` event: each on-path translated line
parsed, the graph passed the shape check, and no learned step was used); otherwise it refuses. Same lines, no retry
(the hybrid has none), same execution. Refusals rank last; ties in score are averaged (`unified_metrics.aurc`).

Reports per task: full-coverage accuracy of both systems, the code-only refusal count and the hybrid's accuracy on
those questions, risk among answered under structural refusal alone, AURC of the hybrid and of the code-only system
under each score, and the paired AURC difference (code-only minus hybrid) on the assessment half with a group
bootstrap. ProofWriter uses the all-theory rule.

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_code_only_control.py \
        --run runs/a6000/e2-polarity-s17-1/out/final --run runs/a6000/e2-polarity-s2-1/out/final \
        --run runs/v100/e2d-v100-eval-1/out/full --run runs/v100/e2d-v100-eval-1/out/full-s2 \
        --output experiments/10-unified/results/e10_code_only_control.json
"""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, write_json

FORMAL = ("quantity", "kinship", "rules", "calculator")


def code_only(row):
    """The code-only system's version of one hybrid item: the same answer, or a refusal."""
    eligible = row["answered"] and row["events"] and all(e.get("code") for e in row["events"] if e.get("on_path"))
    out = copy.copy(row)
    if not eligible:
        out["answered"], out["right"] = False, False
    return out, eligible


def boot(test_a, test_b, method, seed=17, n=2000):
    groups = defaultdict(lambda: ([], []))
    for a, b in zip(test_a, test_b):
        groups[a["group"]][0].append(a)
        groups[a["group"]][1].append(b)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        a = [r for i in pick for r in groups[keys[i]][0]]
        b = [r for i in pick for r in groups[keys[i]][1]]
        diffs.append(M.aurc(a, method) - M.aurc(b, method))
    return np.percentile(diffs, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="a hybrid evaluation folder whose parent holds panels/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for folder in args.run:
        panels = folder.parent / "panels"
        _, items = M.load_run(folder, panels / "inputs.json.gz", panels / "references.json.gz", all_theory=True)
        out = {}
        for task in FORMAL:
            rows = [r for r in items if r["task"] == task]
            pairs = [code_only(r) for r in rows]
            code = [p[0] for p in pairs]
            refused = [r for r, (_, ok) in zip(rows, pairs) if not ok]
            answered = [c for c in code if c["answered"]]
            methods = [m for m in ("own", "cross") if m in rows[0]["scores"]]
            _, test_h = M.dev_split(rows)
            ids = {r["id"] for r in test_h}
            test_c = [c for c in code if c["id"] in ids]
            out[task] = {
                "n": len(rows),
                "hybrid_accuracy": float(np.mean([r["right"] for r in rows])),
                "code_only_accuracy": float(np.mean([c["right"] for c in code])),
                "code_only_refused": len(refused),
                "hybrid_right_on_refused": sum(r["right"] for r in refused),
                "hybrid_unanswered": sum(not r["answered"] for r in rows),
                "structural_refusal_alone": {"coverage": len(answered) / len(rows),
                                             "risk": float(np.mean([not c["right"] for c in answered]))
                                             if answered else None},
                "assessment_half": {"n": len(test_h), **{m: {
                    "hybrid_aurc": M.aurc(test_h, m), "code_only_aurc": M.aurc(test_c, m),
                    "code_only_minus_hybrid": M.aurc(test_c, m) - M.aurc(test_h, m),
                    "ci95": boot(test_c, test_h, m)} for m in methods}}}
        report[str(folder)] = out
    write_json(args.output, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
