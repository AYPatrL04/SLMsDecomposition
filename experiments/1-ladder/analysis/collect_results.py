"""Print every scored ladder run under runs/a6000 as plain tables (source of REPORT.md).

Usage: python experiments/1-ladder/analysis/collect_results.py [runs/a6000]

For each run and panel it prints correct/n, correct by answer sign, and per-question output tokens,
input tokens, batched GPU seconds (equal share of each batch), calls and cap hits. For the
learned-verifier and gated conditions it adds verifier counts and coverage. Runs are local only
(not in git); the P1 study-panel comparison is in experiments/1-ladder/compare_p1.py.
"""

import json
from pathlib import Path
import sys


def main(root):
    for path in sorted(Path(root).glob("*/out/*/ladder_scores.json")):
        run, folder = path.parts[-4], path.parts[-2]
        scores = json.loads(path.read_text())
        print(f"\n== {run} / {folder}  panel {scores['panel']}  n={scores['n']}")
        for name, c in scores["conditions"].items():
            n = c["n"]
            line = (f"{name:5s} {c['correct']:4d}/{n}"
                    f"  +{c.get('correct_positive', 0)}/{c.get('n_positive', 0)}"
                    f"  -{c.get('correct_negative', 0)}/{c.get('n_negative', 0)}"
                    f"  0:{c.get('correct_zero', 0)}/{c.get('n_zero', 0)}"
                    f"  out/q {c['output_tokens'] / n:6.0f}  in/q {c['input_tokens'] / n:6.0f}"
                    f"  s/q {c['batch_seconds'] / n:5.1f}  calls/q {c['calls'] / n:5.1f}  caps {c.get('cap_hits', 0)}")
            if "verify_pass_right" in c:
                good = c["verify_pass_right"] + c.get("verify_flag_right", 0)
                bad = c.get("verify_flag_wrong", 0) + c.get("verify_pass_wrong", 0)
                line += f"  false-flags {c.get('verify_flag_right', 0)}/{good}  caught {c.get('verify_flag_wrong', 0)}/{bad}"
            if "coverage" in c:
                line += f"  coverage {c['coverage']:.3f}  kept-accuracy {c['selective_accuracy']}"
            if c.get("router_calls"):
                line += f"  complete-routes {c.get('route_complete_questions', 0)}  router-calls {c['router_calls']}"
            print(line)
        for name, test in scores.get("hypotheses_raw", {}).items():
            print(f"   {name}: {test}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/a6000")
