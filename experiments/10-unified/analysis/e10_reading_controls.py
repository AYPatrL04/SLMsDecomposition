"""Held-out reading controls (E10 panels; descriptive, not among the 20 registered tests). Written December 9 after a
review found that two completed held-out comparisons had not been reported.

MuSiQue (641 held-out questions):
  - accuracy of the frozen 4B reasoning first (8,192 output tokens, three V100 shards), E1's chosen pipeline, E1-d
    (whole question, answer only) and E1-d-CoT (whole question, gold hops written first), paired against the 4B;
  - the routing analysis adopted as pre-specified in REPORT 11.52 (sixth review): send a small system's least
    confident questions to the 4B, with the thresholds fitted on development data by musique_deferral.py
    ("4b8192" operating points, "match 4B" and "best"), applied unchanged. Router scores as on development data: the
    pipeline's final-hop probability; E1-d-CoT's whole-output mean token probability ("sequence"). Unanswered
    questions always go to the 4B.
2WikiMultiHopQA (1,000 held-out questions, E10 amendment 4): B3-CoT (the 0.8B fine-tuned on the questions with the
gold hops written first) against the final version, seeds 17 and 2 and their mean.

Paired differences use the group bootstrap of e10_score.py (2,000 resamples, the panel's groups).

    PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_reading_controls.py
"""
import importlib.util
from pathlib import Path

import numpy as np

from slm_decomposition import unified_metrics as M
from slm_decomposition.common import read_json, write_json

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e10_score", HERE / "e10_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

V100 = Path("runs/v100")
PANEL = (Path("data/e10/panel/inputs.json.gz"), Path("runs/local/e10-keys/panel/references.json.gz"))
E7 = (Path("data/e10/e7/inputs.json.gz"), Path("runs/local/e10-keys/e7/references.json.gz"))


def load(folders, inputs, refs):
    rows = {}
    for folder in folders:
        _, items = M.load_run(folder, inputs, refs)
        for r in items:
            if r["id"] in rows:
                raise ValueError(f"duplicate {r['id']}")
            rows[r["id"]] = r
    return rows


def compare(arms, pairs, ids):
    """Accuracy per arm and paired differences (first minus second) with group-bootstrap 95% intervals."""
    groups = [arms[next(iter(arms))][i]["group"] for i in ids]
    columns = {k: [float(v) for v in col] for k, col in arms_right(arms, ids).items()}
    columns["n"] = [1.0] * len(ids)
    sums, full = S.clustered_draws(groups, columns)
    out = {"n": len(ids), "groups": len(set(groups)),
           "accuracy": {k: full[k] / full["n"] for k in columns if k != "n"}, "differences": {}}
    for a, b in pairs:
        draws = (sums[a] - sums[b]) / sums["n"]
        out["differences"][f"{a} - {b}"] = {"point": (full[a] - full[b]) / full["n"],
                                            "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}
    return out


_extra = {}


def arms_right(arms, ids):
    cols = {k: [rows[i]["right"] for i in ids] for k, rows in arms.items()}
    cols.update(_extra)
    return cols


def score(row, method):
    return M.score_of(row, method) if row["answered"] and method in row["scores"] else None


def main():
    report = {}
    four_b = load(sorted(V100.glob("e10-1g-4b-musique-*/out/cot-4b/part-*")), *PANEL)
    arms = {"4b": four_b,
            "pipeline": load([V100 / "e10-musique-1/out/e1-pipeline"], *PANEL),
            "e1d": load([V100 / "e10-musique-e1d-1/out/e1d"], *PANEL),
            "e1d_cot": load([V100 / "e10-musique-1/out/e1d-cot"], *PANEL)}
    ids = sorted(i for i in four_b if four_b[i]["task"] == "hops")
    for name, rows in arms.items():
        if not set(ids) <= set(rows):
            raise ValueError(f"{name} does not cover the MuSiQue panel")
    routing = read_json(HERE.parent / "results/musique_deferral.json")
    rules = {"pipeline": ("final", routing["operating_points"]["4b8192 final"]),
             "e1d_cot": ("sequence", routing["E1-d-CoT"]["operating_points"]["4b8192 sequence"])}
    _extra.clear()
    route_info = {}
    for small, (method, points) in rules.items():
        for point, p in points.items():
            sent = [score(arms[small][i], method) is None or score(arms[small][i], method) < p["tau"] for i in ids]
            key = f"route {small}->4b ({point})"
            _extra[key] = [arms["4b"][i]["right"] if s else arms[small][i]["right"] for i, s in zip(ids, sent)]
            route_info[key] = {"router_score": method, "tau_from_development": p["tau"],
                               "sent_to_4b": float(np.mean(sent))}
    pairs = [(k, "4b") for k in (*[a for a in arms if a != "4b"], *_extra)] + [("e1d_cot", "pipeline")]
    report["musique"] = compare(arms, pairs, ids)
    report["musique"]["routing"] = route_info
    report["musique"]["4b_capped"] = sum(four_b[i]["error"] == "generation_cap" for i in ids)
    _extra.clear()
    e7 = {"b3cot": load([V100 / "e10-e7-b3cot/out/cot/eval"], *E7),
          "s17": load([V100 / "e10-e7-s17/out/hybrid/hops"], *E7),
          "s2": load([V100 / "e10-e7-s2/out/hybrid/hops"], *E7)}
    ids = sorted(e7["s17"])
    _extra["pipeline_mean"] = [(e7["s17"][i]["right"] + e7["s2"][i]["right"]) / 2 for i in ids]
    report["e7"] = compare(e7, [("b3cot", "s17"), ("b3cot", "s2"), ("b3cot", "pipeline_mean")], ids)
    _extra.clear()
    write_json(HERE.parent / "results/e10_reading_controls.json", report)
    for task, r in report.items():
        print(f"== {task}: {r['n']} questions, {r['groups']} groups")
        print("   accuracy", {k: round(100 * v, 2) for k, v in r["accuracy"].items()})
        for k, d in r["differences"].items():
            print(f"   {k:34s} {100 * d['point']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]")
        for k, v in r.get("routing", {}).items():
            print(f"   {k}: tau {v['tau_from_development']:.4f}, sent {100 * v['sent_to_4b']:.1f}%")


if __name__ == "__main__":
    main()
