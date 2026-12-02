"""Plan Section 42, TR1 readout (exploratory, development panels only).

For each arm of runs/a6000/tr1-dev-1 (pair, lb3, own, other, vote): accuracy by code and by the trained 0.8B solver
(k = 1) on the rebuilt graphs; passages repaired and damaged against the no-repair baseline (code's answer on the
0.8B's greedy translations, as in C1-dev); flagged sentences changed; samples per passage; and the ranking of the
solver's answers by P x P_other (the weakest step's probability plus the weakest on-path sentence's mean log-probability
under the 2B and 4B translators; scores from TR1 for flagged sentences and from G1 for the others). Also applies
Section 43's adoption rule.

    python experiments/7-retranslation/analysis/verify_tr.py --output experiments/7-retranslation/results/verify_tr.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/5-graph-construction/analysis"))
import graph_g1 as g1  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402
from slm_decomposition.fuzzy import read_translation  # noqa: E402
from slm_decomposition.retranslate import candidate_key, load_scores  # noqa: E402

PANELS = [f"{d}-{t}-dev" for d in ("D8", "D16", "D32") for t in ("F1", "F2")]
ARMS = ("pair", "lb3", "own", "other", "vote")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/a6000/tr1-dev-1/out")
    parser.add_argument("--t1a", type=Path, default=ROOT / "runs/a6000/t1a-sweep-1/out")
    parser.add_argument("--data", type=Path, default=ROOT / "data/phase2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    refs, base = {}, {}
    for p in PANELS:
        refs.update(read_json(args.data / f"{p}.references.json.gz"))
        d, t, _ = p.split("-")
        base.update({o["id"]: o["T0"] for o in read_json(args.t1a / "0.8b" / f"{d.lower()}-{t.lower()}" / "outputs.json")})
    ids = sorted(base)
    base_right = np.array([int(base[i]["answer"] == refs[i]["answer"]) for i in ids])
    tr_scores = load_scores(args.run / "scores", ["a3-2b", "a3-4b"])
    g1_scores = g1.load_scores(ROOT / "runs/v100")
    units = read_json(args.run / "units.json.gz")
    samples = sum(len(v) for v in read_json(args.run / "samples/samples.json").values())
    result = {"n": len(ids), "flagged_sentences": len(units), "samples_per_passage": samples / len(ids),
              "baseline_code": float(base_right.mean()), "arms": {}}

    def p_other(pid, i, text):
        text = text.strip()
        k = candidate_key(f"{pid}#{i}", text)
        got = [tr_scores[s].get(k) for s in ("a3-2b", "a3-4b")]
        if None in got:
            k2 = f"{pid}#{i}#{hashlib.sha1(text.encode()).hexdigest()[:12]}"
            got = [g1_scores[s].get(k2) for s in ("a3-2b", "a3-4b")]
        return None if None in got else sum(got) / 2

    for arm in ARMS:
        outs, solved = {}, {}
        for p in PANELS:
            outs.update({o["id"]: o["T0"] for o in read_json(args.run / "arms" / arm / p / "outputs.json")})
            path = args.run / "solve" / arm / p / "outputs.json"
            if path.exists():
                solved.update({o["id"]: o["step1"] for o in read_json(path)})
        code = np.array([int(outs[i]["answer"] == refs[i]["answer"]) for i in ids])
        entry = {"code": float(code.mean()), "repaired": int(np.sum((code == 1) & (base_right == 0))),
                 "damaged": int(np.sum((code == 0) & (base_right == 1))),
                 "changed_sentences": sum(v["changed"] for v in read_json(args.run / "arms" / arm / "choices.json").values())}
        if len(solved) == len(ids):
            solver = np.array([int(solved[i].get("answer") is not None and solved[i]["answer"] == refs[i]["answer"])
                               for i in ids])
            conf = []
            for i in ids:
                res, out = solved[i], outs[i]
                ps = [n["P"] for c in res.get("chains") or [] for n in c["nodes"] if n.get("P") is not None]
                if (res.get("merge") or {}).get("P") is not None:
                    ps.append(res["merge"]["P"])
                path = g1.on_path_sentences([read_translation(t) for t in out["sentences"]], out["question"]) or set()
                po = [v for v in (p_other(i, s, out["sentences"][s]) for s in path) if v is not None]
                conf.append((min(ps) if ps else -1e12) + (min(po) if po else -1e12))
            entry.update(solver=float(solver.mean()), ranking=g1.ranking(np.array(conf), 1 - solver))
        result["arms"][arm] = entry
    # Section 43's adoption rule (code answers on dev)
    best = max(ARMS, key=lambda a: (result["arms"][a]["code"], a == "lb3"))
    e = result["arms"][best]
    adopt = e["code"] - result["baseline_code"] >= 0.02 and e["damaged"] <= 0.5 * e["repaired"]
    result["adoption"] = {"best_arm": best, "gain": e["code"] - result["baseline_code"], "adopted": best if adopt else "base"}
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
