"""Plan Section 44, D0 readout (exploratory): frozen models on 500 MuSiQue-Ans dev questions.

EM and F1 (SQuAD normalisation, best over the answer and its aliases) by size, arm and hop count; per-hop F1 of the
step arm against the gold hop answers; pointing (among wrong step-arm answers with a wrong hop, F1 < 0.8, whether the
lowest-P hop is a wrong one, against chance); AURC by the weakest hop's P (step) and by the answer's P (direct).

    python experiments/9-musique/analysis/verify_d0.py --output experiments/9-musique/results/verify_d0.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import string
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/5-graph-construction/analysis"))
import graph_g1 as g1  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

SIZES = {"0.8b": "d0-08b-1", "2b": "d0-2b-1", "4b": "d0-4b-1"}
ARMS = ("direct", "cot", "step")


def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g:
        return float(p == g)
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def best(pred, ref):
    golds = [ref["answer"]] + list(ref["aliases"])
    return max(float(normalize(pred) == normalize(g)) for g in golds), max(f1(pred, g) for g in golds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/v100")
    parser.add_argument("--data", type=Path, default=ROOT / "data/musique-d0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    refs = read_json(args.data / "dev500.references.json.gz")
    result = {}
    for size, run in SIZES.items():
        for arm in ARMS:
            path = args.runs / run / "out" / size / arm / "outputs.json"
            if not path.exists():
                continue
            rows = read_json(path)
            em, f, by_hops, conf = [], [], defaultdict(list), []
            hop_f1, point = [], []
            for row in rows:
                ref, out = refs[row["id"]], row[arm]
                e, s = best(out.get("answer"), ref)
                em.append(e)
                f.append(s)
                by_hops[ref["kind"][:4]].append(s)
                if arm == "step":
                    hops = out["hops"]
                    scores = [f1(h["answer"], g["answer"]) for h, g in zip(hops, ref["hops"])]
                    hop_f1 += scores
                    ps = [h["P"] if h["P"] is not None else -1e9 for h in hops]
                    conf.append(min(ps))
                    wrong = [k for k, x in enumerate(scores) if x < 0.8]
                    if s < 0.8 and wrong:
                        point.append((int(int(np.argmin(ps)) in wrong), len(wrong) / len(hops)))
                else:
                    conf.append(out["P"] if out.get("P") is not None else -1e9)
            right = np.array([x >= 0.8 for x in f], float)
            entry = {"n": len(rows), "em": float(np.mean(em)), "f1": float(np.mean(f)),
                     "f1_by_hops": {k: float(np.mean(v)) for k, v in sorted(by_hops.items())},
                     "ranking_f1_0.8": g1.ranking(np.array(conf), 1 - right)}
            if arm == "step":
                entry["hop_f1"] = float(np.mean(hop_f1))
                if point:
                    entry["pointing"] = {"n": len(point), "hit": float(np.mean([p for p, _ in point])),
                                         "chance": float(np.mean([c for _, c in point]))}
            result[f"{size} {arm}"] = entry
            print(size, arm, f"EM {entry['em']:.3f} F1 {entry['f1']:.3f}", entry.get("pointing", ""),
                  f"AURC {entry['ranking_f1_0.8']['aurc']:.3f} (random {entry['ranking_f1_0.8']['random']:.3f})")
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
