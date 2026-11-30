"""Plan Section 39 (SB): score step-solver runs, apply the dev rules, test HS1-HS3 and write the readouts.

Runs are `stepsolve.py` output directories, named on the command line as SPLIT:SIZE:REGIME=DIR, with
REGIME F (frozen, worked examples), T (LoRA) or U (full fine-tune), and SPLIT one of D16-dev, D8-dev
(choose), D16-B, D8-B (test) and D16-B-F1 (descriptive). References: --references SPLIT=PATH.

    python experiments/4-step-solving/analysis/verify_sb.py stop --references D16-dev=... --run D16-dev:0.8b:T@100=DIR ...
        Rule 1: the training stop per size and regime (label SIZE:REGIME@UPDATE).
    python experiments/4-step-solving/analysis/verify_sb.py analyse --references ... --run ... [--primary 0.8b:T] --output OUT.json
        Rules 2-5 on D16-dev (and D8-dev thresholds for D8-B), then HS1-HS3 on D16-B and the readouts.

Pure numpy; the inputs are only the run outputs, their generation ledgers and the references.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from slm_decomposition.common import read_json  # noqa: E402
from slm_decomposition.ladder_roles import chunk_spans  # noqa: E402

KS = (1, 2, 4)
SIZES = ("0.8b", "2b", "4b")
GENERAL = ("P", "A", "R")
SIGNALS = ("P", "A", "R", "C", "PxC", "AxC")
REPS, SEED, MARGIN = 10000, 0, 0.02
DEV = {"D16-B": "D16-dev", "D8-B": "D8-dev", "D16-B-F1": "D16-dev"}


# ---------------------------------------------------------------- loading and scoring

def parse_runs(items):
    runs = {}
    for item in items:
        label, _, path = item.partition("=")
        split, size, regime = label.split(":")
        runs[(split, size, regime)] = Path(path)
    return runs


def ledger(directory):
    rows = {}
    path = directory / "generations.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["key"]] = row
    return rows


def p_of(node):
    lp = node.get("P")
    return math.exp(lp) if lp is not None else 0.0


def node_signal(node, signal):
    p = p_of(node)
    if signal == "P":
        return p
    if signal == "A":
        return node.get("A", 0) + 0.5 * p if "A" in node else None
    if signal == "R":
        return node.get("R")
    if signal == "C":
        return node["C"] + 0.5 * p
    if signal == "PxC":
        return p * node["C"]
    if signal == "AxC":
        return (node["A"] + 0.5 * p) * node["C"] if "A" in node else None
    raise ValueError(signal)


def keys_of(result):
    keys = [result[k] for k in ("key",) if k in result] + list(result.get("keys", []))
    for chain in result.get("chains") or []:
        for node in chain["nodes"]:
            keys += [node[k] for k in ("key", "extra_key", "review_key") if k in node]
    merge = result.get("merge") or {}
    keys += [merge[k] for k in ("key", "extra_key", "review_key") if k in merge]
    return keys


def score_step(result, reference):
    """Per question: path-minimum confidence per signal, final-only confidence, and node records.

    A node is right ("gold") if its value equals the gold amount, and locally right ("local") if it equals
    the amount carried in plus the gold change over its statements. An unanswered question gets -1."""
    nodes = []
    by_name = {c["name"].casefold(): c for c in reference["children"]}
    for chain in result.get("chains") or []:
        child = by_name[chain["target"].casefold()]
        spans, values = chunk_spans(len(child["path"]) - 1, chain["k"]), child["values"]
        for node in chain["nodes"]:
            start, end = spans[node["m"]]
            local = values[end] if node["m"] == 0 else node["carry_in"] + values[end] - values[start]
            nodes.append({**node, "gold": int(node["value"] == values[end]), "local": int(node["value"] == local),
                          "position": node["m"], "count": len(spans)})
    merge = result.get("merge")
    answered = result.get("answer") is not None
    path = nodes + ([merge] if merge else [])
    conf = {}
    for signal in SIGNALS:
        values = [node_signal(n, signal) for n in path]
        conf[signal] = None if None in values else (min(values) if answered else -1.0)
    conf["final"] = p_of(merge) if answered else -1.0
    return conf, nodes, merge


def load_split(runs, references):
    """{(size, regime): {arm: {"correct": array, "conf": {...}, "nodes": [...], "costs": {...}, "sign": [...]}}}."""
    scored = {}
    for (split, size, regime), directory in runs.items():
        refs = references[split]
        rows = read_json(directory / "outputs.json")
        manifest = read_json(directory / "manifest.json")
        cache = ledger(directory)
        arms = {}
        for arm in manifest["arms"]:
            correct, conf, nodes, costs, signs = [], defaultdict(list), [], defaultdict(list), []
            for row in rows:
                ref, result = refs[row["id"]], row[arm]
                correct.append(int(result.get("answer") is not None and result["answer"] == ref["answer"]))
                signs.append(ref["sign"])
                if arm.startswith("step"):
                    c, n, _ = score_step(result, ref)
                    for s, v in c.items():
                        conf[s].append(v)
                    nodes.append(n)
                used = [cache[k] for k in keys_of(result) if k in cache]
                costs["calls"].append(len(used))
                costs["input_tokens"].append(sum(u.get("input_tokens", 0) for u in used))
                costs["output_tokens"].append(sum(u.get("output_tokens", 0) for u in used))
                costs["seconds"].append(sum(u.get("seconds", 0.0) for u in used))
            arms[arm] = {"correct": np.array(correct), "sign": signs, "nodes": nodes,
                         "conf": {s: (np.array(v, dtype=float) if None not in v else None) for s, v in conf.items()},
                         "costs": {k: float(np.mean(v)) for k, v in costs.items()}}
        scored.setdefault(split, {})[(size, regime)] = {"arms": arms, "ids": [r["id"] for r in rows],
                                                        "frozen": manifest["frozen"]}
    return scored


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar(a, b):
    b1, c1 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = b1 + c1
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b1, c1) + 1)) / 2 ** n)
    return {"first_only": b1, "second_only": c1, "difference": float(a.mean() - b.mean()), "p": p}


def newcombe(a, b, z=1.96):
    """Newcombe (1998, method 10) interval for the paired difference mean(a) - mean(b)."""
    n = len(a)
    both, first, second, neither = (int(((a == x) & (b == y)).sum()) for x, y in ((1, 1), (1, 0), (0, 1), (0, 0)))
    p1, p2 = (both + first) / n, (both + second) / n
    (l1, u1), (l2, u2) = wilson(both + first, n, z), wilson(both + second, n, z)
    den = math.sqrt((both + first) * (second + neither) * (both + second) * (first + neither))
    phi = (both * neither - first * second) / den if den else 0.0
    d = p1 - p2
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = d + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return [lo, hi]


def boot_index(n, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, size=(REPS, n))


def noninferiority(a, b, margin=MARGIN):
    """HS2: one-sided p = share of bootstrap replicates with mean(a) - mean(b) <= -margin."""
    idx = boot_index(len(a))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {"difference": float(a.mean() - b.mean()), "margin": -margin, "p_one_sided": float((d <= -margin).mean()),
            "lower_95_one_sided": float(np.percentile(d, 5)), "newcombe_95": newcombe(a, b)}


def aurc(correct, conf):
    order = np.argsort(-conf, kind="stable")
    risk = 1 - np.cumsum(correct[order]) / np.arange(1, len(correct) + 1)
    return float(risk.mean())


def aurc_reps(correct, conf, idx):
    c, k = correct[idx], conf[idx]
    order = np.argsort(-k, axis=1, kind="stable")
    risk = 1 - np.cumsum(np.take_along_axis(c, order, axis=1), axis=1) / np.arange(1, c.shape[1] + 1)
    return risk.mean(axis=1)


def aurc_test(correct, better, worse):
    """HS3: AURC(worse) - AURC(better); one-sided p = share of replicates <= 0."""
    idx = boot_index(len(correct))
    d = aurc_reps(correct, worse, idx) - aurc_reps(correct, better, idx)
    return {"difference": aurc(correct, worse) - aurc(correct, better), "lower_97_5": float(np.percentile(d, 2.5)),
            "p_one_sided": float((d <= 0).mean())}


def threshold_coverage(conf, coverage=0.7):
    s = np.sort(conf)[::-1]
    return float(s[max(0, int(round(coverage * len(s))) - 1)])


def threshold_accuracy(correct, conf, target=0.95):
    order = np.argsort(-conf, kind="stable")
    c, k = correct[order], conf[order]
    cum = np.cumsum(c) / np.arange(1, len(c) + 1)
    best = None
    for i in range(len(c)):
        if (i + 1 == len(c) or k[i + 1] < k[i]) and cum[i] >= target and k[i] >= 0:
            best = float(k[i])
    return best


def at(correct, conf, t):
    if t is None:
        return {"threshold": None, "coverage": 0.0, "accuracy": None}
    m = conf >= t
    return {"threshold": t, "coverage": float(m.mean()), "accuracy": float(correct[m].mean()) if m.any() else None}


def auroc(pos, neg):
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.sort(np.asarray(neg))
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def ece(correct, conf, bins=10):
    keep = conf >= 0
    correct, conf = correct[keep], np.clip(conf[keep], 0, 1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            total += m.sum() * abs(correct[m].mean() - conf[m].mean())
    return float(total / len(correct)) if len(correct) else None


def holm(ps):
    order = sorted(ps, key=ps.get)
    adjusted, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * ps[name]))
        adjusted[name] = running
    return adjusted


# ---------------------------------------------------------------- rules and readouts

def accuracy(arm):
    return float(arm["correct"].mean())


def choose_k(entry):
    """Rule 2: the k with the highest D16-dev accuracy; ties to the larger k."""
    options = [(accuracy(entry["arms"][f"step{k}"]), k) for k in KS if f"step{k}" in entry["arms"]]
    return max(options)[1] if options else None


def choose_bar(dev):
    """Rule 3: F*, the frozen arm with structured input (step k or WS) with the highest D16-dev accuracy;
    ties to the smaller model, then the larger k (WS counts as the largest)."""
    options = []
    for (size, regime), entry in dev.items():
        if regime != "F":
            continue
        for arm, data in entry["arms"].items():
            if arm.startswith("step") or arm == "ws":
                k = int(arm[4:]) if arm.startswith("step") else 99
                options.append((-accuracy(data), SIZES.index(size), -k, size, arm))
    if not options:
        return None
    best = min(options)
    return {"size": best[3], "regime": "F", "arm": best[4], "dev_accuracy": -best[0]}


def choose_signal(entry, k):
    """Rule 4: the General signal (P, A, R) with the lowest D16-dev AURC; ties in the order P, A, R."""
    arm = entry["arms"][f"step{k}"]
    values = {s: aurc(arm["correct"], arm["conf"][s]) for s in GENERAL if arm["conf"].get(s) is not None}
    return (min(GENERAL, key=lambda s: (values.get(s, math.inf), GENERAL.index(s))), values) if values else (None, values)


def thresholds(dev_arm, signal):
    conf = dev_arm["conf"].get(signal)
    if conf is None:
        return None
    return {"coverage_70": threshold_coverage(conf), "accuracy_95": threshold_accuracy(dev_arm["correct"], conf)}


def node_readout(arm):
    """Node accuracy, where the first wrong node falls, AUROC of each signal for locally right nodes, pointing."""
    flat = [n for q in arm["nodes"] for n in q]
    out = {"nodes": len(flat), "gold_accuracy": float(np.mean([n["gold"] for n in flat])) if flat else None,
           "local_accuracy": float(np.mean([n["local"] for n in flat])) if flat else None,
           "insufficient": int(sum(n["insufficient"] for n in flat)), "auroc": {},
           # B0 gate: the share of node outputs that parse (a value for the right person and unit, or INSUFFICIENT)
           "parsed": float(np.mean([n["value"] is not None or n["insufficient"] for n in flat])) if flat else None}
    for signal in SIGNALS:
        vals = [(node_signal(n, signal), n["local"]) for n in flat]
        if vals and all(v is not None for v, _ in vals):
            out["auroc"][signal] = auroc([v for v, ok in vals if ok], [v for v, ok in vals if not ok])
    first, hits, chance, wrong = Counter(), Counter(), Counter(), 0
    for q, ok in zip(arm["nodes"], arm["correct"]):
        bad = [i for i, n in enumerate(q) if not n["local"]]
        if ok or not bad:
            continue
        wrong += 1
        first[f"{q[bad[0]]['position'] + 1}/{q[bad[0]]['count']}"] += 1
        for signal in SIGNALS:
            vals = [node_signal(n, signal) for n in q]
            if all(v is not None for v in vals):
                hits[signal] += int(int(np.argmin(vals)) == bad[0])
                chance[signal] += 1 / len(q)
    out["first_wrong_node"] = dict(first)
    out["pointing"] = {s: {"hit": hits[s] / wrong, "chance": chance[s] / wrong} for s in hits} if wrong else {}
    return out


def by_sign(arm):
    out = defaultdict(list)
    for s, c in zip(arm["sign"], arm["correct"]):
        out[s].append(int(c))
    return {s: float(np.mean(v)) for s, v in out.items()}


def arm_table(split_data):
    table = {}
    for (size, regime), entry in sorted(split_data.items()):
        for arm, data in entry["arms"].items():
            n, k = len(data["correct"]), int(data["correct"].sum())
            table[f"{size}:{regime}:{arm}"] = {"accuracy": k / n, "wilson_95": wilson(k, n), "n": n,
                                               "by_sign": by_sign(data), "costs": data["costs"]}
    return table


def stop(args):
    """Rule 1: per size and regime, the checkpoint with the highest mean D16-dev accuracy over k; ties earlier."""
    references = {s: read_json(p) for s, p in (x.split("=", 1) for x in args.references)}
    runs = {}
    for item in args.run:
        label, _, path = item.partition("=")
        split, size, rest = label.split(":")
        regime, update = rest.split("@")
        runs[(split, size, f"{regime}@{update}")] = Path(path)
    data = load_split(runs, references)["D16-dev"]
    groups = defaultdict(list)
    for (size, label), entry in data.items():
        regime, update = label.split("@")  # update: a checkpoint number or "final"
        order = 10 ** 9 if update == "final" else int(update)
        mean = float(np.mean([accuracy(entry["arms"][f"step{k}"]) for k in KS]))
        groups[(size, regime)].append((mean, -order, update))
    result = {f"{size}:{regime}": {"chosen_update": max(v)[2], "mean_accuracy": {u: m for m, _, u in sorted(v, key=lambda x: -x[1])}}
              for (size, regime), v in groups.items()}
    print(json.dumps(result, indent=1))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=1) + "\n")


def analyse(args):
    references = {s: read_json(p) for s, p in (x.split("=", 1) for x in args.references)}
    data = load_split(parse_runs(args.run), references)
    dev = data["D16-dev"]
    primary = tuple(args.primary.split(":"))
    rules = {"k_star": {f"{s}:{r}": choose_k(e) for (s, r), e in dev.items()}}
    rules["bar"] = choose_bar(dev)
    k_primary = rules["k_star"][args.primary]
    signal, signal_aurc = choose_signal(dev[primary], k_primary)
    rules["signal"], rules["signal_dev_aurc"] = signal, signal_aurc
    out = {"primary": args.primary, "rules": rules, "splits": {}}

    for split, split_data in data.items():
        block = {"arms": arm_table(split_data), "nodes": {}, "risk_coverage": {}}
        dev_data = data.get(DEV.get(split, split))
        for (size, regime), entry in split_data.items():
            for k in KS:
                arm = entry["arms"].get(f"step{k}")
                if arm is None:
                    continue
                label = f"{size}:{regime}:step{k}"
                block["nodes"][label] = node_readout(arm)
                rc = {}
                for s in SIGNALS + ("final",):
                    conf = arm["conf"].get(s)
                    if conf is None:
                        continue
                    t = thresholds(dev_data[(size, regime)]["arms"][f"step{k}"], s) if dev_data and (size, regime) in dev_data else None
                    rc[s] = {"aurc": aurc(arm["correct"], conf), "ece": ece(arm["correct"], conf) if s in ("P", "R", "final", "PxC") else None,
                             "at_dev_70_coverage": at(arm["correct"], conf, t and t["coverage_70"]),
                             "at_dev_95_accuracy": at(arm["correct"], conf, t and t["accuracy_95"])}
                block["risk_coverage"][label] = rc
        descriptive = {}
        for (size, regime), entry in split_data.items():
            k = rules["k_star"].get(f"{size}:{regime}")
            if k is None or f"step{k}" not in entry["arms"]:
                continue
            mine = entry["arms"][f"step{k}"]["correct"]
            frozen = split_data.get((size, "F"))
            if regime != "F" and frozen and f"step{rules['k_star'].get(f'{size}:F')}" in frozen["arms"]:
                descriptive[f"{size}:{regime} vs {size}:F (own size, frozen, structured)"] = mcnemar(
                    mine, frozen["arms"][f"step{rules['k_star'][f'{size}:F']}"]["correct"])
            if "direct" in entry["arms"]:
                descriptive[f"{size}:{regime} step vs own direct"] = mcnemar(mine, entry["arms"]["direct"]["correct"])
        block["descriptive_comparisons"] = descriptive
        out["splits"][split] = block

    test = data.get("D16-B")
    if test is not None:
        bar = rules["bar"]
        a = test[primary]["arms"][f"step{k_primary}"]
        tests = {}
        tests["HS1"] = mcnemar(a["correct"], test[(bar["size"], "F")]["arms"][bar["arm"]]["correct"])
        reference = test.get(("4b", "T"))
        k4 = rules["k_star"].get("4b:T")
        if reference is not None and primary[0] != "4b":
            tests["HS2"] = noninferiority(a["correct"], reference["arms"][f"step{k4}"]["correct"])
        tests["HS3"] = aurc_test(a["correct"], a["conf"][signal], a["conf"]["final"])
        ps = {"HS1": tests["HS1"]["p"], "HS3": tests["HS3"]["p_one_sided"]}
        if "HS2" in tests:
            ps["HS2"] = tests["HS2"]["p_one_sided"]
        adjusted = holm(ps)
        for name, value in adjusted.items():
            tests[name]["holm_p"] = value
        tests["HS1"]["holds"] = adjusted["HS1"] < 0.05 and tests["HS1"]["difference"] > 0
        if "HS2" in tests:
            tests["HS2"]["holds"] = adjusted["HS2"] < 0.05
        tests["HS3"]["holds"] = adjusted["HS3"] < 0.05 and tests["HS3"]["lower_97_5"] > 0
        out["tests"] = tests
    text = json.dumps(out, indent=1, default=float)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(json.dumps({"rules": rules, "tests": out.get("tests")}, indent=1, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("stop", "analyse"):
        p = sub.add_parser(name)
        p.add_argument("--references", action="append", required=True, help="SPLIT=PATH")
        p.add_argument("--run", action="append", required=True)
        p.add_argument("--output")
        if name == "analyse":
            p.add_argument("--primary", default="0.8b:T", help="Section 39's substitution rule decides it after B0")
    args = parser.parse_args()
    (stop if args.command == "stop" else analyse)(args)


if __name__ == "__main__":
    main()
