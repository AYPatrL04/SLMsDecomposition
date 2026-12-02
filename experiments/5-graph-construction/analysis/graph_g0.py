"""Plan Section 40, G0: the graph built by code from T1a's translated facts, scored as a graph, and the code checks.

For every passage of the F0-F2 dev panels at D8, D16 and D32, translated by the trained 0.8B, 2B and 4B in
`t1a-sweep-1`: whether the built graph is exact, whether each queried person's path has the gold structure and
values, an error class (none, off-path, on-path values, on-path structure), and which code checks flag it
(K1 parse, K2 grounding, K3 reachability, K4 shape). Exploratory; development panels only.

    python experiments/5-graph-construction/analysis/graph_g0.py --runs runs/a6000/t1a-sweep-1/out \
        --output experiments/5-graph-construction/results/graph_g0.json --graphs runs/local/g0-graphs.json.gz
"""
import argparse
from collections import Counter, defaultdict, deque
import gzip
import json
from pathlib import Path
import re

from slm_decomposition.common import read_json
from slm_decomposition.fuzzy import CONTEXT, error_type, normalize, number_words, read_translation, segment
from slm_decomposition.source_check import parse_fact, query, resolve

SIZES = ("0.8b", "2b", "4b")
DEPTHS = ("D8", "D16", "D32")
TIERS = ("F0", "F1", "F2")
CHECKS = ("K1", "K2", "K3", "K4")


def adjacency(facts, unit):
    """Undirected graph of one unit: node -> [(neighbour, delta)], with delta = value(neighbour) - value(node)."""
    graph, anchors = defaultdict(list), {}
    for f in facts:
        if f.unit != unit:
            continue
        if f.other is None:
            anchors.setdefault(f.subject, []).append(f.amount)
        else:
            graph[f.other].append((f.subject, f.amount))
            graph[f.subject].append((f.other, -f.amount))
    return graph, anchors


def path_to(graph, anchors, target):
    """Holders and values from the nearest anchor to `target` (breadth-first), or None if unreached."""
    previous, queue = {target: None}, deque([target])
    while queue:
        node = queue.popleft()
        if node in anchors:
            names = [node]
            while previous[names[-1]] is not None:
                names.append(previous[names[-1]][0])
            values = [anchors[node][0]]
            for a, b in zip(names, names[1:]):
                values.append(values[-1] + next(d for n, d in graph[a] if n == b))
            return names, values
        for other, _ in graph[node]:
            if other not in previous:
                previous[other] = (node, None)
                queue.append(other)
    return None


def shape_ok(facts, unit, people):
    """K4: in the question's unit, exactly two simple paths, each with one anchor at one end and a queried person
    at the other."""
    graph, anchors = adjacency(facts, unit)
    if any(len(v) != 1 for v in anchors.values()) or len(anchors) != 2:
        return False
    nodes = set(graph) | set(anchors)
    pairs = Counter(tuple(sorted((f.subject, f.other))) for f in facts if f.unit == unit and f.other)
    if any(c > 1 for c in pairs.values()) or any(len(graph[n]) > 2 for n in nodes):
        return False
    seen, ends = set(), []
    for start in nodes:
        if start in seen:
            continue
        component, queue = {start}, deque([start])
        while queue:
            for other, _ in graph[queue.popleft()]:
                if other not in component:
                    component.add(other)
                    queue.append(other)
        seen |= component
        edges = sum(len(graph[n]) for n in component) // 2
        if edges != len(component) - 1:
            return False
        tips = {n for n in component if len(graph[n]) <= 1}
        ends.append(tips)
    if len(ends) != 2:
        return False
    for tips in ends:
        if len(tips & set(anchors)) != 1 or len(tips & set(people)) != 1:
            return False
    return {p for tips in ends for p in tips & set(people)} == set(people)


def grounded(fact, sentence, context):
    """K2: the fact's names occur in the sentence or its context, and its number in the sentence."""
    window = " ".join(context + [sentence]).casefold()
    names = [fact.subject] + ([fact.other] if fact.other else [])
    if any(not re.search(rf"\b{re.escape(n)}\b", window) for n in names):
        return False
    n, text = abs(fact.amount), sentence.casefold()
    words = [number_words(n)] if n < 200 else []
    return bool(re.search(rf"\b{n}\b", text)) or any(w in text for w in words)


def passage(public, ref, out):
    texts = segment(public["document"])
    if len(texts) != len(ref["sentences"]) or len(out["sentences"]) != len(texts):
        raise ValueError(f"{public['id']}: sentence alignment")
    unit = ref["unit"].casefold()
    gold_facts = [parse_fact(g) for s in ref["sentences"] for g in s["gold"]]
    per_sentence = [read_translation(t) for t in out["sentences"]]
    facts = [f for fs in per_sentence if fs for f in fs]
    flags = {c: False for c in CHECKS}
    flags["K1"] = any(fs is None for fs in per_sentence)
    flags["K2"] = any(not grounded(f, texts[i], texts[max(0, i - CONTEXT):i])
                      for i, fs in enumerate(per_sentence) if fs for f in fs)
    asked = query({"question": out["question"]})
    if asked is None:
        flags["K3"] = flags["K4"] = True
    else:
        q_unit, left, right, _ = asked
        known = resolve(facts)
        flags["K3"] = not known or (left, q_unit) not in known or (right, q_unit) not in known
        flags["K4"] = not shape_ok(facts, q_unit, (left, right))
    exact = not flags["K1"] and Counter(map(normalize, facts)) == Counter(map(normalize, gold_facts))
    graph, anchors = adjacency(facts, unit)
    structure, values = True, True
    for child in ref["children"]:
        got = path_to(graph, anchors, child["name"].casefold())
        holders = [h.casefold() for h in child["holders"]]
        if got is None or got[0] != holders:
            structure = False
        elif got[1] != child["values"]:
            values = False
    kind = "none" if exact else "off_path" if structure and values else "on_path_values" if structure else \
        "on_path_structure"
    errors = []
    for i, s in enumerate(ref["sentences"]):
        label = error_type(out["sentences"][i], s["gold"])
        if label != "correct":
            on_path = any(parse_fact(g).unit == unit for g in s["gold"])
            errors.append({"sentence": i, "type": label, "stratum": s["stratum"], "on_path": on_path})
    return {
        "id": public["id"], "answer_right": out.get("answer") == ref["answer"], "exact": exact, "kind": kind,
        "flags": flags, "flagged": any(flags.values()), "errors": errors,
        "graph": {"unit": unit, "anchors": {k: v for k, v in anchors.items()},
                  "edges": [[f.subject, f.other, f.unit, f.amount] for f in facts if f.other],
                  "sentence_of_fact": [i for i, fs in enumerate(per_sentence) if fs for _ in fs]},
    }


def gold_shape(ref):
    gold = [parse_fact(g) for s in ref["sentences"] for g in s["gold"]]
    q = query({"question": ref["question_gold"]["gold"]})
    return shape_ok(gold, q[0], (q[1], q[2]))


def summarize(rows):
    n = len(rows)
    wrong = [r for r in rows if not r["exact"]]
    right = [r for r in rows if r["exact"]]
    kept = [r for r in rows if not r["flagged"]]
    on_path = [r for r in rows if r["kind"].startswith("on_path")]
    rate = lambda xs, f: sum(map(f, xs)) / len(xs) if xs else None  # noqa: E731
    return {
        "n": n,
        "answer_right": rate(rows, lambda r: r["answer_right"]),
        "graph_exact": rate(rows, lambda r: r["exact"]),
        "kind": {k: sum(r["kind"] == k for r in rows) for k in ("none", "off_path", "on_path_values", "on_path_structure")},
        "check_flags_wrong_graph": {c: rate(wrong, lambda r: r["flags"][c]) for c in CHECKS} | {"any": rate(wrong, lambda r: r["flagged"])},
        "check_flags_exact_graph": {c: rate(right, lambda r: r["flags"][c]) for c in CHECKS} | {"any": rate(right, lambda r: r["flagged"])},
        "on_path_unflagged": sum(not r["flagged"] for r in on_path),
        "on_path_values_unflagged": sum(not r["flagged"] for r in on_path if r["kind"] == "on_path_values"),
        "kept_share": len(kept) / n,
        "kept_answer_right": rate(kept, lambda r: r["answer_right"]),
        "kept_graph_exact": rate(kept, lambda r: r["exact"]),
        "on_path_error_types": Counter(f'{e["type"]}:{e["stratum"]}' for r in on_path for e in r["errors"] if e["on_path"]).most_common(8),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/a6000/t1a-sweep-1/out"))
    parser.add_argument("--data", type=Path, default=Path("data/phase2"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--graphs", type=Path)
    args = parser.parse_args()
    result, graphs, shape_failures = {"cells": {}, "pooled": {}}, {}, 0
    pooled = defaultdict(list)
    for depth in DEPTHS:
        for tier in TIERS:
            panel = f"{depth}-{tier}-dev"
            refs = read_json(args.data / f"{panel}.references.json.gz")
            publics = read_json(args.data / f"{panel}.inputs.json.gz")
            shape_failures += sum(not gold_shape(r) for r in refs.values())
            for size in SIZES:
                outs = {o["id"]: o["T0"] for o in read_json(args.runs / size / f"{depth.lower()}-{tier.lower()}" / "outputs.json")}
                rows = [passage(p, refs[p["id"]], outs[p["id"]]) for p in publics]
                cell = summarize(rows)
                result["cells"][f"{size} {panel}"] = cell
                pooled[size].extend(rows)
                pooled[f"{size} {tier}"].extend(rows)
                graphs[f"{size} {panel}"] = [{k: r[k] for k in ("id", "kind", "flags", "errors", "graph")} for r in rows]
                c = cell
                print(f"{size:4s} {panel:11s} n {c['n']:3d}  answer {c['answer_right'] * 100:5.1f}  exact {c['graph_exact'] * 100:5.1f}  "
                      f"kinds {c['kind']}  flags wrong {c['check_flags_wrong_graph']['any'] or 0:.2f} "
                      f"exact {c['check_flags_exact_graph']['any'] or 0:.2f}  kept {c['kept_share'] * 100:5.1f}% "
                      f"at {100 * (c['kept_answer_right'] or 0):5.1f}%  on-path unflagged {c['on_path_unflagged']}")
    result["gold_graphs_failing_K4"] = shape_failures
    print(f"gold graphs failing K4: {shape_failures}")
    for key, rows in pooled.items():
        result["pooled"][key] = summarize(rows)
        c = result["pooled"][key]
        print(f"pooled {key:8s} n {c['n']:4d} exact {c['graph_exact'] * 100:5.1f} kinds {c['kind']} "
              f"wrong flagged {json.dumps({k: round(v, 2) for k, v in c['check_flags_wrong_graph'].items() if v is not None})} "
              f"exact flagged {json.dumps({k: round(v, 3) for k, v in c['check_flags_exact_graph'].items() if v is not None})}")
        print(f"       on-path types {c['on_path_error_types']}")
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    if args.graphs:
        args.graphs.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.graphs, "wt") as handle:
            json.dump(graphs, handle)


if __name__ == "__main__":
    main()
