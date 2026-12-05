"""Prepare the pinned author-mirror 2WikiMultiHopQA train/dev Parquet files with isolated Python.

Gold construction and comparison execution are audited separately from source-text grounding.
Public inference inputs never include evidence triples, supporting facts or gold hop text.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

from slm_decomposition import unified as u
from slm_decomposition.common import sha256, write_json
from slm_decomposition.panels import write_gz


REVISION = "612bc5039a457880d9e7d84c3b0a4cf154b70e4f"
KINDS = ("compositional", "inference", "comparison", "bridge_comparison")
DEV_PER_TYPE = 125
TRAIN_PER_TYPE = 5000


def key(text):
    return hashlib.sha256(text.encode()).digest()


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text))


def entity(text):
    return norm(re.sub(r"\s*\([^()]+\)\s*$", "", text))


def has_phrase(text, phrase):
    return bool(phrase) and f" {phrase} " in f" {norm(text)} "


def rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()


def chosen_ids(path, size, label):
    groups = defaultdict(list)
    for row in rows(path, ["_id", "type"]):
        groups[row["type"]].append(row["_id"])
    if set(groups) != set(KINDS):
        raise ValueError(f"Unexpected 2Wiki types: {sorted(groups)}")
    chosen = {i for kind, ids in groups.items() for i in sorted(ids, key=lambda i: key(label + i))[:size]}
    if len(chosen) != sum(min(size, len(ids)) for ids in groups.values()):
        raise ValueError(f"Unexpected selected set size for {label}")
    return chosen, {k: len(v) for k, v in groups.items()}


def temporal(text):
    if re.fullmatch(r"\d{3,4}", text.strip()):
        return (int(text), 0, 0)
    for fmt in ("%d %B %Y", "%B %d, %Y", "%B %d %Y", "%Y-%m-%d", "%B %Y", "%b %d, %Y", "%d %b %Y"):
        try:
            date = datetime.strptime(text.strip(), fmt)
            return date.year, date.month, date.day if "%d" in fmt else 0
        except ValueError:
            continue
    return None


def comparison(question, subject_pair, values):
    q = norm(question)
    latest = re.search(r"\b(later|younger|recent|recently|last)\b", q)
    earliest = re.search(r"\b(earlier|older|first)\b", q)
    if re.search(r"\bsame\b", q) and re.match(r"^(are|were|is|was|do|did|does|have)\b", q):
        return "yes" if norm(values[0]) == norm(values[1]) else "no"
    if bool(latest) == bool(earliest):
        raise ValueError("comparison_operator")
    left, right = map(temporal, values)
    if left is None or right is None or left == right or left[:2] == right[:2] and (left[2] == 0 or right[2] == 0):
        raise ValueError("comparison_date")
    if left[0] == right[0] and (left[1] == 0 or right[1] == 0):
        raise ValueError("comparison_date")
    return subject_pair[int((left < right) == bool(latest))]


def grounding(context, supports, triples):
    titles = defaultdict(list)
    idx_by_title = {title: i for i, (title, _) in enumerate(context)}
    for title, idx in supports:
        i = idx_by_title.get(title)
        if i is None or not 0 <= idx < len(context[i][1]):
            raise ValueError("bad_support_index")
        titles[i].append(idx)
    assignments = []
    for subject, _, obj in triples:
        target = entity(obj)
        ranked = []
        for i, annotated in titles.items():
            title, sentences = context[i]
            sentence_match = any(has_phrase(sentences[j], target) for j in annotated)
            paragraph_match = sentence_match or has_phrase(" ".join(sentences), target)
            if paragraph_match:
                ranked.append(((sentence_match, entity(title) == entity(subject)), i))
        ranked.sort(reverse=True)
        best = ranked[0] if ranked and (len(ranked) == 1 or ranked[0][0] > ranked[1][0]) else None
        assignments.append(best[1] if best else None)
    return assignments


def assemble(row, context):
    triples = json.loads(row["evidences"])
    if not triples or any(len(t) != 3 or any(not isinstance(v, str) or not v.strip() for v in t) for t in triples):
        raise ValueError("bad_triples")
    support = grounding(context, json.loads(row["supporting_facts"]), triples)
    hops = []
    for k, (sub, rel, obj) in enumerate(triples):
        roots = [i + 1 for i, (_, _, value) in enumerate(triples[:k]) if entity(sub) == entity(value)]
        if len(roots) > 1:
            raise ValueError("ambiguous_bridge")
        argument = f"#{roots[0]}" if roots else sub.strip()
        hops.append({"question": f"What is the {rel.strip()} of {argument}?", "answer": obj.strip(),
                     "paragraph_support_idx": support[k], "parent": roots[0] if roots else None})
    kind = row["type"]
    is_comparison = kind in ("comparison", "bridge_comparison")
    if is_comparison:
        end_a, end_b = len(hops) - 1, len(hops)
        if len(triples) != (2 if kind == "comparison" else 4) or triples[-2][1] != triples[-1][1]:
            raise ValueError("comparison_shape")
        parents = [hops[i - 1]["parent"] for i in (end_a, end_b)]
        if (kind == "comparison" and any(parents)) or (kind == "bridge_comparison" and set(parents) != {1, 2}):
            raise ValueError("comparison_bridges")
        terminals = [triples[(parent or i) - 1][0].strip() for parent, i in zip(parents, (end_a, end_b), strict=True)]
        question = f"{row['question']} The two relevant values in order are #{end_a} and #{end_b}."
        hops.append({"question": question, "paragraph_support_idx": None, "comparison": True})
    elif len(hops) != 2 or hops[1]["parent"] != 1:
        raise ValueError("chain_shape")
    lines = [u.hop_line(i, hop["question"]) for i, hop in enumerate(hops, 1)]
    graph = u.build("hops", u.parse(["\n".join(lines)]), f"Answer: #{len(hops)}")
    if graph.error:
        raise ValueError("invalid_hop_ir")
    supplied = [hop["answer"] for hop in hops if not hop.get("comparison")]

    def oracle(step, values):
        index = int(step["id"][1:])
        if index <= len(supplied):
            return supplied[index - 1]
        return comparison(row["question"], terminals, [values[node] for node in step["inputs"]])

    got, _ = u.execute(graph, oracle)
    if norm(got) != norm(row["answer"]):
        raise ValueError("gold_answer_mismatch")
    if is_comparison:
        hops[-1]["answer"] = got
    return hops, lines


def convert(path, picked, labelled_panel):
    counts = defaultdict(Counter)
    records, bad, train = [], [], {"decomposer": [], "reader": []}
    evidence_groups = {}
    for row in rows(path):
        if row["_id"] not in picked:
            continue
        kind = row["type"]
        counts[kind]["selected"] += 1
        id_ = "2wiki/" + row["_id"]
        context = json.loads(row["context"])
        case = {"id": id_, "task": "hops", "units": [{"kind": "decomposition", "source": row["question"],
                "prompt": u.hops_body(row["question"])}],
                "paragraphs": [{"idx": i, "title": title, "paragraph_text": " ".join(sentences)}
                               for i, (title, sentences) in enumerate(context)]}
        ref = {"group": id_, "units": [[]], "answer": {"answer": row["answer"], "aliases": []}, "kind": kind}
        if labelled_panel:
            records.append((case, ref))
            by_title = dict(context)
            evidence_groups[id_] = {
                ("triple", *(norm(value) for value in triple)) for triple in json.loads(row["evidences"])
            } | {
                ("support", norm(title), norm(by_title[title][index]))
                for title, index in json.loads(row["supporting_facts"])
                if title in by_title and 0 <= index < len(by_title[title])
            }
        try:
            hops, lines = assemble(row, context)
        except ValueError as exc:
            counts[kind][f"rejected:{exc}"] += 1
            bad.append({"id": id_, "kind": kind, "reason": str(exc)})
            continue
        counts[kind]["oracle_exact"] += 1
        counts[kind]["source_grounded_all_read_hops"] += all(h["paragraph_support_idx"] is not None
                                                              for h in hops if not h.get("comparison"))
        ref.update(units=[lines], hop_questions=lines, gold_hops=hops)
        if labelled_panel:
            continue
        train["decomposer"].append({"id": id_, "task": "hops", "prompt": u.translation_prompt("hops", u.hops_body(row["question"])),
                                    "target": "\n".join(lines)})
        for i, hop in enumerate(hops):
            support = hop["paragraph_support_idx"]
            if support is None and not hop.get("comparison"):
                continue
            answers = {j + 1: h["answer"] for j, h in enumerate(hops[:i])}
            question = u.substitute(hop["question"], answers)
            keep = u.filter_paragraphs(case["paragraphs"], question, 10)
            if support is not None and support not in keep:
                keep = sorted(keep[:-1] + [support])
            train["reader"].append({"id": f"{id_}/#{i + 1}", "task": "hops", "target": f"Value: {hop['answer']}",
                                    "prompt": u.child_prompt(None, [u.paragraph_text(case["paragraphs"][j]) for j in keep],
                                                             question, u.READ)})
    if labelled_panel:
        components = group_by_evidence(evidence_groups)
        for case, reference in records:
            reference["group"] = components[case["id"]]
    return records, train, counts, bad


def group_by_evidence(evidence_groups):
    parents = {id_: id_ for id_ in evidence_groups}

    def root(id_):
        while parents[id_] != id_:
            parents[id_] = parents[parents[id_]]
            id_ = parents[id_]
        return id_

    owners = {}
    for id_, evidence in evidence_groups.items():
        for signal in sorted(evidence):
            left, right = sorted((root(id_), root(owners.setdefault(signal, id_))))
            parents[right] = left
    return {id_: root(id_) for id_ in parents}


def build(args):
    args.output.mkdir(parents=True, exist_ok=True)
    dev_ids, dev_counts = chosen_ids(args.dev, DEV_PER_TYPE, "e7-dev-v1|")
    train_ids, train_counts = chosen_ids(args.train, TRAIN_PER_TYPE, "e7-train-v1|")
    if dev_ids & train_ids:
        raise ValueError("Selected training and development IDs overlap")
    dev, _, dev_audit, dev_bad = convert(args.dev, dev_ids, True)
    _, train, train_audit, train_bad = convert(args.train, train_ids, False)
    files = {}
    for name, content in (("dev/inputs", [case for case, _ in dev]), ("dev/references", {c["id"]: r for c, r in dev}),
                          ("train/decomposer", train["decomposer"]), ("train/reader", train["reader"]),
                          ("oracle-rejections", {"dev": dev_bad, "train": train_bad})):
        path = args.output / f"{name}.json.gz"
        write_gz(path, content)
        files[name] = {"sha256": sha256(path), "rows": len(content)}
    manifest = {"revision": REVISION, "license": "Apache-2.0", "raw_sha256": {"dev": sha256(args.dev), "train": sha256(args.train)},
                "raw_counts": {"dev": dev_counts, "train": train_counts}, "oracle": {"dev": dev_audit, "train": train_audit},
                "files": files, "dev_evidence_groups": len({r["group"] for _, r in dev}),
                "code_sha256": sha256(Path(__file__))}
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args())
