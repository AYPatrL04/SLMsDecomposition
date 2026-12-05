"""Draft E7 held-out split for E10 (2WikiMultiHopQA), drawn from question metadata only, before any model reads it.

Eligible: unused rows of the pinned dev Parquet that share no supporting article title with the 500-question E7
development panel or with any question in the E7 training subset (the decomposer and reader examples). A strict
sensitivity set additionally shares no title with any question of the full training split. The primary panel takes
every eligible bridge-comparison question (few survive) and fills 1,000 with the other three kinds in SHA-256 order.
Groups are connected components of shared supporting titles, for the grouped bootstrap.

    python -I experiments/10-unified/analysis/make_e7_heldout.py --data runs/local/future-e7 \
        --output runs/local/future-e7/heldout-draft
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

SIZE = 1000
KINDS = ("compositional", "inference", "comparison", "bridge_comparison")


def key(text):
    return hashlib.sha256(f"e7-heldout-v1|{text}".encode()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def titles(row):
    return frozenset(t for t, _ in json.loads(row["supporting_facts"]))


def training_ids(prepared):
    ids = set()
    for name in ("decomposer", "reader"):
        with gzip.open(prepared / "train" / f"{name}.json.gz", "rt") as f:
            ids |= {str(r["id"]).split("/", 1)[-1].split("/")[0] for r in json.load(f)}
    return ids


def panel_ids(prepared):
    with gzip.open(prepared / "dev" / "inputs.json.gz", "rt") as f:
        return {str(r["id"]).split("/", 1)[-1] for r in json.load(f)}


def components(rows):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        first, *rest = sorted(r["titles"])
        for t in rest:
            parent[find(t)] = find(first)
    roots = {r["_id"]: find(min(r["titles"])) for r in rows}
    names = {root: f"g{i:05}" for i, root in enumerate(sorted(set(roots.values()), key=key))}
    return {i: names[root] for i, root in roots.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="runs/local/future-e7 (raw/ and prepared/)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw, prepared = args.data / "raw", args.data / "prepared"
    dev = pq.read_table(raw / "dev.parquet", columns=["_id", "type", "supporting_facts"]).to_pylist()
    train = pq.read_table(raw / "train.parquet", columns=["_id", "supporting_facts"]).to_pylist()
    panel, picked = panel_ids(prepared), training_ids(prepared)
    for r in dev:
        r["titles"] = titles(r)
    blocked = set().union(*(r["titles"] for r in dev if r["_id"] in panel))
    blocked |= set().union(*(titles(r) for r in train if r["_id"] in picked))
    all_train = set().union(*(titles(r) for r in train))
    eligible = [r for r in dev if r["_id"] not in panel and not r["titles"] & blocked]
    strict = [r for r in eligible if not r["titles"] & all_train]
    by_kind = defaultdict(list)
    for r in sorted(eligible, key=lambda r: key(r["_id"])):
        by_kind[r["type"]].append(r)
    chosen = list(by_kind["bridge_comparison"])
    others = [k for k in KINDS if k != "bridge_comparison"]
    remaining = SIZE - len(chosen)
    quota = {k: remaining // len(others) + (1 if i < remaining % len(others) else 0) for i, k in enumerate(others)}
    for k in others:
        if len(by_kind[k]) < quota[k]:
            raise ValueError(f"only {len(by_kind[k])} eligible {k} questions for a quota of {quota[k]}")
        chosen += by_kind[k][:quota[k]]
    groups = components(chosen)
    args.output.mkdir(parents=True, exist_ok=True)
    primary = [{"id": r["_id"], "kind": r["type"], "group": groups[r["_id"]]} for r in sorted(chosen, key=lambda r: key(r["_id"]))]
    (args.output / "primary.json").write_text(json.dumps(primary, indent=0))
    strict_groups = components(strict)
    (args.output / "strict.json").write_text(json.dumps(
        [{"id": r["_id"], "kind": r["type"], "group": strict_groups[r["_id"]]} for r in sorted(strict, key=lambda r: key(r["_id"]))], indent=0))
    sizes = Counter(groups.values())
    manifest = {
        "status": "draft; not frozen; no model has read these questions",
        "raw_sha256": {"dev": sha256(raw / "dev.parquet"), "train": sha256(raw / "train.parquet")},
        "panel_ids": len(panel), "training_subset_ids": len(picked),
        "eligible": len(eligible), "eligible_by_kind": dict(Counter(r["type"] for r in eligible)),
        "primary": {"questions": len(primary), "by_kind": dict(Counter(r["kind"] for r in primary)),
                    "groups": len(sizes), "largest_group": max(sizes.values()), "sha256": sha256(args.output / "primary.json")},
        "strict": {"questions": len(strict), "by_kind": dict(Counter(r["type"] for r in strict)),
                   "groups": len(set(strict_groups.values())), "sha256": sha256(args.output / "strict.json")},
        "code_sha256": sha256(Path(__file__)),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "raw_sha256"}, indent=1))


if __name__ == "__main__":
    main()
