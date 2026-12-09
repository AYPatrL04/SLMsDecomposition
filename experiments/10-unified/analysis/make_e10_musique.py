"""E10 MuSiQue held-out split (December 7, 2026; standard library only; reads the downloaded release, so run it
with `python -I`).

Primary panel (E10_PREREGISTRATION.md): MuSiQue-Ans v1.0 dev questions outside the 500 development questions that
share neither a single-hop question ID nor a supporting paragraph with any of them (641 expected), written in the
format of data/musique-d0 (public: question, 20 paragraphs, sub-question texts; references: answer, aliases, kind,
hop answers and support). Groups: connected components of the 641 through shared single-hop IDs or supporting
paragraphs (322 expected); every question's group is recorded in `groups.json` and used by the bootstrap. The
stricter no-shared-answer subset (548 expected) is listed as a secondary sensitivity set.

    python -I experiments/10-unified/analysis/make_e10_musique.py <musique_ans_v1.0_dev.jsonl> \
        data/musique-d0/dev500.inputs.json.gz data/e10/musique
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def write_gz(path, data):
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw)
    return hashlib.sha256(raw).hexdigest()


def main():
    release, used_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dev = [json.loads(line) for line in release.open()]
    used = {r["id"] for r in json.load(gzip.open(used_path))}
    by = {q["id"]: q for q in dev}
    hops = lambda q: {str(h["id"]) for h in q["question_decomposition"]}
    answers = lambda q: {h["answer"].strip().casefold() for h in q["question_decomposition"]} | {q["answer"].strip().casefold()}
    support = lambda q: {(p["title"], p["paragraph_text"]) for p in q["paragraphs"] if p["is_supporting"]}
    used_h = set().union(*(hops(by[i]) for i in used))
    used_s = set().union(*(support(by[i]) for i in used))
    used_a = set().union(*(answers(by[i]) for i in used))
    primary = sorted((q for q in dev if q["id"] not in used and not hops(q) & used_h and not support(q) & used_s),
                     key=lambda q: q["id"])
    strict = [q["id"] for q in primary if not answers(q) & used_a]
    # connected groups through shared single-hop ids or supporting paragraphs
    parent = {q["id"]: q["id"] for q in primary}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owner = {}
    for q in primary:
        for key in [("h", h) for h in hops(q)] + [("s", s) for s in support(q)]:
            if key in owner:
                parent[find(q["id"])] = find(owner[key])
            else:
                owner[key] = q["id"]
    roots = sorted({find(q["id"]) for q in primary})
    name = {r: f"hops/e10-g{i:03d}" for i, r in enumerate(roots)}
    groups = {q["id"]: name[find(q["id"])] for q in primary}
    inputs = [{"id": q["id"], "question": q["question"],
               "paragraphs": [{k: v for k, v in p.items() if k != "is_supporting"} for p in q["paragraphs"]],
               "decomposition": [h["question"] for h in q["question_decomposition"]]} for q in primary]
    references = {q["id"]: {"answer": q["answer"], "aliases": q["answer_aliases"], "kind": q["id"].split("__")[0],
                            "hops": [{"answer": h["answer"], "support": h["paragraph_support_idx"]}
                                     for h in q["question_decomposition"]]} for q in primary}
    files = {"primary.inputs.json.gz": write_gz(out / "primary.inputs.json.gz", inputs),
             "primary.references.json.gz": write_gz(out / "primary.references.json.gz", references),
             "groups.json": write_gz(out / "groups.json.gz", groups)}
    manifest = {"release_sha256": hashlib.sha256(release.read_bytes()).hexdigest(), "release_rows": len(dev),
                "excluded_development": len(used), "primary": len(primary), "groups": len(roots),
                "strict_no_shared_answer": strict, "strict_count": len(strict), "files": files,
                "generator": "experiments/10-unified/analysis/make_e10_musique.py"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print({k: v for k, v in manifest.items() if k not in ("strict_no_shared_answer",)})


if __name__ == "__main__":
    main()
