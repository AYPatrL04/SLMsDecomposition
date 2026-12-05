"""E10 split check: overlap between unused MuSiQue-Ans dev questions and the 500 used in development.

Counts questions sharing a single-hop question ID, a supporting paragraph or an answer with the 500, and the
connected groups that shared single-hop questions (and paragraphs) form. Reads the downloaded release; run it
with `python -I` and the release path as an argument (FUTURE_EXPERIMENTS.md, E10):

    python -I experiments/10-unified/analysis/e10_musique_overlap.py <musique_ans_v1.0_dev.jsonl> \
        data/musique-d0/dev500.inputs.json.gz runs/local/future-e1/manifest.json
"""
import gzip, json, sys
from collections import defaultdict
dev_path, used_path, e1_manifest = sys.argv[1:4]
dev = [json.loads(l) for l in open(dev_path)]
used_rows = json.load(gzip.open(used_path))
used = {r["id"] for r in used_rows}
man = json.load(open(e1_manifest))
fit = {i.split("/")[-1] for i in man["fit"]}; ass = {i.split("/")[-1] for i in man["assessment"]}
by = {q["id"]: q for q in dev}
def hops(q): return {str(h["id"]) for h in q["question_decomposition"]}
def answers(q): return {h["answer"].strip().casefold() for h in q["question_decomposition"]} | {q["answer"].strip().casefold()}
def support(q): return {(p["title"], p["paragraph_text"]) for p in q["paragraphs"] if p["is_supporting"]}
print("dev", len(dev), "used", len(used & set(by)), "fit", len(fit & set(by)), "assessment", len(ass & set(by)))
fit_h = set().union(*(hops(by[i]) for i in fit))
print("assessment sharing a single-hop id with fit:", sum(bool(hops(by[i]) & fit_h) for i in ass))
used_h = set().union(*(hops(by[i]) for i in used)); used_a = set().union(*(answers(by[i]) for i in used)); used_s = set().union(*(support(by[i]) for i in used))
rest = [q for q in dev if q["id"] not in used]
clean = [q for q in rest if not hops(q) & used_h]
strict = [q for q in clean if not support(q) & used_s]
stricter = [q for q in strict if not answers(q) & used_a]
print("unused", len(rest), "clean by hop id", len(clean), "+ no shared supporting paragraph", len(strict), "+ no shared answer", len(stricter))
def components(qs, key):
    parent = {q["id"]: q["id"] for q in qs}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    owner = {}
    for q in qs:
        for k in key(q):
            if k in owner: parent[find(q["id"])] = find(owner[k])
            else: owner[k] = q["id"]
    groups = defaultdict(int)
    for q in qs: groups[find(q["id"])] += 1
    sizes = sorted(groups.values(), reverse=True)
    return len(groups), sizes[:5]
for name, qs in (("clean", clean), ("clean+support", strict), ("all unused", rest)):
    print(name, "components by hop id:", components(qs, hops), "| by hop id or supporting paragraph:", components(qs, lambda q: hops(q) | {str(s) for s in support(q)}))
