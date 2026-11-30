"""CLUTRR-style kinship stories of any chain length, built from CLUTRR's crowd-written templates.

Source (CC-BY-NC 4.0, Sinha et al., EMNLP 2019): github.com/facebookresearch/clutrr, branch `develop`
at commit 4f65217e. The Amazon Mechanical Turk templates (`clutrr/templates/amt/{train,test}.json`)
paraphrase relation paths of length 1-3; the train and test pools share no template, so the test
wording is never seen in training. Names come from `clutrr/names.csv`; the composition rules from
`clutrr/store/rules_store.yaml`, minus two that are not sound (below).

A story is a chain ENT_0 -r1-> ENT_1 -r2-> ... -rk-> ENT_k, where (A, r, B) means "B is A's r". The
chain is split into chunks of 1-3 relations; each chunk is one template filled with names, and the
chunks are shuffled. The question asks how ENT_k is related to ENT_0; the answer is the left-to-right
composition of the chain, balanced over the relation types reachable at each length. Each chunk keeps
its gold relations, so translation can be scored per chunk.

Template filter. About a fifth of the crowd templates state a relation backwards ("ENT_1 likes to hang
out with his nephew ENT_0" filed under ENT_1 = ENT_0's nephew). A template is kept only if (1) both of
CLUTRR's own LLM checks (`{split}_text-davinci-003_v1.3.csv` and `{split}_google-flan-t5-xl_v1.3.csv`,
column `is_correct`) accept it and (2) every possessive relation phrase in it ("X's son Y", "his son Y")
agrees with the relations its chain implies. Names: the 300 most frequent names per gender in
`names.csv` that occur with one gender only, minus a few that read as words or places (NOT_NAMES).

    python -m slm_decomposition.clutrr          # writes data/clutrr (needs the source checkout)
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path

import yaml

from .common import read_json, sha256, write_json
from .panels import write_gz

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = Path(os.environ.get("SLM_EXTERNAL", Path.home() / "SLMsDecomposition-runs" / "external"))
SOURCE = EXTERNAL / "clutrr-develop" / "clutrr"
SOURCE_COMMIT = "4f65217eee495b7e7ef6262f6916487e3e4d62c7"
OUT = ROOT / "data" / "clutrr"

# Abstract relation -> (word for a male target, word for a female target); CLUTRR spells "neice".
WORDS = {
    "child": ("son", "daughter"), "inv-child": ("father", "mother"), "SO": ("husband", "wife"),
    "sibling": ("brother", "sister"), "grand": ("grandson", "granddaughter"),
    "inv-grand": ("grandfather", "grandmother"), "in-law": ("son-in-law", "daughter-in-law"),
    "inv-in-law": ("father-in-law", "mother-in-law"), "un": ("nephew", "neice"), "inv-un": ("uncle", "aunt"),
}
WORD = {word: (rel, gender) for rel, pair in WORDS.items() for word, gender in zip(pair, ("male", "female"))}
ANSWERS = sorted(WORD)
# CLUTRR's (child, inv-un) -> sibling and (child, inv-grand) -> inv-child are left out: a child's
# uncle may be a sibling-in-law, and a child's grandparent may be a parent-in-law.
UNSOUND = {("child", "inv-un"), ("child", "inv-grand")}
INVERSE = {"child": "inv-child", "inv-child": "child", "grand": "inv-grand", "inv-grand": "grand", "un": "inv-un",
           "inv-un": "un", "in-law": "inv-in-law", "inv-in-law": "in-law", "SO": "SO", "sibling": "sibling"}
NAMES_PER_GENDER = 300
NOT_NAMES = {"Green", "King", "Major", "Missouri", "Will", "May"}  # read as words or places in a story
CHECKERS = ("text-davinci-003", "google-flan-t5-xl")

SPLITS = {  # name: (template pool, chain lengths, stories per length)
    "train": ("train", (2, 3), 1000),
    "dev": ("test", (2, 3, 4, 6, 8, 10, 12, 16, 20), 100),
    "test": ("test", (2, 3, 4, 6, 8, 10, 12, 16, 20), 200),
}


def load_rules(source=SOURCE):
    rules = yaml.safe_load((source / "store" / "rules_store.yaml").read_text())["compositional"]["family"]
    return {a: {b: c for b, c in row.items() if (a, b) not in UNSOUND} for a, row in rules.items()}


def load_names(source=SOURCE):
    counts = {}
    with open(source / "names.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            counts.setdefault(row["name"], {})[row["gender"]] = int(row["count"])
    names = {}
    for gender, code in (("male", "M"), ("female", "F")):
        single = [(n, c[code]) for n, c in counts.items() if set(c) == {code} and n.isalpha() and n not in NOT_NAMES]
        names[gender] = sorted(n for n, _ in sorted(single, key=lambda x: (-x[1], x[0]))[:NAMES_PER_GENDER])
    return names


def relation_between(rels, genders, i, j, rules):
    """Abstract relation and word for 'ENT_j is ENT_i's ...' along a chunk's chain, or None."""
    lo, hi = min(i, j), max(i, j)
    current = None
    for r in rels[lo:hi]:
        current = r if current is None else rules.get(current, {}).get(r)
        if current is None:
            return None
    if i < j:
        return word(current, genders[j])
    return word(INVERSE[current], genders[j])


PHRASE = re.compile(r"(ENT_(\d+)_\w+?)'s ((?:grand)?(?:son|daughter|father|mother)(?:-in-law)?|husband|wife|brother|sister|"
                    r"uncle|aunt|nephew|neice|niece),? (?:named |called )?ENT_(\d+)_")
PRONOUN = re.compile(r"\b(?:his|her) ((?:grand)?(?:son|daughter|father|mother)(?:-in-law)?|husband|wife|brother|sister|"
                     r"uncle|aunt|nephew|neice|niece),? (?:named |called )?ENT_(\d+)_")


def consistent(template, rels, genders, rules):
    """No possessive phrase in the template contradicts the relations its chain implies."""
    claims = [(int(m.group(2)), m.group(3), int(m.group(4))) for m in PHRASE.finditer(template)]
    for m in PRONOUN.finditer(template):
        before = [int(x) for x in re.findall(r"ENT_(\d+)_", template[:m.start()]) if int(x) != int(m.group(2))]
        if before:
            claims.append((before[-1], m.group(1), int(m.group(2))))
    for i, w, j in claims:
        w = "neice" if w == "niece" else w
        expected = relation_between(rels, genders, i, j, rules) if i != j else None
        if i == j or (expected is not None and expected != w):
            return False
    return True


def load_pools(rules, source=SOURCE):
    """Templates per split that pass both LLM checks and the possessive check; also returns counts."""
    pools, report = {}, {}
    for split in ("train", "test"):
        raw = json.loads((source / "templates" / "amt" / f"{split}.json").read_text())
        verdicts = {}
        for checker in CHECKERS:
            with open(source / "templates" / "amt" / f"{split}_{checker}_v1.3.csv", newline="") as handle:
                for row in csv.DictReader(handle):
                    verdicts.setdefault(row["template"], []).append(row["is_correct"] == "True")
        pool, counts = {}, {"all": 0, "llm_checks": 0, "possessive": 0}
        for key, by_gender in raw.items():
            words = re.findall(r"[a-z]+-in-law|[a-z]+", key)
            rels = [WORD[w][0] for w in words]
            for gkey, templates in by_gender.items():
                genders = gkey.split("-")
                for template in templates:
                    counts["all"] += 1
                    if verdicts.get(template) != [True, True]:
                        continue
                    counts["llm_checks"] += 1
                    if not consistent(template, rels, genders, rules):
                        continue
                    counts["possessive"] += 1
                    pool.setdefault(key, {}).setdefault(gkey, []).append(template)
        pools[split], report[split] = pool, counts
    return pools, report


def load_source(source=SOURCE):
    rules = load_rules(source)
    pools, report = load_pools(rules, source)
    return rules, load_names(source), pools, report


def word(rel, gender):
    return WORDS[rel][0 if gender == "male" else 1]


def sample_chain(rng, rules, k, target=None):
    """Abstract relations r1..rk and genders g0..gk whose left-to-right composition is defined
    (and equals `target` when given)."""
    for _ in range(20000):
        genders = [rng.choice(("male", "female"))]
        rels, current = [], None
        for i in range(k):
            options = sorted(rules) if current is None else sorted(rules.get(current, {}))
            if i < k - 1:  # the composition must stay extendable until the last relation
                options = [r for r in options if (r if current is None else rules[current][r]) in rules]
            elif target is not None:  # the last relation lands on the target
                options = [r for r in options if (r if current is None else rules[current][r]) == target]
            if not options:
                break
            rel = rng.choice(options)
            gender = ("female" if genders[-1] == "male" else "male") if rel == "SO" else rng.choice(("male", "female"))
            rels.append(rel)
            genders.append(gender)
            current = rel if current is None else rules[current][rel]
        if len(rels) == k and (target is None or current == target):
            return rels, genders, current
    raise RuntimeError(f"No chain of length {k}")


def chunkings(k, rng):
    """Random ways to split k relations into consecutive chunks of 1-3, tried in random order."""
    def ways(n):
        if n == 0:
            return [[]]
        return [[size] + rest for size in (1, 2, 3) if size <= n for rest in ways(n - size)]
    options = ways(k) if k <= 12 else None
    if options is not None:
        rng.shuffle(options)
        yield from options
        return
    for _ in range(200):  # long chains: sample instead of listing every split
        sizes, left = [], k
        while left:
            sizes.append(rng.choice([s for s in (1, 2, 3) if s <= left]))
            left -= sizes[-1]
        yield sizes


def reachable(rules, k, rng, tries=4000):
    return sorted({sample_chain(rng, rules, k)[2] for _ in range(tries)})


def make_story(rng, rules, names, pool, k, targets):
    goal = rng.choice(targets)
    for _ in range(200):
        rels, genders, target = sample_chain(rng, rules, k, goal)
        words = [word(r, g) for r, g in zip(rels, genders[1:])]
        for sizes in chunkings(k, rng):
            chunks, start, ok = [], 0, True
            for size in sizes:
                key = "-".join(words[start:start + size])
                gkey = "-".join(genders[start:start + size + 1])
                options = pool.get(key, {}).get(gkey)
                if not options:
                    ok = False
                    break
                chunks.append((start, size, rng.choice(sorted(options))))
                start += size
            if ok:
                break
        else:
            continue
        people = []
        for g in genders:
            people.append(rng.choice([n for n in names[g] if n not in people]))
        pieces = []
        for start, size, template in chunks:
            text = template
            for j in range(size + 1):
                text = text.replace(f"ENT_{j}_{genders[start + j]}", people[start + j])
            if "ENT_" in text:
                raise ValueError(f"Unfilled placeholder in {template!r}")
            edges = [[people[start + j], words[start + j], people[start + j + 1]] for j in range(size)]
            text = " ".join(text.split())
            if not re.search(r"[.!?][\"')]*$", text):  # 9% of crowd templates end without a full stop
                text += "."
            pieces.append({"text": text, "edges": edges, "template": template})
        rng.shuffle(pieces)
        answer = word(target, genders[-1])
        return {"people": people, "genders": genders, "relations": rels, "words": words,
                "chunks": pieces, "query": [people[0], people[-1]], "answer": answer}
    raise RuntimeError(f"No templated story of length {k}")


def question(story):
    a, b = story["query"]
    return f"How is {b} related to {a}? ({b} is {a}'s what?)"


def compose(edges, query, rules):
    """Solve from canonical edges: follow (A, word, B) from the query's first person to its second."""
    step = {}
    for a, w, b in edges:
        step.setdefault(a, []).append((WORD[w][0], b))
    frontier, seen = [(query[0], None)], {query[0]}
    while frontier:
        nxt = []
        for person, rel in frontier:
            for r, other in step.get(person, []):
                if other in seen:
                    continue
                composed = r if rel is None else rules.get(rel, {}).get(r)
                if composed is None:
                    continue
                if other == query[1]:
                    return composed
                seen.add(other)
                nxt.append((other, composed))
        frontier = nxt
    return None


def build(split, seed_base, rules, names, pools, spec=None):
    """`spec` (pool, lengths, stories per length) overrides SPLITS[split], e.g. for held-out training stories."""
    pool_name, lengths, per = spec or SPLITS[split]
    rows = []
    for k in lengths:
        targets = reachable(rules, k, random.Random(f"reachable|{k}"))
        for i in range(per):
            seed = int(hashlib.sha256(f"clutrr|{split}|{seed_base}|{k}|{i}".encode()).hexdigest()[:12], 16)
            story = make_story(random.Random(seed), rules, names, pools[pool_name], k, targets)
            ident = "cl-" + hashlib.sha256(f"{split}|{k}|{i}|{seed}".encode()).hexdigest()[:20]
            gender_of = dict(zip(story["people"], story["genders"]))
            solved = compose([e for c in story["chunks"] for e in c["edges"]], story["query"], rules)
            if word(solved, gender_of[story["query"][1]]) != story["answer"]:
                raise AssertionError(f"Gold edges do not solve to the answer for {ident}")
            rows.append({"id": ident, "k": k, "document": " ".join(c["text"] for c in story["chunks"]),
                         "question": question(story), "reference": story})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    rules, names, pools, report = load_source(args.source)
    print("templates kept:", json.dumps(report))
    OUT.mkdir(parents=True, exist_ok=True)
    files, counts = {}, {}
    for split in SPLITS:
        rows = build(split, 0, rules, names, pools)
        if split == "train":
            write_gz(OUT / "train.json.gz", rows)
            files["train.json.gz"] = sha256(OUT / "train.json.gz")
        else:
            write_gz(OUT / f"{split}.inputs.json.gz",
                     [{"id": r["id"], "k": r["k"], "document": r["document"], "question": r["question"]} for r in rows])
            write_gz(OUT / f"{split}.references.json.gz", {r["id"]: dict(r["reference"], k=r["k"]) for r in rows})
            for name in (f"{split}.inputs.json.gz", f"{split}.references.json.gz"):
                files[name] = sha256(OUT / name)
        counts[split] = {str(k): sum(r["k"] == k for r in rows) for k in SPLITS[split][1]}
    documents = {split: {r["document"] for r in read_rows(split)} for split in SPLITS}
    if documents["train"] & (documents["dev"] | documents["test"]) or documents["dev"] & documents["test"]:
        raise AssertionError("Splits share a story")
    write_json(OUT / "manifest.json", {
        "source": {"repository": "https://github.com/facebookresearch/clutrr", "branch": "develop",
                   "commit": SOURCE_COMMIT, "license": "CC-BY-NC 4.0",
                   "files": {p: sha256(args.source / p) for p in (
                       "templates/amt/train.json", "templates/amt/test.json", "names.csv", "store/rules_store.yaml",
                       *(f"templates/amt/{s}_{c}_v1.3.csv" for s in ("train", "test") for c in CHECKERS))}},
        "unsound_rules_removed": sorted(map(list, UNSOUND)), "templates": report,
        "names_per_gender": NAMES_PER_GENDER, "splits": {s: list(v[:2]) for s, v in SPLITS.items()},
        "counts": counts, "files": files,
    })
    print(json.dumps(counts))


def read_rows(split):
    if split == "train":
        return read_json(OUT / "train.json.gz")
    return read_json(OUT / f"{split}.inputs.json.gz")


if __name__ == "__main__":
    main()
