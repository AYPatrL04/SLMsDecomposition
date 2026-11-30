"""Plan Section 37 (R1): the derivation behind a CLUTRR answer.

`clutrr_path` is `xtasks.clutrr_solve` with provenance: the same search in the same order, returning also the indices
of the sentences whose relations the answer was composed from, plus the sentence that gave the target's gender (the
answer's word depends on it). `xtasks.py` is frozen by hash for the hybrid tests (plan Sections 27 and 36), so this
lives in its own module; `check` compares its answers with `clutrr_solve` and must find no difference.
"""
from collections import defaultdict

from .clutrr import INVERSE, WORD, word
from .xtasks import QUERY, RULES, clutrr_solve, read_relations


def clutrr_path(texts, question):
    """(answer, status, path): as clutrr_solve, with path = sorted sentence indices the derivation used ([] if none)."""
    m = QUERY.match(question)
    if not m:
        return None, "bad_question", []
    target, source = m.group(1), m.group(2)
    edges, genders, gender_from = defaultdict(list), {}, {}
    for i, text in enumerate(texts):
        facts = read_relations(text)
        if facts is None:
            return None, "malformed_statement", []
        for a, w, b in facts:
            rel, g = WORD[w]
            genders[b] = g
            gender_from[b] = i
            if rel == "SO":
                if a not in genders:
                    genders[a] = "male" if g == "female" else "female"
                    gender_from[a] = i
            edges[a].append((rel, b, i))
            edges[b].append((INVERSE[rel], a, i))
    start = (source, None)
    frontier, seen, parent = [start], {start}, {start: None}
    while frontier:
        nxt = []
        for node in frontier:
            person, rel = node
            for r, other, i in edges.get(person, []):
                composed = r if rel is None else RULES.get(rel, {}).get(r)
                if composed is None or (other, composed) in seen or other == source:
                    continue
                if other == target:
                    if target not in genders:
                        return None, "unknown_gender", []
                    used, n = {i, gender_from[target]}, node
                    while parent[n] is not None:
                        n, j = parent[n]
                        used.add(j)
                    return word(composed, genders[target]), "solved", sorted(used)
                seen.add((other, composed))
                parent[(other, composed)] = (node, i)
                nxt.append((other, composed))
        frontier = nxt
    return None, "unsolved", []


def check(stories):
    """stories: iterable of (texts, question). Returns the number whose answer or status differs from clutrr_solve."""
    return sum(clutrr_path(t, q)[:2] != clutrr_solve(t, q) for t, q in stories)
