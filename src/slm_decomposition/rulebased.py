"""All-deterministic baselines (no machine learning): hand-written rule translators plus the same code solvers.

The traditional approach to the translation tasks: a lexicon and pattern rules turn each sentence into the same
canonical lines the trained translators write, and the existing code solvers answer from them. Rules were written
by reading training stories only; dev is used for checking, test sets only for the final numbers.

- CLUTRR: a name gazetteer with genders (every name in CLUTRR's training stories; CLUTRR draws all its names from one
  pool, so this covers test names too), a kinship lexicon with common synonyms (dad, mom, grandpa, kids ...), and
  patterns for possessives ("Ann's son Bob", "Bob, Ann's son"), pronoun owners ("her son Bob", resolved to the latest
  name of that gender, in the sentence or the 3 earlier ones), copulas ("Bob is Ann's son", "Bob is the son of Ann"),
  "has a son named Bob", marriage, and sibling plurals.
- ProofWriter NatLang: the 8 names and 10 attributes (with simple suffix forms); a sentence that names a person (or
  refers back with he/she) states facts, one per attribute in that person's clause; a sentence without a name states
  one rule, whose conclusion is the last attribute mentioned and whose conditions are the others.

    python -m slm_decomposition.rulebased evaluate --task clutrr --split test3 --output OUT.json
    python -m slm_decomposition.rulebased evaluate --task proofwriter --split test --output OUT.json
"""
import argparse
import json
from pathlib import Path
import re
import time

from . import proofwriter as pw, xtasks
from .clutrr import INVERSE, WORD, word
from .common import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = 3

# ---------------------------------------------------------------- CLUTRR

KIN = {  # surface word -> CLUTRR relation (holder's gender comes from the gazetteer)
    "son": "child", "sons": "child", "daughter": "child", "daughters": "child", "child": "child", "children": "child",
    "kid": "child", "kids": "child", "boy": "child", "girl": "child",
    "father": "inv-child", "dad": "inv-child", "daddy": "inv-child", "papa": "inv-child", "mother": "inv-child",
    "mom": "inv-child", "mommy": "inv-child", "mum": "inv-child", "mama": "inv-child", "parent": "inv-child",
    "parents": "inv-child",
    "husband": "SO", "wife": "SO", "spouse": "SO",
    "brother": "sibling", "brothers": "sibling", "sister": "sibling", "sisters": "sibling", "sibling": "sibling",
    "siblings": "sibling",
    "grandson": "grand", "grandsons": "grand", "granddaughter": "grand", "granddaughters": "grand",
    "grandchild": "grand", "grandchildren": "grand", "grandkid": "grand", "grandkids": "grand",
    "grandfather": "inv-grand", "grandpa": "inv-grand", "granddad": "inv-grand", "grandmother": "inv-grand",
    "grandma": "inv-grand", "granny": "inv-grand", "grandparent": "inv-grand", "grandparents": "inv-grand",
    "son-in-law": "in-law", "daughter-in-law": "in-law", "father-in-law": "inv-in-law",
    "mother-in-law": "inv-in-law",
    "nephew": "un", "nephews": "un", "niece": "un", "nieces": "un", "neice": "un",
    "uncle": "inv-un", "uncles": "inv-un", "aunt": "inv-un", "aunts": "inv-un", "auntie": "inv-un",
}
TOKEN = re.compile(r"[A-Za-z]+(?:-in-law)?|'s\b|'|,|\.|;|!|\?")
ADJ = {"younger", "older", "little", "big", "baby", "only", "oldest", "youngest", "eldest", "elder", "beloved", "dear",
       "favorite", "favourite", "new", "own", "step", "twin", "two", "three", "proud", "loving", "lovely", "sweet",
       "adorable", "other", "wonderful", "beautiful", "lovely", "handsome", "darling", "precious", "newborn", "grown",
       "first", "second", "a", "an", "the"}
LEAD = ADJ | {",", "named", "called", "name", "is", "was", "by", "of", "namely", "who", "whose", "that", "he", "she",
              "has", "had", "just", "recently", "aptly"}
PUNCT = {".", ";", "!", "?"}
MALE, FEMALE = {"he", "him", "his", "himself"}, {"she", "her", "hers", "herself"}
PLURAL_OWNER = {"their"}
NAME_IS = re.compile(r"^(?:His|Her) name is ([A-Z][a-z]+)|^(?:He|She) is (?:named|called) ([A-Z][a-z]+)")


def gazetteer():
    out = {}
    for row in read_json(ROOT / "data/clutrr/train.json.gz"):
        out.update(zip(row["reference"]["people"], row["reference"]["genders"]))
    return out


def _tokens(text):
    return [m.group(0) for m in TOKEN.finditer(text)]


def _latest(names, gender, genders, exclude=()):
    for n in reversed(names):
        if genders.get(n) == gender and n not in exclude:
            return n
    return None


def _kin_facts(toks, earlier, genders):
    """(owner, relation, holder) triples from one tokenised sentence."""
    facts = []
    last_owner = None

    def holders_after(i):
        out, j, limit = [], i + 1, min(len(toks), i + 9)
        while j < limit and toks[j] not in PUNCT:
            if toks[j] in genders:
                out.append(toks[j])
                # coordinated: "Lorenzo and Alvin", "Christina, Rudolph and Ann"
                while j + 2 < len(toks) and toks[j + 1] in (",", "and") and (toks[j + 2] in genders or
                                                                               (toks[j + 2] == "and" and j + 3 < len(toks) and toks[j + 3] in genders)):
                    j += 2 if toks[j + 2] in genders else 3
                    out.append(toks[j])
                return out
            if toks[j].lower() not in LEAD:
                return out
            j += 1
        return out

    def resolve(pronoun, before, exclude):
        g = "male" if pronoun in MALE else "female"
        return _latest(before, g, genders, exclude) or _latest(earlier, g, genders, exclude)

    for i, tok in enumerate(toks):
        rel = KIN.get(tok.lower())
        if rel is None:
            continue
        seen = [x for x in toks[:i] if x in genders]
        holders = holders_after(i)
        j = i - 1
        while j >= 0 and toks[j].lower() in ADJ:
            j -= 1
        owners = []
        if j >= 1 and toks[j] in ("'s", "'") and toks[j - 1] in genders:  # "Ann's son", "Roscoe 'daughter"
            owners, at = [toks[j - 1]], j - 1
        elif j >= 0 and toks[j] in genders and (j + 1 == i or toks[j + 1].lower() in ADJ):  # "Percy wife"
            owners, at = [toks[j]], j
        elif j >= 0 and toks[j].lower() in ("his", "her"):
            before = [x for x in toks[:j] if x in genders]
            o = resolve(toks[j].lower(), before, set(holders))
            owners, at = ([o] if o else []), j
        elif j >= 0 and toks[j].lower() in PLURAL_OWNER:
            owners, at = [x for x in toks[:j] if x in genders and x not in holders], j
        elif j >= 0 and toks[j].lower() == "and" and last_owner:  # "her son Fletcher and daughter Mathilda"
            owners, at = last_owner, j
        if owners:
            if not holders:
                # "Bob, Ann's son" / "Bob is Ann's son" / "She is Ann's daughter"
                k = at - 1
                while k >= 1 and toks[k].lower() in ("one", "of", "the", "who", "is", "was", ",") and toks[k - 1] not in genders:
                    k -= 1
                if k >= 1 and toks[k].lower() in (",", "is", "was", "of") and toks[k - 1] in genders and toks[k - 1] not in owners:
                    holders = [toks[k - 1]]
                elif k >= 0 and toks[k].lower() in ("is", "was"):
                    pron = next((x.lower() for x in toks[:k] if x.lower() in MALE | FEMALE), None)
                    h = resolve(pron, [], set(owners)) if pron else None
                    holders = [h] if h else []
            facts += [(o, rel, h) for o in owners for h in holders if o != h]
            last_owner = owners
            continue
        # "Bob is the son of Ann", "She is the younger sister of Timothy", "Dick is husband of Ann and son of Hubert"
        k = i + 2
        while k < len(toks) and toks[k].lower() in ADJ:
            k += 1
        if i + 1 < len(toks) and toks[i + 1].lower() == "of" and k < len(toks) and toks[k] in genders:
            subj = seen[0] if seen and seen[0] != toks[k] else None
            if subj is None:
                pron = next((x.lower() for x in toks[:i] if x.lower() in MALE | FEMALE), None)
                subj = resolve(pron, [], {toks[k]}) if pron else None
            if subj:
                facts.append((toks[k], rel, subj))
            continue
        # "Ann has a son named Bob", "Pattie and Marshall have a brother named Elza", "He has a sister, Rosella"
        back = [x.lower() for x in toks[max(0, i - 4):i]]
        if any(x in ("has", "had", "have") for x in back) and holders:
            h_at = max(n for n in range(i) if toks[n].lower() in ("has", "had", "have"))
            subjects, k = [], h_at - 1
            if k >= 0 and toks[k].lower() == "and" and seen:
                subjects = [seen[0]]
            else:
                while k >= 0 and toks[k] == ",":
                    k -= 1
                if k >= 0 and toks[k] in genders:
                    subjects.append(toks[k])
                    while k - 2 >= 0 and toks[k - 1] in (",", "and") and toks[k - 2] in genders:
                        k -= 2
                        subjects.append(toks[k])
            subjects = [x for x in subjects if x not in holders]
            if not subjects:
                pron = next((x.lower() for x in toks[:i] if x.lower() in MALE | FEMALE), None)
                s = resolve(pron, [], set(holders)) if pron else None
                subjects = [s] if s else []
            facts += [(s, rel, h) for s in subjects for h in holders if s != h]
            if len(subjects) > 1 and rel in ("child", "inv-child", "sibling", "grand", "inv-grand", "un", "inv-un"):
                facts += [(a, "sibling", b) for a, b in zip(subjects, subjects[1:])]
            last_owner = subjects
            continue
        # "Bob and Carl are brothers"
        if rel == "sibling" and tok.lower().endswith("s") and len(seen) >= 2:
            facts.append((seen[-2], rel, seen[-1]))
            continue
        if seen and holders and seen[-1] not in holders:
            facts += [(seen[-1], rel, h) for h in holders]
            last_owner = [seen[-1]]
    # plural kin with several holders: "her brothers Lorenzo and Alvin" (siblings), "their parents Myrtle and Ernest"
    for i, tok in enumerate(toks):
        rel = KIN.get(tok.lower())
        if rel and tok.lower().endswith("s"):
            hs = holders_after(i)
            if len(hs) > 1:
                if rel in ("sibling", "child", "grand"):
                    facts += [(a, "sibling", b) for a, b in zip(hs, hs[1:])]
                elif rel == "inv-child" and len(hs) == 2 and genders.get(hs[0]) != genders.get(hs[1]):
                    facts.append((hs[0], "SO", hs[1]))
    return facts


def clutrr_translate(sentence, context, genders):
    """Canonical relation lines ('B is A's w.', both directions) for one sentence, or 'None'."""
    earlier = [t for s in context for t in _tokens(s) if t in genders]
    toks = _tokens(sentence)
    facts = _kin_facts(toks, earlier, genders)
    m = NAME_IS.match(sentence)
    if m and context:
        # "Louella has a son. His name is Nelson.": the kin phrase of the previous sentence gets this name
        name = m.group(1) or m.group(2)
        prev = _tokens(context[-1])
        for i, tok in enumerate(prev):
            rel = KIN.get(tok.lower())
            if rel:
                owner = next((x for x in prev[:i] if x in genders), None)
                if owner is None:
                    pron = next((x.lower() for x in prev[:i] if x.lower() in MALE | FEMALE), None)
                    owner = _latest([t for s in context[:-1] for t in _tokens(s) if t in genders],
                                    "male" if pron in MALE else "female", genders) if pron else None
                if owner and name in genders and owner != name:
                    facts.append((owner, rel, name))
                break
    low = [x.lower() for x in toks]
    if "married" in low or "marry" in low:
        named = [x for x in toks if x in genders]
        if len(named) >= 2 and genders[named[0]] != genders[named[1]] and not any(f[1] == "SO" for f in facts):
            facts.append((named[0], "SO", named[1]))
    lines = []
    for a, rel, b in facts:
        if a not in genders or b not in genders or a == b:
            continue
        lines.append(f"{b} is {a}'s {xtasks.spell(word(rel, genders[b]))}.")
        lines.append(f"{a} is {b}'s {xtasks.spell(word(INVERSE[rel], genders[a]))}.")
    return "\n".join(dict.fromkeys(lines)) or "None"


def clutrr_story(row, genders):
    sentences = [s for s, _, _ in xtasks.segment(row["document"])]
    return [clutrr_translate(s, sentences[max(0, i - CONTEXT):i], genders) for i, s in enumerate(sentences)]


# ---------------------------------------------------------------- ProofWriter

ATTRS = ("big", "blue", "cold", "green", "kind", "nice", "red", "rough", "round", "young")
ATTR_RE = {a: re.compile(rf"\b{a}(?:ness|ly|er|est|dish|ish)?\b", re.I) for a in ATTRS}
NAME_RE = {n: re.compile(rf"\b{n}\b") for n in pw.NAMES}
CLAUSE = re.compile(r"[;]|\bbut\b|\bwhile\b|\bwhereas\b")


def pw_translate(sentence, context):
    """Canonical lines for one crowd sentence: facts if it names a person (or he/she refers back), else one rule."""
    def mentions(text):
        found = []
        for a, rx in ATTR_RE.items():
            for m in rx.finditer(text):
                found.append((m.start(), a))
        return [a for _, a in sorted(found)]

    named = [(m.start(), n) for n, rx in NAME_RE.items() for m in rx.finditer(sentence)]
    if not named and re.search(r"\b(he|she|his|her)\b", sentence, re.I):
        last = None
        for s in context:
            for n, rx in NAME_RE.items():
                for m in rx.finditer(s):
                    last = n
        if last:
            named = [(0, last)]
    if named:
        facts = []
        cuts = sorted(p for p, _ in named)
        for k, (pos, name) in enumerate(sorted(named)):
            end = cuts[k + 1] if k + 1 < len(cuts) else len(sentence)
            start = 0 if k == 0 else pos
            for a in mentions(sentence[start:end]):
                facts.append(f"{name} is {a}.")
        return "\n".join(dict.fromkeys(facts)) or "None"
    attrs = list(dict.fromkeys(mentions(sentence)))
    if len(attrs) < 2:
        return "None"
    head, conds = attrs[-1], attrs[:-1]
    return f"If someone is {' and '.join(sorted(conds))} then they are {head}."


def pw_theory(row):
    s = row["sentences"]
    return [pw_translate(x, s[max(0, i - CONTEXT):i]) for i, x in enumerate(s)]


# ---------------------------------------------------------------- evaluation

def evaluate(task, split):
    if task == "clutrr":
        rows = read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz") if split != "train" else read_json(ROOT / "data/clutrr/train.json.gz")
        refs = read_json(ROOT / f"data/clutrr/{split}.references.json.gz") if split != "train" else {r["id"]: r["reference"] for r in rows}
        started = time.perf_counter()
        genders = gazetteer()
        setup = time.perf_counter() - started
        right, steps_right, steps, per_k, outputs = 0, 0, 0, {}, []
        started = time.perf_counter()
        for row in rows:
            texts = clutrr_story(row, genders)
            got, _ = xtasks.clutrr_solve(texts, row["question"])
            ok = got in (refs[row["id"]]["answer"], xtasks.spell(refs[row["id"]]["answer"]))
            right += ok
            k = refs[row["id"]].get("k", row.get("k"))
            per_k.setdefault(k, []).append(ok)
            outputs.append({"id": row["id"], "texts": texts})
        seconds = time.perf_counter() - started
        for row, out in zip(rows, outputs):  # step accuracy (not timed)
            _, gold = xtasks.clutrr_gold(row["document"], refs[row["id"]])
            world = ["\n".join(gs) for gs in gold if gs]
            for text, g in zip(out["texts"], gold):
                steps += 1
                steps_right += xtasks.relations_correct(text, g, world)
        by = {f"k={k}": sum(v) / len(v) for k, v in sorted(per_k.items())}
        n = len(rows)
    else:
        rows = read_json(ROOT / f"data/proofwriter/{split}.inputs.json.gz")
        refs = read_json(ROOT / f"data/proofwriter/{split}.references.json.gz")
        setup = 0.0
        marks, per_d, steps, steps_right, outputs = [], {}, 0, 0, []
        started = time.perf_counter()
        for row in rows:
            texts = pw_theory(row)
            got, _ = pw.solve(texts, row["questions"])
            ref = refs[row["id"]]
            for q in row["questions"]:
                ok = got[q["id"]] == ref["answers"][q["id"]]
                marks.append(ok)
                per_d.setdefault(ref["depth"][q["id"]], []).append(ok)
            outputs.append({"id": row["id"], "texts": texts})
        seconds = time.perf_counter() - started
        for row, out in zip(rows, outputs):
            for text, g in zip(out["texts"], refs[row["id"]]["gold"]):
                steps += 1
                steps_right += pw.lines_correct(text, g)
        right, n = sum(marks), len(marks)
        by = {f"depth={d}": sum(v) / len(v) for d, v in sorted(per_d.items())}
    code_bytes = Path(__file__).stat().st_size
    return {"task": task, "split": split, "n": n, "accuracy": right / n, "by": by, "steps": steps,
            "step_accuracy": steps_right / steps, "problems": len(rows), "seconds_total": seconds,
            "ms_per_problem": 1000 * seconds / len(rows), "setup_seconds": setup, "code_bytes": code_bytes,
            "outputs": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--task", choices=("clutrr", "proofwriter"), required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.task, args.split)
    summary = {k: v for k, v in result.items() if k != "outputs"}
    print(json.dumps(summary, indent=1))
    if args.output:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
