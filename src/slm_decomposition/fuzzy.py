"""Phase 2 wording tiers with gold sentence alignments, and the T1a sentence-level test.

Each two-chain case comes from the ladder generator (``panels.make_case``) and is rendered in three
tiers (experiment plan, Section 13.6):

- F0: the current templates ("Ava has 7 mugs more than Logan."), one statement per line.
- F1: varied comparatives and syntax ("Ava is 7 mugs short of Logan", "Ava's mugs outnumber
  Logan's by 7", passive forms, numbers as words), shuffled, as one paragraph.
- F2: F1 plus discourse: pronouns, two facts in one sentence, filler and distractor sentences,
  units left implicit, and chain order partly kept (which is what makes pronouns possible).

Every sentence carries its gold canonical statements, so translation is scored per sentence. The
constructions in HELD_OUT never appear in training passages ("unseen wording").

``python -m slm_decomposition.fuzzy`` writes data/phase2: development panels for T1a, the
sentence-level test (plan, Section 13.13) and the short-chain training passages, with a manifest of
SHA-256 hashes. The sentence test and the panels share no case with each other, with training, with
the ladder panels or with the study data (same duplicate keys as ``panels.signatures``).
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from .panels import SIGNS, UNITS, existing_signatures, make_case, signatures, write_gz
from .source_check import parse_fact, query, solve_source

CONTEXT = 3  # earlier sentences shown with each sentence (pronouns and implicit units look back one)
PER_STRATUM = 300  # sentence-test items per stratum: a 99% rate then has a 95% interval of about +-1.1 points
NUMBER_WORDS_RATE = 0.25
F0_SHARE = 0.2  # share of F1/F2 sentences and questions that keep an F0 form
PRONOUN_RATE = 0.6
IMPLICIT_RATE = 0.3
MERGE_RATE = 0.15
FILLER_RATE = 0.1
DISTRACTOR_RATE = 0.1
TIERS = ("F0", "F1", "F2")

PANELS = {"D8": ((8, 8), 128), "D16": ((16, 16), 128), "D32": ((32, 32), 64)}  # development only
SENTENCE_DEPTHS = (8, 8)
TRAIN_PASSAGES = 1024
TRAIN_DEPTH = (1, 4)  # updates per operand, as the short training parents
TRAIN_TIER_SHARE = {"F0": 0.1, "F1": 0.4, "F2": 0.5}

# Gender for pronouns. Names missing from both sets (Avery, Harper, Logan) never become pronouns.
FEMALE = frozenset((
    "Emma", "Sophia", "Olivia", "Ava", "Mia", "Isabella", "Abigail", "Emily", "Charlotte", "Amelia",
    "Evelyn", "Elizabeth", "Sofia", "Ella", "Scarlett", "Grace", "Chloe", "Victoria", "Lily", "Hannah",
    "Mila", "Layla", "Natalie", "Lucy", "Zoe", "Nora", "Hazel", "Aria", "Stella", "Violet", "Aurora",
    "Ruby", "Alice", "Clara",
))
MALE = frozenset((
    "John", "Michael", "William", "James", "Alexander", "Daniel", "Matthew", "Joseph", "David",
    "Andrew", "Christopher", "Joshua", "Nicholas", "Ryan", "Benjamin", "Samuel", "Jackson", "Nathan",
    "Jonathan", "Elijah", "Christian", "Liam", "Jacob", "Mason", "Henry", "Ethan", "Aiden", "Lucas",
    "Owen", "Caleb", "Isaac", "Leo", "Julian", "Aaron", "Adam",
))

# Relation constructions: polarity (+1: the subject has more), template, template without the unit
# (None when the sentence would not read naturally without it), tier. Placeholders: {S} subject,
# {Sp} subject possessive, {O} other person, {Op} other possessive, {n} amount, {U} unit.
RELATIONS = {
    "more_than": (1, "{S} has {n} {U} more than {O}.", "{S} has {n} more than {O}.", "F0"),
    "fewer_than": (-1, "{S} has {n} {U} fewer than {O}.", "{S} has {n} fewer than {O}.", "F0"),
    "less_than": (-1, "{S} has {n} {U} less than {O}.", "{S} has {n} less than {O}.", "F0"),
    "more_does": (1, "{S} has {n} more {U} than {O} does.", "{S} has {n} more than {O} does.", "F1"),
    "fewer_does": (-1, "{S} has {n} fewer {U} than {O} does.", "{S} has {n} fewer than {O} does.", "F1"),
    "owns_more": (1, "{S} owns {n} more {U} than {O}.", "{S} owns {n} more than {O}.", "F1"),
    "short_of": (-1, "{S} is {n} {U} short of {O}.", "{S} is {n} short of {O}.", "F1"),
    "behind": (-1, "{S} is {n} {U} behind {O}.", "{S} is {n} behind {O}.", "F1"),
    "ahead_of": (1, "{S} is {n} {U} ahead of {O}.", "{S} is {n} ahead of {O}.", "F1"),
    "outnumber": (1, "{Sp} {U} outnumber {Op} by {n}.", None, "F1"),
    "exceeds": (1, "{Sp} collection of {U} exceeds {Op} by {n}.", "{Sp} collection exceeds {Op} by {n}.", "F1"),
    "outnumbered_by": (-1, "{Sp} {U} are outnumbered by {Op} by {n}.", None, "F1"),
    "exceeded_by": (-1, "{Sp} {U} are exceeded by {Op} by {n}.", None, "F1"),
    "extra": (1, "{S} has {n} extra {U} compared with {O}.", "{S} has {n} extra compared with {O}.", "F1"),
    # Held out from training. "to_match" says "more" although the subject has fewer.
    "to_match": (-1, "{S} would need {n} more {U} to match {O}.", "{S} would need {n} more to match {O}.", "F1"),
    "lacks": (-1, "Compared with {O}, {S} lacks {n} {U}.", "Compared with {O}, {S} lacks {n}.", "F1"),
    "surplus": (1, "{S} has a surplus of {n} {U} over {O}.", "{S} has a surplus of {n} over {O}.", "F1"),
}
# Stated amounts: template, template without the unit, tier.
ANCHORS = {
    "has": ("{S} has {n} {U}.", "{S} has {n}.", "F0"),
    "owns": ("{S} owns {n} {U}.", None, "F1"),
    "there_are": ("There are {n} {U} that belong to {S}.", None, "F1"),
    "count_is": ("{Sp} count of {U} is {n}.", "{Sp} count is {n}.", "F1"),
    "total": ("In total, {S} keeps {n} {U}.", None, "F1"),  # held out
}
# Questions: polarity (+1 asks A minus B), template, tier. {Ap}/{Bp} are possessives.
QUESTIONS = {
    "q_canonical_more": (1, "How many {U} does {A} have more than {B}?", "F0"),
    "q_canonical_less": (-1, "How many {U} does {A} have less than {B}?", "F0"),
    "q_more": (1, "How many more {U} does {A} have than {B}?", "F1"),
    "q_fewer": (-1, "How many fewer {U} does {A} have than {B}?", "F1"),
    "q_exceed": (1, "By how many {U} does {Ap} count exceed {Bp}?", "F1"),
    "q_compared": (1, "Compared with {B}, how many more {U} does {A} have?", "F1"),
    "q_short": (-1, "How many {U} short of {B} is {A}?", "F1"),  # held out
}
HELD_OUT = frozenset(("to_match", "lacks", "surplus", "total", "q_short"))
FILLERS = (
    "{S} likes to keep things tidy.",
    "Everyone met at {Sp} house on Saturday.",
    "It took the whole afternoon to count everything.",
    "{S} said the counting was easy.",
    "Nobody remembered who had started the count.",
    "The friends compared notes after lunch.",
    "{S} wrote everything down in a notebook.",
    "They agreed to check the numbers again next week.",
)
DISTRACTORS = ("{S} also has {n} {U}.", "{S} keeps {n} {U} as well.")
CONNECTORS = (", and ", ", while ")
SEGMENT = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")

TRANSLATE = (
    "Rewrite the sentence as canonical statements, one per line. For a stated amount write "
    "'<name> has <number> <unit>.' For a comparison write '<name> has <number> <unit> more than "
    "<name>.' or '<name> has <number> <unit> fewer than <name>.' Use digits and write the unit out. "
    "Use the earlier sentences only to resolve pronouns and missing units. Write 'None' if the "
    "sentence states no amount."
)
TRANSLATE_QUESTION = (
    "Rewrite the question as 'How many <unit> does <name> have more than <name>?' or "
    "'How many <unit> does <name> have less than <name>?', keeping its meaning."
)

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen").split()
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def number_words(n):
    if not 0 <= n < 200:
        raise ValueError(n)
    if n >= 100:
        return "one hundred" + (f" and {number_words(n - 100)}" if n > 100 else "")
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    return TENS[tens] + (f"-{ONES[ones]}" if ones else "")


def gender(name):
    return "f" if name in FEMALE else "m" if name in MALE else None


def possessive(name):
    return {"she": "her", "he": "his"}.get(name, f"{name}'s")


def canonical_statement(subject, amount, unit, other=None):
    if other is None:
        return f"{subject} has {amount} {unit}."
    word = "more" if amount > 0 else "fewer"
    return f"{subject} has {abs(amount)} {unit} {word} than {other}."


def canonical_question(unit, a, b, polarity):
    return f"How many {unit} does {a} have {'more' if polarity > 0 else 'less'} than {b}?"


def segment(document):
    return [s.strip() for s in SEGMENT.split(document.strip()) if s.strip()]


def stratum(sentence):
    """The sentence-test stratum of one rendered sentence (tier prefix added by the caller)."""
    for tag in ("filler", "distractor", "two_facts", "pronoun", "implicit_unit", "number_words"):
        if tag in sentence["tags"]:
            return tag
    return sentence["construction"]


def _pick(rng, table, tier, held_out, keep=lambda spec: True):
    """Choose a construction for a tier: F0 forms only in F0, otherwise mostly F1 forms."""
    names = [k for k, spec in table.items() if keep(spec) and (held_out or k not in HELD_OUT)]
    f0 = [k for k in names if table[k][-1] == "F0"]
    f1 = [k for k in names if table[k][-1] == "F1"]
    if tier == "F0" or not f1 or rng.random() < F0_SHARE:
        return rng.choice(f0)
    return rng.choice(f1)


def _fill(template, subject, other, amount, unit, pronoun):
    s = ("she" if gender(subject) == "f" else "he") if pronoun else subject
    text = template.format(S=s, Sp=possessive(s), O=other, Op=other and possessive(other), n=amount, U=unit)
    return text[0].upper() + text[1:]


def _clause(rng, fact, unit, tier, held_out, pronoun=False, implicit=False):
    """Render one fact: (text, gold statement, construction, tags, explicit names)."""
    words = tier != "F0" and rng.random() < NUMBER_WORDS_RATE
    if fact["kind"] == "anchor":
        subject, other, amount = fact["who"], None, fact["value"]
        construction = _pick(rng, ANCHORS, tier, held_out, lambda spec: not implicit or spec[1])
        template = ANCHORS[construction][1 if implicit else 0]
        gold = canonical_statement(subject, amount, unit)
    else:
        # A pronoun candidate becomes the subject; otherwise the orientation is random.
        flip = pronoun == fact["prev"] if pronoun in (fact["new"], fact["prev"]) else rng.random() < 0.5
        if flip:
            subject, other, amount = fact["prev"], fact["new"], -fact["delta"]
        else:
            subject, other, amount = fact["new"], fact["prev"], fact["delta"]
        sign = 1 if amount > 0 else -1
        construction = _pick(rng, RELATIONS, tier, held_out,
                             lambda spec: spec[0] == sign and (not implicit or spec[2]))
        template = RELATIONS[construction][2 if implicit else 1]
        gold = canonical_statement(subject, amount, unit, other)
    use_pronoun = bool(pronoun) and pronoun == subject
    n = number_words(abs(amount)) if words else str(abs(amount))
    text = _fill(template, subject, other, n, unit, use_pronoun)
    tags = [t for t, on in (("number_words", words), ("pronoun", use_pronoun), ("implicit_unit", implicit)) if on]
    names = [x for x in (None if use_pronoun else subject, other) if x]
    return text, gold, construction, tags, names, subject


def _facts(reference):
    chains = []
    for child in reference["children"]:
        holders, values = child["holders"], child["values"]
        chain = [{"kind": "anchor", "who": holders[0], "value": values[0]}]
        chain += [{"kind": "relation", "new": holders[j], "prev": holders[j - 1], "delta": values[j] - values[j - 1]}
                  for j in range(1, len(holders))]
        chains.append(chain)
    return chains


def _order(rng, chains, tier, extra):
    """F0 and F1: full shuffle. F2: runs of 1-3 consecutive chain facts, shuffled with the extras."""
    if tier != "F2":
        items = [f for chain in chains for f in chain]
        rng.shuffle(items)
        return [[f] for f in items]
    runs = []
    for chain in chains:
        i = 0
        while i < len(chain):
            size = rng.randint(1, 3)
            runs.append(chain[i:i + size])
            i += size
    runs += [[e] for e in extra]
    rng.shuffle(runs)
    items = [f for run in runs for f in run]
    out, i = [], 0
    while i < len(items):  # two facts in one sentence
        pair = items[i:i + 2]
        if len(pair) == 2 and all(f["kind"] in ("anchor", "relation") for f in pair) and rng.random() < MERGE_RATE:
            out.append(pair)
            i += 2
        else:
            out.append([items[i]])
            i += 1
    return out


def render(case, reference, tier, held_out=True, salt=""):
    """Render one canonical case in a tier. Returns (public case, reference with gold alignments)."""
    rng = random.Random(f"fuzzy|{case['id']}|{tier}|{salt}")
    unit = reference["unit"]
    chains = _facts(reference)
    holders = [h for child in reference["children"] for h in child["holders"]]
    n_facts = sum(map(len, chains))
    extra = []
    if tier == "F2":
        others = [u for u in UNITS if unit not in u and u not in unit]
        distractor_unit = rng.choice(others)
        people = rng.sample(holders, max(1, round(DISTRACTOR_RATE * n_facts)))
        extra += [{"kind": "distractor", "who": p, "value": rng.randint(2, 20), "unit": distractor_unit}
                  for p in people]
        extra += [{"kind": "filler", "who": rng.choice(holders)} for _ in range(max(1, round(FILLER_RATE * n_facts)))]
    sentences, previous = [], None
    for group in _order(rng, chains, tier, extra):
        first = group[0]
        if first["kind"] == "filler":
            template = rng.choice(FILLERS)
            text = _fill(template, first["who"], None, None, None, False)
            sentences.append({"text": text, "gold": [], "construction": "filler", "tags": ["filler"],
                              "names": [first["who"]] if "{S" in template else [], "explicit_unit": False})
        elif first["kind"] == "distractor":
            words = rng.random() < NUMBER_WORDS_RATE
            n = number_words(first["value"]) if words else str(first["value"])
            text = _fill(rng.choice(DISTRACTORS), first["who"], None, n, first["unit"], False)
            sentences.append({"text": text, "gold": [canonical_statement(first["who"], first["value"], first["unit"])],
                              "construction": "distractor",
                              "tags": ["distractor"] + (["number_words"] if words else []),
                              "names": [first["who"]], "explicit_unit": False})
        elif len(group) == 2:
            parts = [_clause(rng, f, unit, tier, held_out) for f in group]
            second = parts[1][0]
            if not second.startswith(tuple(parts[1][4])):  # keep a leading name capitalised
                second = second[0].lower() + second[1:]
            text = parts[0][0][:-1] + rng.choice(CONNECTORS) + second
            tags = ["two_facts"] + sorted({t for p in parts for t in p[3]})
            sentences.append({"text": text, "gold": [p[1] for p in parts], "construction": "two_facts",
                              "parts": [p[2] for p in parts], "tags": tags,
                              "names": [n for p in parts for n in p[4]], "explicit_unit": True})
        else:
            pronoun = implicit = False
            if tier == "F2" and previous is not None:
                # A pronoun may stand for the sentence's subject if that person is the only one of
                # their gender named in the previous sentence; the subject is decided in _clause.
                named = previous["names"]
                candidates = [p for p in named if gender(p) and sum(gender(q) == gender(p) for q in named) == 1]
                if candidates and rng.random() < PRONOUN_RATE:
                    pronoun = rng.choice(candidates)
                implicit = (previous["construction"] not in ("filler", "distractor") and previous["explicit_unit"]
                            and rng.random() < IMPLICIT_RATE)
            text, gold, construction, tags, names, _ = _clause(rng, first, unit, tier, held_out, pronoun, implicit)
            sentences.append({"text": text, "gold": [gold], "construction": construction, "tags": tags,
                              "names": names, "explicit_unit": "implicit_unit" not in tags})
        previous = sentences[-1]

    x, y = (child["name"] for child in reference["children"])
    more = reference["direction"] == "first_minus_second"
    if tier == "F0":
        variant = "q_canonical_more" if more else "q_canonical_less"
    else:
        variant = _pick(rng, QUESTIONS, tier, held_out)
    question_text, question_gold = render_question(variant, unit, x, y, more)
    for s in sentences:
        s["stratum"] = stratum(s)
    joiner = "\n" if tier == "F0" else " "
    document = joiner.join(s["text"] for s in sentences)
    public = {"id": "mg-p2-" + hashlib.sha256(json.dumps([document, question_text]).encode()).hexdigest()[:20],
              "document": document, "question": question_text}
    ref = dict(reference, tier=tier, canonical={"id": case["id"], "document": case["document"], "question": case["question"]},
               sentences=[{k: v for k, v in s.items() if k not in ("names", "explicit_unit")} for s in sentences],
               question_gold={"text": question_text, "gold": question_gold, "construction": variant,
                              "stratum": "question/" + variant})
    validate(public, ref)
    return public, ref


def render_question(variant, unit, x, y, more):
    """Question text and its canonical form. The reference asks x - y if more, else y - x."""
    polarity, template, _ = QUESTIONS[variant]
    a, b = (x, y) if (polarity > 0) == more else (y, x)
    text = template.format(U=unit, A=a, B=b, Ap=possessive(a), Bp=possessive(b))
    return text, canonical_question(unit, a, b, polarity)


def normalize(fact):
    """Orientation-free key: 'A has 3 more than B' equals 'B has 3 fewer than A'; less equals fewer."""
    if fact.other is None:
        return (fact.subject, None, fact.unit, fact.amount)
    a, b = sorted((fact.subject, fact.other))
    return (a, b, fact.unit, fact.amount if a == fact.subject else -fact.amount)


def normalize_question(text):
    parsed = query({"question": text})
    if parsed is None:
        return None
    unit, left, right, sign = parsed
    return (unit, left, right, sign) if left <= right else (unit, right, left, -sign)


def read_translation(text):
    """Canonical statements from a translation, [] for 'None', or None if any line does not parse."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].rstrip(".").casefold() == "none":
        return []
    facts = [parse_fact(line) for line in lines]
    return None if not lines or any(f is None for f in facts) else facts


def sentence_correct(output, gold):
    facts = read_translation(output)
    return facts is not None and Counter(map(normalize, facts)) == Counter(normalize(parse_fact(g)) for g in gold)


def error_type(output, gold):
    """One label per sentence: correct, malformed, dropped, invented, direction, subject_swap,
    wrong_number, wrong_name, unit or other (plan, Section 13.8)."""
    facts = read_translation(output)
    if facts is None:
        return "malformed"
    want = [parse_fact(g) for g in gold]
    if Counter(map(normalize, facts)) == Counter(map(normalize, want)):
        return "correct"
    if len(facts) < len(want):
        return "dropped"
    if len(facts) > len(want):
        return "invented"
    left = Counter(map(normalize, want)) - Counter(map(normalize, facts))
    right = Counter(map(normalize, facts)) - Counter(map(normalize, want))
    g = next(f for f in want if normalize(f) in left)
    p = next(f for f in facts if normalize(f) in right)
    kg, kp = normalize(g), normalize(p)
    if kg[2] != kp[2]:
        return "unit"
    if kg[:2] != kp[:2]:
        return "wrong_name"
    if kg[3] == -kp[3]:
        return "direction" if p.subject == g.subject else "subject_swap"
    return "wrong_number"


def question_correct(output, gold):
    lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
    return len(lines) == 1 and normalize_question(lines[0]) is not None and \
        normalize_question(lines[0]) == normalize_question(gold)


def solve_translation(statements, question):
    """Translate-then-solve (condition T0): all statements and the canonical question, solved by code."""
    return solve_source({"document": "\n".join(statements), "question": question})


# Worked examples for prompting a model without the adapter (the base-model probe). Copied from
# training passages (IDs in the comments), so they use only wordings the adapter A3 saw; none says
# "more" for a subject that has fewer. Each is (earlier sentences, sentence, gold lines).
SHOTS = (
    (("Ava said the counting was easy.",), "Emma has 8 cups.", ("Emma has 8 cups.",)),  # mg-p2-0138b83f76979570e2f2
    (("Scarlett's count of towels is 9.", "Grace's towels are exceeded by Avery's by 8.",
      "Emma's towels are outnumbered by Victoria's by 12."),
     "Nicholas has 13 more towels than Layla does.", ("Nicholas has 13 towels more than Layla.",)),  # mg-p2-00dd66bbc6e0d04cb2d7
    (("Jonathan owns 13 washing machines.", "He has seventeen washing machines less than Lily.",
      "Her collection exceeds Layla's by 10."),
     "Natalie has 13 fewer washing machines than Nathan does.",
     ("Natalie has 13 washing machines fewer than Nathan.",)),  # mg-p2-005d4db1b1ccf73323ac
    ((), "Emma is 3 towels short of Scarlett.", ("Emma has 3 towels fewer than Scarlett.",)),  # mg-p2-00dd66bbc6e0d04cb2d7
    (("Henry's tables outnumber Jackson's by five.", "Nathan has 7 tables less than Charlotte.",
      "Jackson has five tables."),
     "Michael's tables are outnumbered by Alexander's by 19.",
     ("Michael has 19 tables fewer than Alexander.",)),  # mg-p2-004e41c6f82761d75707
    (("Mia keeps 13 blenders as well.", "Mia likes to keep things tidy."),
     "She has 9 extra cups compared with Abigail.", ("Mia has 9 cups more than Abigail.",)),  # mg-p2-0050ce29122e73a23c33
    (("Joshua has nine plates.", "Jackson's count is 6.", "He has 18 fewer plates than Ella does."),
     "Harper is 2 plates short of Joshua, and Nicholas's plates are outnumbered by Ella's by seven.",
     ("Harper has 2 plates fewer than Joshua.", "Nicholas has 7 plates fewer than Ella.")),  # mg-p2-00aa7d4c54c779bfb744
    (("Mia keeps 13 blenders as well.",), "Mia likes to keep things tidy.", ()),  # mg-p2-0050ce29122e73a23c33
)


def _sentence_block(context, sentence):
    earlier = "\n".join(context) if context else "(none)"
    return f"Earlier sentences:\n{earlier}\nSentence: {sentence}"


def translation_prompt(context, sentence, shots=0):
    """The translation prompt; `shots` > 0 puts that many of SHOTS before it as worked examples."""
    if not 0 <= shots <= len(SHOTS):
        raise ValueError(f"shots must be between 0 and {len(SHOTS)}")
    task = f"{_sentence_block(context, sentence)}\n\n{TRANSLATE}"
    if not shots:
        return task
    examples = "\n\n".join(f"{_sentence_block(c, s)}\nOutput:\n" + ("\n".join(g) or "None")
                           for c, s, g in SHOTS[:shots])
    return (f"{TRANSLATE} Rewrite only the line after 'Sentence:'; the earlier sentences are context."
            f"\n\nExamples:\n\n{examples}\n\nNow the task.\n\n{task}")


def question_prompt(question):
    return f"Question: {question}\n\n{TRANSLATE_QUESTION}"


def translation_examples(reference):
    """Training examples for one passage: one per sentence, plus the question."""
    texts = [s["text"] for s in reference["sentences"]]
    out = []
    for i, s in enumerate(reference["sentences"]):
        out.append({"prompt": translation_prompt(texts[max(0, i - CONTEXT):i], s["text"]),
                    "target": "\n".join(s["gold"]) or "None"})
    out.append({"prompt": question_prompt(reference["question_gold"]["text"]),
                "target": reference["question_gold"]["gold"]})
    return out


def validate(public, reference):
    """Segmentation, gold parses, gold equals the canonical facts, and gold solves to the answer."""
    sentences = reference["sentences"]
    if segment(public["document"]) != [s["text"] for s in sentences]:
        raise ValueError(f"Segmentation differs for {public['id']}")
    gold = [g for s in sentences for g in s["gold"]]
    if any(parse_fact(g) is None for g in gold) or query({"question": reference["question_gold"]["gold"]}) is None:
        raise ValueError(f"Unparsable gold in {public['id']}")
    unit = reference["unit"]
    chain = Counter(normalize(parse_fact(g)) for g in gold if parse_fact(g).unit == unit.casefold())
    canonical = Counter(normalize(parse_fact(line)) for line in reference["canonical"]["document"].splitlines())
    if chain != canonical:
        raise ValueError(f"Gold statements differ from the canonical case for {public['id']}")
    if solve_translation(gold, reference["question_gold"]["gold"]) != reference["answer"]:
        raise ValueError(f"Gold translation does not solve to the answer for {public['id']}")


def draw_cases(prefix, n, depths, taken, offset=0):
    """n canonical cases with balanced signs and new duplicate keys (adds them to taken)."""
    out = []
    for index in range(offset, offset + n):
        sign = SIGNS[index % len(SIGNS)]
        for attempt in range(1000):
            d = depths(index, attempt) if callable(depths) else depths
            made = make_case(f"{prefix}|{index}|{attempt}", d, sign)
            if made is None:
                continue
            keys = [k for k in signatures(made[0]) if k is not None]
            if any(k in taken for k in keys):
                continue
            taken.update(keys)
            out.append(made)
            break
        else:
            raise RuntimeError(f"Could not draw case {index} for {prefix}")
    return out


def expected_strata():
    statements = {"F0": {k for k, s in {**RELATIONS, **ANCHORS}.items() if s[-1] == "F0"}}
    statements["F1"] = set(RELATIONS) | set(ANCHORS) | {"number_words"}
    statements["F2"] = statements["F1"] | {"filler", "distractor", "two_facts", "pronoun", "implicit_unit"}
    names = {f"{tier}/{k}" for tier, keys in statements.items() for k in keys}
    return names | {f"question/{k}" for k in QUESTIONS}


def sentence_test(taken, per_stratum=PER_STRATUM, limit=20000):
    """Items from fresh D8 cases rendered in every tier, kept until each stratum has per_stratum items.
    Question items are rendered in every variant for each case (questions have no context)."""
    want = expected_strata()
    counts, inputs, references = Counter(), [], {}

    def add(item, gold):
        if counts[gold["stratum"]] >= per_stratum:
            return
        counts[gold["stratum"]] += 1
        item["id"] = "p2-sent-" + hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:20]
        if item["id"] in references:
            counts[gold["stratum"]] -= 1
            return
        inputs.append(item)
        references[item["id"]] = gold

    for index in range(limit):
        if all(counts[s] >= per_stratum for s in want):
            break
        (case, reference), = draw_cases("phase2|sentences", 1, SENTENCE_DEPTHS, taken, offset=index)
        for tier in TIERS:
            public, ref = render(case, reference, tier)
            texts = [s["text"] for s in ref["sentences"]]
            for i, s in enumerate(ref["sentences"]):
                add({"kind": "statement", "tier": tier, "context": texts[max(0, i - CONTEXT):i], "sentence": s["text"]},
                    {"tier": tier, "stratum": f"{tier}/{s['stratum']}", "construction": s["construction"],
                     "tags": s["tags"], "gold": s["gold"], "case": public["id"], "position": i})
        x, y = (child["name"] for child in reference["children"])
        for variant in QUESTIONS:
            text, gold = render_question(variant, reference["unit"], x, y, reference["direction"] == "first_minus_second")
            add({"kind": "question", "tier": None, "context": [], "sentence": text},
                {"tier": None, "stratum": f"question/{variant}", "construction": variant, "tags": [], "gold": [gold],
                 "case": case["id"], "position": None})
    else:
        raise RuntimeError("Sentence test did not fill every stratum")
    missing = sorted(s for s in want if counts[s] < per_stratum)
    if missing or set(counts) - want:
        raise RuntimeError(f"Unexpected strata: missing {missing}, extra {sorted(set(counts) - want)}")
    return inputs, references, dict(sorted(counts.items())), index


def train_depths(index, attempt):
    rng = random.Random(f"phase2|train-depth|{index}|{attempt}")
    return (rng.randint(*TRAIN_DEPTH), rng.randint(*TRAIN_DEPTH))


def train_tier(index):
    point = random.Random(f"phase2|train-tier|{index}").random()
    for tier, share in TRAIN_TIER_SHARE.items():
        if point < share:
            return tier
        point -= share
    return TIERS[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/phase2"))
    parser.add_argument("--exclude", type=Path, nargs="*",
                        default=[Path("data/train.json.gz"), Path("data/inputs.json.gz"),
                                 *sorted(Path("data/ladder").glob("[!.]*.inputs.json.gz"))])
    args = parser.parse_args()
    taken = existing_signatures(args.exclude)
    manifest = {"generator": "slm_decomposition.fuzzy", "note": "SHA-256 values are of the decompressed JSON",
                "exclude": [str(p) for p in args.exclude],
                "settings": {"context": CONTEXT, "per_stratum": PER_STRATUM, "number_words_rate": NUMBER_WORDS_RATE,
                             "f0_share": F0_SHARE, "pronoun_rate": PRONOUN_RATE, "implicit_rate": IMPLICIT_RATE,
                             "merge_rate": MERGE_RATE, "filler_rate": FILLER_RATE, "distractor_rate": DISTRACTOR_RATE,
                             "held_out": sorted(HELD_OUT)},
                "files": {}}

    def write(name, data, **info):
        manifest["files"][name] = dict(info, sha256=write_gz(args.output / name, data))
        print(f"{name}: {info}", flush=True)

    for panel, (depths, n) in PANELS.items():
        cases = draw_cases(f"phase2|{panel}|dev", n, depths, taken)
        for tier in TIERS:
            rendered = [render(case, reference, tier) for case, reference in cases]
            stem = f"{panel}-{tier}-dev"
            write(f"{stem}.inputs.json.gz", [p for p, _ in rendered], n=n, depths=list(depths))
            write(f"{stem}.references.json.gz", {p["id"]: r for p, r in rendered}, n=n,
                  sentences=sum(len(r["sentences"]) for _, r in rendered),
                  strata=dict(sorted(Counter(s["stratum"] for _, r in rendered for s in r["sentences"]).items())))

    inputs, references, counts, cases_used = sentence_test(taken)
    write("sentences.inputs.json.gz", inputs, n=len(inputs), cases=cases_used)
    write("sentences.references.json.gz", references, n=len(references), strata=counts)

    training = []
    for index, (case, reference) in enumerate(draw_cases("phase2|train", TRAIN_PASSAGES, train_depths, taken)):
        public, ref = render(case, reference, train_tier(index), held_out=False)
        training.append(dict(public, reference=ref))
    examples = [e for row in training for e in translation_examples(row["reference"])]
    write("train.json.gz", training, n=len(training), examples=len(examples),
          tiers=dict(sorted(Counter(row["reference"]["tier"] for row in training).items())))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
