"""E2-d: polarity counterexamples for MathGAP's held-out "to match" wording (FUTURE_EXPERIMENTS.md, E2).

"X would need N more to match Y" says "more" although X has fewer. No training clause with "more" maps to
"fewer", so the unified translators read it literally. E2-d adds training wordings whose deficit word
("more", "extra", "another") also goes with the subject having fewer, and tests leave-frame-out:

- FRAMES holds six new comparison frames, each in a different syntactic frame, all with polarity -1
  (the subject has fewer). They are fixed here before any training.
- split() orders the frames by a hash of their names: the first three are trained, the other three stay
  held out together with "to match".
- A trained question frame of the "short of" kind ("How many U behind B is A?") is a separate arm
  (E2-d-q, `--questions 47`), so the polarity counterexamples are tested on their own; E2-d uses none.

The frames are kept out of fuzzy.RELATIONS so every existing phase-2 rendering stays byte-identical.

    python -m slm_decomposition.polarity training --source runs/local/u1/translator.json.gz --output runs/local/future-e2d
    python -m slm_decomposition.polarity panels --output runs/local/future-e2d/panels
"""
import argparse
import hashlib
from pathlib import Path
import re

from . import fuzzy
from .common import read_json, sha256, write_json
from .panels import write_gz

SALT = "e2d-polarity-v1"
# name: (template with unit, template without unit). {S} subject form, {So} object form, {n} amount,
# {U} unit, {O} the other person. Every frame means: S has n fewer U than O.
FRAMES = {
    "take_for": ("It would take {n} more {U} for {So} to reach {O}.", "It would take {n} more for {So} to reach {O}."),
    "with_more": ("With {n} more {U}, {S} would have as many as {O}.", "With {n} more, {S} would have as many as {O}."),
    "collect_before": ("{S} must collect {n} more {U} before catching up with {O}.",
                       "{S} must collect {n} more before catching up with {O}."),
    "only_with_extra": ("Only with {n} extra {U} would {S} tie with {O}.", "Only with {n} extra would {S} tie with {O}."),
    "if_given": ("If {S} were given {n} more {U}, {S2} and {O} would be even.",
                 "If {S} were given {n} more, {S2} and {O} would be even."),
    "another_to_equal": ("{S} needs another {n} {U} to equal {O}.", "{S} needs another {n} to equal {O}."),
}
# A phrase only that frame uses, to check that held-out frames never reach training.
KEYS = {"take_for": " to reach ", "with_more": " would have as many as ", "collect_before": " before catching up with ",
        "only_with_extra": " would tie with ", "if_given": " would be even", "another_to_equal": " needs another "}
QUESTION = "How many {U} behind {B} is {A}?"  # trained; polarity -1 like the held-out q_short
TRAIN_STATEMENTS = 400  # about 5% of MathGAP's 8,000 training examples
TRAIN_QUESTIONS = 0  # E2-d tests statements only; the question edit (47 = 5% of 935) is a separate arm, E2-d-q
PANEL_STEMS = [f"D{d}-{tier}-dev" for d in (8, 16, 32) for tier in ("F1", "F2")]

TO_MATCH = re.compile(r"(?P<S>\b[A-Za-z]+) would need (?P<n>.+?) more (?:(?P<U>[a-z][a-z ]*?) )?to match (?P<O>[A-Z][a-z]+)\.?")
FEWER = re.compile(r"^(?P<S>[A-Z][a-z]+) has (?P<n>\d+) (?P<U>[a-z][a-z ]*?) fewer than (?P<O>[A-Z][a-z]+)\.$")
LESS_Q = re.compile(r"^How many (?P<U>[a-z][a-z ]*?) does (?P<A>[A-Z][a-z]+) have less than (?P<B>[A-Z][a-z]+)\?$")
SUBJECT = {"he": "he", "she": "she"}
OBJECT = {"he": "him", "she": "her"}


def digest(*parts):
    return hashlib.sha256("|".join((SALT, *map(str, parts))).encode()).hexdigest()


def split():
    order = sorted(FRAMES, key=digest)
    return order[:3], order[3:]


def render(frame, subject, amount, unit, other, initial=True):
    """One frame as text. `subject` may be a pronoun (he/she); `unit` None leaves it implicit."""
    pronoun = subject.casefold() in SUBJECT
    s = SUBJECT[subject.casefold()] if pronoun else subject
    text = FRAMES[frame][0 if unit else 1].format(S=s, So=OBJECT[subject.casefold()] if pronoun else subject,
                                                  S2=s, n=amount, U=unit, O=other)
    if initial:
        return text[0].upper() + text[1:]
    return text if text.startswith(s) else text[0].lower() + text[1:]


def training(source, output, n_questions=TRAIN_QUESTIONS):
    """Copy the translator mixture with TRAIN_STATEMENTS 'fewer' sentences and TRAIN_QUESTIONS 'less'
    questions reworded into the three trained frames. Targets are unchanged; later prompts of the same
    passage see the reworded sentence in their context."""
    trained, held = split()
    rows = read_json(source)
    statements, questions = [], []
    for i, row in enumerate(rows):
        if row["task"] != "quantity":
            continue
        m = re.search(r"\nSentence: (.*)\n", row["prompt"])
        if m and FEWER.match(row["target"].strip()):
            statements.append((digest("statement", row["id"]), i, m.group(1)))
        q = re.search(r"\nQuestion: (.*)\n", row["prompt"])
        if q and LESS_Q.match(row["target"].strip()):
            questions.append((digest("question", row["id"]), i, q.group(1)))
    statements, questions = sorted(statements)[:TRAIN_STATEMENTS], sorted(questions)[:n_questions]
    by_passage = {}
    for i, row in enumerate(rows):
        if row["task"] == "quantity" and "/s" in row["id"]:
            by_passage.setdefault(row["id"].rsplit("/", 1)[0], []).append(i)
    changes = []
    for k, (_, i, old) in enumerate(statements):
        row = rows[i]
        f = FEWER.match(row["target"].strip())
        frame = trained[k % len(trained)]
        n = int(f["n"])
        amount = fuzzy.number_words(n) if int(digest("words", row["id"]), 16) % 4 == 0 else str(n)
        new = render(frame, f["S"], amount, f["U"], f["O"])
        row["prompt"] = row["prompt"].replace(f"\nSentence: {old}\n", f"\nSentence: {new}\n", 1)
        passage, index = row["id"].rsplit("/s", 1)
        for j in by_passage.get(passage, []):
            later = rows[j]
            if int(later["id"].rsplit("/s", 1)[1]) > int(index):
                later["prompt"] = later["prompt"].replace(f"\n{old}\n", f"\n{new}\n")
        changes.append({"id": row["id"], "frame": frame, "old": old, "new": new})
    for _, i, old in questions:
        row = rows[i]
        q = LESS_Q.match(row["target"].strip())
        new = QUESTION.format(U=q["U"], A=q["A"], B=q["B"])
        row["prompt"] = row["prompt"].replace(f"\nQuestion: {old}\n", f"\nQuestion: {new}\n", 1)
        changes.append({"id": row["id"], "frame": "q_behind", "old": old, "new": new})
    if any(phrase in row["prompt"] for row in rows if row["task"] == "quantity"
           for phrase in ("to match", "lacks", *(KEYS[f] for f in held))):
        raise ValueError("A held-out wording reached the training prompts")
    output.mkdir(parents=True, exist_ok=True)
    digest_out = write_gz(output / "translator.json.gz", rows)
    write_json(output / "manifest.json", {
        "source": str(source), "source_sha256": sha256(source), "translator_sha256": digest_out,
        "examples": len(rows), "trained_frames": trained, "held_out_frames": held, "question_frame": QUESTION,
        "statements_reworded": len(statements), "questions_reworded": len(questions), "changes": changes})
    print(f"{len(rows)} examples; reworded {len(statements)} statements into {trained} and {len(questions)} questions")


def panels(phase2, output):
    """Copies of the F1/F2 dev panels with every "to match" clause reworded into a held-out frame
    (rotating by a hash of passage and sentence). Gold facts and answers are unchanged."""
    _, held = split()
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for stem in PANEL_STEMS:
        public, refs = read_json(phase2 / f"{stem}.inputs.json.gz"), read_json(phase2 / f"{stem}.references.json.gz")
        new_public, new_refs, count = [], {}, 0
        for row in public:
            ref = refs[row["id"]]
            sentences = [dict(s) for s in ref["sentences"]]
            if fuzzy.segment(row["document"]) != [s["text"] for s in sentences]:
                raise ValueError(f"{stem}/{row['id']}: document and sentences disagree")
            for index, s in enumerate(sentences):
                matches = list(TO_MATCH.finditer(s["text"]))
                if len(matches) != s["text"].count("to match"):
                    raise ValueError(f"Unparsed 'to match' clause: {s['text']}")
                for m in reversed(matches):
                    frame = held[int(digest("panel", row["id"], index, m.start()), 16) % len(held)]
                    text = render(frame, m["S"], m["n"], m["U"], m["O"], initial=m.start() == 0)
                    if not m.group(0).endswith("."):  # a first clause of a two-fact sentence
                        text = text[:-1]
                    s["text"] = s["text"][:m.start()] + text + s["text"][m.end():]
                    if s["construction"] == "to_match":
                        s["construction"] = s["stratum"] = frame
                    else:
                        s["tags"] = [*s["tags"], frame]
                    count += 1
            document = " ".join(s["text"] for s in sentences)
            if fuzzy.segment(document) != [s["text"] for s in sentences]:
                raise ValueError(f"{stem}/{row['id']}: reworded text does not segment back")
            new_public.append(dict(row, document=document))
            new_refs[row["id"]] = dict(ref, sentences=sentences)
        tier = stem.split("-")[1]
        name = stem.replace(f"-{tier}-", f"-{tier}P-")
        summary[name] = {"passages": len(new_public), "reworded_clauses": count,
                         "inputs_sha256": write_gz(output / f"{name}.inputs.json.gz", new_public),
                         "references_sha256": write_gz(output / f"{name}.references.json.gz", new_refs)}
    write_json(output / "manifest.json", {"held_out_frames": held, "salt": SALT, "panels": summary})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("training")
    t.add_argument("--source", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--questions", type=int, default=TRAIN_QUESTIONS)
    p = sub.add_parser("panels")
    p.add_argument("--phase2", type=Path, default=Path("data/phase2"))
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training(args.source, args.output, args.questions) if args.command == "training" else panels(args.phase2, args.output)
