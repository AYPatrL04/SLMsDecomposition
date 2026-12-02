"""Plan Section 42 (TR): re-translate the sentences the translators are unsure of, choose by translator
probabilities, and rebuild the graph. Nothing is trained, and no model reviews its own output: the primary
translator only proposes samples, and choices use probabilities of fixed texts (graph_review) or a vote.

Stages (each a subcommand, so a run can chain them on one GPU):

    units       flag sentences: the three trained translators' greedy translations disagree, or the primary's
                does not parse or names a person or number absent from the sentence and its context
    sample      n sampled translations of each flagged sentence by the primary translator
    candidates  the unique candidate texts per flagged sentence (three greedy translations + the samples),
                as graph_review units
    choose      per arm, pick one candidate per flagged sentence, rebuild each passage's facts, solve by code,
                and write step-solver inputs (one canonical line per fact in the question's unit)

Arms of `choose`: base (no change), pair (the three greedy translations only, by the mean probability of the three trained
translators), lb3 (all candidates, the same chooser; primary), own (all candidates, the primary's probability),
other (all candidates, the mean of the other two), vote (the most frequent fact set among all candidates; ties
by lb3).
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from . import fuzzy
from .common import read_json, write_json
from .source_check import parse_fact, query

SIZES = ("0.8b", "2b", "4b")
ARMS = ("base", "pair", "lb3", "own", "other", "vote")


def write_gz(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(data, f)


def translation_path(root, layout, size, panel):
    depth, tier, _ = panel.split("-")
    if layout == "t1a":
        return Path(root) / size / f"{depth.lower()}-{tier.lower()}" / "outputs.json"
    return Path(root) / size / panel / "outputs.json"


def load_translations(root, layout, panels):
    return {(size, panel): {o["id"]: o["T0"] for o in read_json(translation_path(root, layout, size, panel))}
            for size in SIZES for panel in panels}


def fact_set(text):
    facts = fuzzy.read_translation(text)
    return None if facts is None else frozenset(Counter(map(fuzzy.normalize, facts)).items())


def grounded(fact, sentence, context):
    """The fact's names occur in the sentence or its context, and its number in the sentence (G0's K2)."""
    window = " ".join(context + [sentence]).casefold()
    names = [fact.subject] + ([fact.other] if fact.other else [])
    if any(not re.search(rf"\b{re.escape(n)}\b", window) for n in names):
        return False
    n, text = abs(fact.amount), sentence.casefold()
    words = [fuzzy.number_words(n)] if n < 200 else []
    return bool(re.search(rf"\b{n}\b", text)) or any(w in text for w in words)


def flagged(texts, primary_text, sentence, context):
    sets = [fact_set(t) for t in texts]
    if None in sets or len(set(sets)) > 1:
        return True
    facts = fuzzy.read_translation(primary_text)
    return any(not grounded(f, sentence, context) for f in facts or [])


def cmd_units(args):
    trans = load_translations(args.translations, args.layout, args.panels)
    units, counts = {}, Counter()
    for panel in args.panels:
        for public in read_json(Path(args.data) / f"{panel}.inputs.json.gz"):
            sentences = fuzzy.segment(public["document"])
            for i, sentence in enumerate(sentences):
                context = sentences[max(0, i - fuzzy.CONTEXT):i]
                greedy = {s: trans[(s, panel)][public["id"]]["sentences"][i] for s in SIZES}
                counts["sentences"] += 1
                if flagged(list(greedy.values()), greedy[args.primary], sentence, context):
                    units[f"{public['id']}#{i}"] = {"panel": panel, "context": context, "sentence": sentence,
                                                     "greedy": greedy}
    counts["flagged"] = len(units)
    write_gz(args.output, units)
    print(json.dumps(dict(counts)), flush=True)


def cmd_sample(args):
    from .common import load_config, select_model
    from .ladder import Ledger, ModelRunner, request, request_key
    config = select_model(load_config(args.config), args.model)
    settings = config["translation"]
    units = read_json(args.units)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runner = ModelRunner(config, {"default": args.adapter}, settings["batch_size"])
    ledger = Ledger(output / "generations.jsonl")
    wanted = {}
    for key, unit in sorted(units.items()):
        for s in range(args.samples):
            req = request("sentence", fuzzy.translation_prompt(unit["context"], unit["sentence"]),
                          settings["caps"]["sentence"], sample=s)
            req["key"] = request_key(runner.adapter_id("sentence"), req)
            unit.setdefault("_keys", []).append(req["key"])
            wanted.setdefault(req["key"], req)
    missing = [r for k, r in wanted.items() if k not in ledger.records]
    print(f"{len(units)} flagged sentences, {len(wanted)} sample requests, {len(missing)} to generate", flush=True)
    for start in range(0, len(missing), settings["chunk"]):
        ledger.add(runner.generate(missing[start:start + settings["chunk"]]))
        print(f"generated {min(start + settings['chunk'], len(missing))}/{len(missing)}", flush=True)
    write_json(output / "samples.json", {key: [ledger.records[k]["text"] for k in unit["_keys"]]
                                         for key, unit in units.items()})


def candidate_key(key, text):
    return f"{key}#{hashlib.sha1(text.strip().encode()).hexdigest()[:12]}"


def cmd_candidates(args):
    units, samples = read_json(args.units), read_json(args.samples)
    out = {}
    for key, unit in units.items():
        for text in list(unit["greedy"].values()) + samples.get(key, []):
            text = text.strip()
            out.setdefault(candidate_key(key, text), {"context": unit["context"], "sentence": unit["sentence"],
                                                      "text": text})
    write_gz(args.output, out)
    print(f"{len(units)} flagged sentences, {len(out)} unique candidates", flush=True)


def load_scores(folder, labels):
    scores = {label: {} for label in labels}
    for path in sorted(Path(folder).glob("*.json")):
        if path.name.startswith(("receipt", "._")):
            continue
        label = next((lab for lab in labels if path.stem.endswith(lab)), None)
        if label:
            scores[label].update(read_json(path))
    return scores


def choose(arm, key, unit, samples, scores, primary):
    pool = list(unit["greedy"].values()) if arm == "pair" else list(unit["greedy"].values()) + samples.get(key, [])
    pool = list(dict.fromkeys(t.strip() for t in pool))
    others = [f"a3-{s}" for s in SIZES if s != primary]

    def value(text, labels):
        k = candidate_key(key, text)
        got = [scores[lab][k] for lab in labels if k in scores[lab]]
        return sum(got) / len(got) if len(got) == len(labels) else float("-inf")

    lb3 = lambda t: value(t, [f"a3-{s}" for s in SIZES])  # noqa: E731
    if arm in ("pair", "lb3"):
        return max(pool, key=lb3)
    if arm == "own":
        return max(pool, key=lambda t: value(t, [f"a3-{primary}"]))
    if arm == "other":
        return max(pool, key=lambda t: value(t, others))
    every = list(unit["greedy"].values()) + samples.get(key, [])
    counts = Counter(fact_set(t) for t in every if fact_set(t) is not None)
    if not counts:
        return max(pool, key=lb3)
    top = max(counts.values())
    winners = {fs for fs, c in counts.items() if c == top}
    return max((t for t in pool if fact_set(t) in winners), key=lb3)


def case_lines(texts, question):
    """As make_c1.py: canonical lines of the facts in the question's unit, in sentence order."""
    asked = query({"question": question})
    unit = asked[0] if asked else None
    lines = []
    for text in texts:
        for line in (part.strip() for part in text.strip().splitlines()):
            if not line or line.rstrip(".").casefold() == "none":
                continue
            fact = parse_fact(line)
            if fact is not None and (unit is None or fact.unit == unit):
                lines.append(line if line.endswith(".") else line + ".")
    return lines


def cmd_choose(args):
    from .translate import solve
    units, samples = read_json(args.units), read_json(args.samples)
    scores = load_scores(args.scores, [f"a3-{s}" for s in SIZES])
    trans = load_translations(args.translations, args.layout, args.panels)
    for arm in args.arms:
        record = {}
        for panel in args.panels:
            cases, outputs = [], []
            for public in read_json(Path(args.data) / f"{panel}.inputs.json.gz"):
                base = trans[(args.primary, panel)][public["id"]]
                texts = list(base["sentences"])
                for i in range(len(texts)):
                    key = f"{public['id']}#{i}"
                    if key in units and arm != "base":
                        texts[i] = choose(arm, key, units[key], samples, scores, args.primary)
                        record[key] = {"chosen": texts[i], "changed": texts[i].strip() != base["sentences"][i].strip()}
                answer, status = solve(texts, base["question"])
                outputs.append({"id": public["id"], "T0": {"sentences": texts, "question": base["question"],
                                                           "answer": answer, "status": status}})
                cases.append({"id": public["id"], "document": "\n".join(case_lines(texts, base["question"] or "")),
                              "question": base["question"] or ""})
            folder = Path(args.output) / arm
            write_gz(folder / f"{panel}.inputs.json.gz", cases)
            folder.joinpath(panel).mkdir(parents=True, exist_ok=True)
            write_json(folder / panel / "outputs.json", outputs)
        write_json(Path(args.output) / arm / "choices.json", record)
        print(f"{arm}: {sum(r['changed'] for r in record.values())} of {len(record)} flagged sentences changed",
              flush=True)


def cmd_sentences(args):
    """graph_review units for every sentence's final text in the given arms' outputs (for P_other)."""
    out = {}
    for arm in args.arms:
        for panel in args.panels:
            publics = {p["id"]: p for p in read_json(Path(args.data) / f"{panel}.inputs.json.gz")}
            for row in read_json(Path(args.arms_dir) / arm / panel / "outputs.json"):
                sentences = fuzzy.segment(publics[row["id"]]["document"])
                for i, text in enumerate(row["T0"]["sentences"]):
                    text = text.strip()
                    out.setdefault(candidate_key(f"{row['id']}#{i}", text), {
                        "context": sentences[max(0, i - fuzzy.CONTEXT):i], "sentence": sentences[i], "text": text})
    write_gz(args.output, out)
    print(f"{len(out)} sentence texts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("units")
    p.add_argument("--data", required=True)
    p.add_argument("--translations", required=True)
    p.add_argument("--layout", choices=("t1a", "plain"), default="plain")
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--primary", default="0.8b")
    p.add_argument("--output", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--config", default="configs/translate.yaml")
    p.add_argument("--model", default="0.8b")
    p.add_argument("--adapter", required=True)
    p.add_argument("--units", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--output", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("--units", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("choose")
    p.add_argument("--units", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--translations", required=True)
    p.add_argument("--layout", choices=("t1a", "plain"), default="plain")
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--primary", default="0.8b")
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--output", required=True)
    p = sub.add_parser("sentences")
    p.add_argument("--data", required=True)
    p.add_argument("--arms-dir", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    {"sentences": cmd_sentences, "units": cmd_units, "sample": cmd_sample, "candidates": cmd_candidates, "choose": cmd_choose}[args.command](args)


if __name__ == "__main__":
    main()
