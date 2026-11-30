"""Where the 0.8B translator's greedy translation is wrong (exploratory, descriptive; REPORT.md Section 11.7).

CLUTRR test3 for training seeds 17, 2 and 3, and ProofWriter NatLang test (seed 17). Both test sets were already used
by the tests they were built for; nothing here is used to choose anything. A sentence is wrong as in the analyses
(xtasks.relations_correct, proofwriter.lines_correct). Error kinds are a code heuristic:
  CLUTRR: unparsable; None while the sentence has gold relations; a stated relation false of the story, split into
  wrong gender (the opposite-gender word holds), wrong relation (another word holds for the pair, including a relation
  attached to the wrong person of the sentence) and wrong person (no relation holds); else a relation left out.
  ProofWriter: by the gold line type (fact or rule), what differs.

    python experiments/3-translation/analysis/diagnose_translator_errors.py \
        --clutrr 17=RUNS/v6-test3-g1-1/out/test3/greedy --clutrr 2=RUNS/s-seed2-1/out/test3/greedy \
        --clutrr 3=RUNS/s-seed3-1/out/test3/greedy --proofwriter RUNS/p1-translate-1/out/test/greedy \
        --output experiments/3-translation/results/diagnose_translator_errors.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_analysis as va  # noqa: E402
from slm_decomposition import proofwriter as pw, verify, xtasks  # noqa: E402
from slm_decomposition.clutrr import WORD  # noqa: E402
from slm_decomposition.common import read_json  # noqa: E402

PRONOUN = re.compile(r"\b(he|she|his|her|him|they|their|them)\b", re.I)
OPPOSITE = {w: w2 for w, (r, g) in WORD.items() for w2, (r2, g2) in WORD.items() if r2 == r and g2 != g}


def rates(tot, bad):
    out = defaultdict(dict)
    for (f, v), n in sorted(tot.items()):
        out[f][v] = {"sentences": n, "wrong": bad[(f, v)], "rate": bad[(f, v)] / n}
    return out


def clutrr_kind(text, gold, world):
    facts = xtasks.read_relations(text) if text is not None else None
    if facts is None:
        return "unparsable"
    if not facts and gold:
        return "None (relation needs an earlier sentence)"
    false = [f for f in facts if not xtasks.holds(f, world)]
    if not false:
        return "relation left out"
    a, w, b = false[0]
    if w in OPPOSITE and xtasks.holds((a, OPPOSITE[w], b), world):
        return "wrong gender"
    if any(xtasks.holds((a, w2, b), world) or xtasks.holds((b, w2, a), world) for w2 in WORD):
        return "wrong relation or wrong anchor person"
    return "wrong or garbled person"


def clutrr(folder):
    rows = read_json(va.ROOT / "data/clutrr/test3.inputs.json.gz")
    refs = read_json(va.ROOT / "data/clutrr/test3.references.json.gz")
    out = {s: {o["id"]: o["texts"] for o in read_json(Path(folder) / s / "outputs.json")} for s in ("0.8b", "4b")}
    tot, bad, kinds, also4, words_tot, words_bad = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    story_tot, story_bad, examples = Counter(), Counter(), defaultdict(list)
    for row in rows:
        ref = refs[row["id"]]
        _, gold = xtasks.clutrr_gold(row["document"], ref)
        world = [line for lines in gold for line in lines]
        any_bad = False
        for i, ((sentence, _), g) in enumerate(zip(verify.clutrr_steps(row), gold)):
            t8, t4 = out["0.8b"][row["id"]][i], out["4b"][row["id"]][i]
            ok = t8 is not None and xtasks.relations_correct(t8, g, world)
            names = sum(1 for p in ref["people"] if re.search(rf"\b{p}\b", sentence))
            words = len(sentence.split())
            feats = {"names in sentence": "3+" if names >= 3 else str(names),
                     "pronoun": "yes" if PRONOUN.search(sentence) else "no",
                     "position": "1" if i == 0 else ("2-3" if i < 3 else "4+"),
                     "words": "<12" if words < 12 else ("12-20" if words <= 20 else ">20")}
            for f, v in feats.items():
                tot[(f, v)] += 1
                bad[(f, v)] += not ok
            for line in g:
                for _, w, _ in xtasks.read_relations(line) or []:
                    words_tot[xtasks.spell(w)] += 1
                    words_bad[xtasks.spell(w)] += not ok
            if ok:
                continue
            any_bad = True
            also4[not (t4 is not None and xtasks.relations_correct(t4, g, world))] += 1
            kind = clutrr_kind(t8, g, world)
            kinds[kind] += 1
            if len(examples[kind]) < 3:
                examples[kind].append({"sentence": sentence, "gold": g, "0.8b": t8})
        band = "2-5" if row["k"] <= 5 else ("6-10" if row["k"] <= 10 else ("11-15" if row["k"] <= 15 else "16-20"))
        story_tot[band] += 1
        story_bad[band] += any_bad
    n, nb = sum(v for (f, _), v in tot.items() if f == "pronoun"), sum(v for (f, _), v in bad.items() if f == "pronoun")
    hard = bad[("names in sentence", "1")] + bad[("names in sentence", "3+")]
    return {"sentences": n, "wrong": nb, "rate": nb / n, "kinds": dict(kinds.most_common()),
            "4b_also_wrong": also4[True] / nb, "by": rates(tot, bad),
            "share_of_errors_in_1_or_3plus_name_sentences": hard / nb,
            "share_of_sentences_with_1_or_3plus_names": (tot[("names in sentence", "1")] + tot[("names in sentence", "3+")]) / n,
            "by_gold_word": {w: {"sentences": words_tot[w], "rate": words_bad[w] / words_tot[w]} for w in words_tot},
            "stories_with_a_wrong_sentence_by_k": {b: story_bad[b] / story_tot[b] for b in ("2-5", "6-10", "11-15", "16-20")},
            "examples": examples}


def pw_kind(got, want, kind):
    if got is None:
        return "unparsable"
    if kind == "fact":
        if got[1]:
            return "fact read as a rule"
        if got[0] < want[0]:
            return "fact: attribute missed"
        if got[0] > want[0]:
            return "fact: attribute added"
        return "fact: wrong attribute or name"
    if kind == "rule":
        if not got[1]:
            return "rule read as facts or None"
        (conds, head), (c, h) = next(iter(want[1])), next(iter(got[1]))
        if h != head and h in conds:
            return "rule: a condition read as the conclusion"
        if h != head:
            return "rule: wrong conclusion"
        if c > conds:
            return "rule: condition added"
        if c < conds:
            return "rule: condition dropped"
        return "rule: wrong condition"
    return "something stated for a sentence with no content"


def proofwriter(folder):
    rows = read_json(va.ROOT / "data/proofwriter/test.inputs.json.gz")
    refs = read_json(va.ROOT / "data/proofwriter/test.references.json.gz")
    out = {s: {o["id"]: o["texts"] for o in read_json(Path(folder) / s / "outputs.json")} for s in ("0.8b", "4b")}
    tot, bad, kinds, also4, distinct, wrong_distinct = Counter(), Counter(), Counter(), Counter(), set(), Counter()
    kind_distinct, examples = defaultdict(set), defaultdict(list)
    for row in rows:
        for i, (sentence, g) in enumerate(zip(row["sentences"], refs[row["id"]]["gold"])):
            distinct.add(sentence)
            t8, t4 = out["0.8b"][row["id"]][i], out["4b"][row["id"]][i]
            ok = pw.lines_correct(t8, g)
            want = pw.read_lines("\n".join(g) or "None")
            kind = "rule" if want[1] else ("fact" if want[0] else "none")
            words = len(sentence.split())
            feats = {"line type": kind, "words": "<10" if words < 10 else ("10-15" if words <= 15 else ">15")}
            if kind == "fact":
                feats["attributes stated"] = "3+" if len(want[0]) >= 3 else str(len(want[0]))
            if kind == "rule":
                feats["rule conditions"] = str(max(len(c) for c, _ in want[1]))
            for f, v in feats.items():
                tot[(f, v)] += 1
                bad[(f, v)] += not ok
            if ok:
                continue
            also4[not pw.lines_correct(t4, g)] += 1
            wrong_distinct[sentence] += 1
            k = pw_kind(pw.read_lines(t8), want, kind)
            kinds[k] += 1
            kind_distinct[k].add(sentence)
            if len(examples[k]) < 3 and sentence not in {e["sentence"] for e in examples[k]}:
                examples[k].append({"sentence": sentence, "gold": g, "0.8b": t8})
    n, nb = sum(v for (f, _), v in tot.items() if f == "line type"), sum(v for (f, _), v in bad.items() if f == "line type")
    return {"sentences": n, "wrong": nb, "rate": nb / n, "kinds": dict(kinds.most_common()),
            "distinct_sentences_per_kind": {k: len(v) for k, v in kind_distinct.items()},
            "distinct_sentences": len(distinct), "distinct_wrong_sentences": len(wrong_distinct),
            "wrong_from_top10_distinct": sum(v for _, v in wrong_distinct.most_common(10)),
            "4b_also_wrong": also4[True] / nb, "by": rates(tot, bad), "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clutrr", action="append", default=[], help="seed=greedy folder of a test3 run (0.8b/, 4b/)")
    parser.add_argument("--proofwriter", type=Path, help="greedy folder of the ProofWriter test run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for seed, folder in (x.split("=", 1) for x in args.clutrr):
        r = report[f"CLUTRR test3, seed {seed}"] = clutrr(folder)
        print(f"\n==== CLUTRR test3, seed {seed}: {r['wrong']} of {r['sentences']} sentences wrong ({r['rate'] * 100:.1f}%); "
              f"4B also wrong on {r['4b_also_wrong'] * 100:.0f}%")
        print("  kinds: " + ", ".join(f"{k} {v}" for k, v in r["kinds"].items()))
        for f, vals in r["by"].items():
            print(f"  {f}: " + "  ".join(f"{v} {d['rate'] * 100:.1f}% of {d['sentences']}" for v, d in vals.items()))
        print(f"  1 or 3+ names: {r['share_of_sentences_with_1_or_3plus_names'] * 100:.0f}% of sentences, "
              f"{r['share_of_errors_in_1_or_3plus_name_sentences'] * 100:.0f}% of errors")
        print("  stories with a wrong sentence, by k: " + "  ".join(f"{b} {v * 100:.0f}%" for b, v in r["stories_with_a_wrong_sentence_by_k"].items()))
    if args.proofwriter:
        r = report["ProofWriter test, seed 17"] = proofwriter(args.proofwriter)
        print(f"\n==== ProofWriter test: {r['wrong']} of {r['sentences']} sentences wrong ({r['rate'] * 100:.1f}%); "
              f"{r['distinct_wrong_sentences']} distinct of {r['distinct_sentences']}; top 10 give {r['wrong_from_top10_distinct']}; "
              f"4B also wrong on {r['4b_also_wrong'] * 100:.0f}%")
        print("  kinds: " + ", ".join(f"{k} {v} ({r['distinct_sentences_per_kind'][k]} distinct)" for k, v in r["kinds"].items()))
        for f, vals in r["by"].items():
            print(f"  {f}: " + "  ".join(f"{v} {d['rate'] * 100:.1f}% of {d['sentences']}" for v, d in vals.items()))
    args.output.write_text(json.dumps(report, indent=1))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
