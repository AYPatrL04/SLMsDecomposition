"""V: entailment verifiers for translation steps, trained only on public data (plan, Section 15).

A verifier reads a source text and one statement and gives P(supported). Statements are what the
translators wrote: a CLUTRR relation (`Samuel is Susan's son.`) or a MedCalc parameter value, which code
turns into a sentence ("The patient's creatinine is 1.2 mg/dL."). Completeness and structure stay
with code (`clutrr_flags`, `medcalc_flags`).

Verifiers:
- V0: a public entailment model used as is (DeBERTa-v3-large trained by its authors on MNLI, FEVER,
  ANLI, LingNLI and WANLI);
- V1: Qwen3.5-0.8B with LoRA on 20,000 public entailment pairs (MultiNLI, ANLI, WANLI, HANS, PAWS);
- V2: V1's pairs plus task pairs built only from the CLUTRR and MedCalc training splits.

Commands (data building runs on the Mac, which has internet access; the rest runs on the server):
    python -m slm_decomposition.verify download          # public sets into $SLM_EXTERNAL/nli
    python -m slm_decomposition.verify build             # data/verify: nli pairs, held-out items, units
    python -m slm_decomposition.verify pairs --mined OUT/mine --output OUT/pairs
    python -m slm_decomposition.verify score-qwen --adapter A.pt --output OUT/scores/v1
    python -m slm_decomposition.verify score-deberta --output OUT/scores/v0
    python -m slm_decomposition.verify score-logprob --size 0.8b --adapter-clutrr A --adapter-medcalc B --output D
"""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
import urllib.request

from . import clutrr, xtasks
from .clutrr import INVERSE, WORD, WORDS, word
from .common import load_config, read_json, select_model, sha256, write_json
from .panels import write_gz

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "verify"
NLI = clutrr.EXTERNAL / "nli"
CONTEXT = xtasks.CONTEXT

# Public entailment sets. Hugging Face parquet exports (file hashes are recorded in data/verify/manifest.json).
HF = "https://huggingface.co/api/datasets/{}/parquet/{}/{}/0.parquet"
SOURCES = {
    "mnli": {"repo": "nyu-mll/multi_nli", "files": {"train": HF.format("nyu-mll/multi_nli", "default", "train")},
             "license": "mostly OANC (free) and CC-BY-SA-3.0; see the dataset card", "take": 6000},
    "anli": {"repo": "facebook/anli", "files": {f"train_r{r}": HF.format("facebook/anli", "plain_text", f"train_r{r}")
                                               for r in (1, 2, 3)},
             "license": "CC-BY-NC-4.0", "take": 5000},
    "wanli": {"repo": "alisawuffles/WANLI", "files": {"train": HF.format("alisawuffles/WANLI", "default", "train")},
              "license": "CC-BY-4.0", "take": 5000},
    "hans": {"repo": "github.com/tommccoy1/hans@7299f6f6",
             "files": {"train": "https://raw.githubusercontent.com/tommccoy1/hans/"
                                "7299f6f657089ce06a0f98e7e81f8d0f5b7741ce/heuristics_train_set.txt"},
             "license": "MIT", "take": 2000},
    "paws": {"repo": "google-research-datasets/paws",
             "files": {"train": HF.format("google-research-datasets/paws", "labeled_final", "train")},
             "license": "PAWS terms (free to use with attribution)", "take": 2000},
}
V0 = {"checkpoint": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
      "revision": "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"}
ASK = "Does the text support the statement? Answer Yes or No."
# ProofWriter verifier (plan Section 26): a rule with an extra condition is logically implied by the right rule but is
# still a wrong translation, so this verifier is asked whether the text states the line, not whether it implies it.
PW_ASK = "Does the text state this fact or rule, with the same conditions and the same conclusion? Answer Yes or No."
ASKS = {"nli": ASK, "pw": PW_ASK}


def prompt(premise, statement, ask=ASK):
    return f"Text:\n{premise}\n\nStatement: {statement}\n\n{ask}"


def key(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]


# ---------------------------------------------------------------- public entailment data

def download():
    NLI.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, source in SOURCES.items():
        for split, url in source["files"].items():
            path = NLI / f"{name}-{split}{Path(url).suffix if 'github' in url else '.parquet'}"
            if not path.exists():
                print(f"downloading {name} {split}")
                request = urllib.request.Request(url, headers={"User-Agent": "research-data-download"})
                with urllib.request.urlopen(request, timeout=300) as response:
                    path.write_bytes(response.read())
            hashes[path.name] = sha256(path)
    write_json(NLI / "hashes.json", hashes)
    return hashes


def _parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def public_rows(name):
    """(premise, hypothesis, supported) for one public set; neutral and contradiction count as not supported."""
    out = []
    if name == "mnli":
        for r in _parquet(NLI / "mnli-train.parquet"):
            if r["label"] in (0, 1, 2):
                out.append((r["premise"], r["hypothesis"], r["label"] == 0))
    elif name == "anli":
        for rnd in (1, 2, 3):
            for r in _parquet(NLI / f"anli-train_r{rnd}.parquet"):
                out.append((r["premise"], r["hypothesis"], r["label"] == 0))
    elif name == "wanli":
        for r in _parquet(NLI / "wanli-train.parquet"):
            out.append((r["premise"], r["hypothesis"], r["gold"] == "entailment"))
    elif name == "hans":
        with open(NLI / "hans-train.txt", newline="") as handle:
            for r in csv.DictReader(handle, delimiter="\t"):
                out.append((r["sentence1"], r["sentence2"], r["gold_label"] == "entailment"))
    elif name == "paws":
        for r in _parquet(NLI / "paws-train.parquet"):
            out.append((r["sentence1"], r["sentence2"], r["label"] == 1))
    return out


def build_nli(seed=17):
    """20,000 pairs, half supported, with each set's quota split evenly between the two labels."""
    rows = []
    for name, source in SOURCES.items():
        labels = defaultdict(set)
        for p, h, y in public_rows(name):
            labels[(p, h)].add(y)
        pool = sorted((p, h, y) for (p, h), ys in labels.items() if len(ys) == 1 for y in ys)  # drop conflicts
        rng = random.Random(f"{seed}|{name}")
        rng.shuffle(pool)
        half = source["take"] // 2
        yes = [r for r in pool if r[2]][:half]
        no = [r for r in pool if not r[2]][:half]
        if len(yes) < half or len(no) < half:
            raise ValueError(f"{name}: not enough pairs for its quota")
        rows += [{"id": f"{name}-{key(p, h)}", "source": name, "premise": p, "statement": h, "label": bool(y)}
                 for p, h, y in yes + no]
    return rows


# ---------------------------------------------------------------- held-out training items (mining)

def clutrr_mine():
    """1,000 new stories from the training templates (k = 2, 3, 4, 6), not among the translator's stories."""
    rules, names, pools, _ = clutrr.load_source()
    rows = clutrr.build("mine", 31, rules, names, pools, spec=("train", (2, 3, 4, 6), 250))
    seen = {r["document"] for split in ("dev", "test") for r in read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")}
    seen |= {r["document"] for r in read_json(ROOT / "data/clutrr/train.json.gz")}
    rows = [r for r in rows if r["document"] not in seen]
    inputs = [{"id": r["id"], "k": r["k"], "document": r["document"], "question": r["question"]} for r in rows]
    references = {r["id"]: dict(r["reference"], k=r["k"]) for r in rows}
    return inputs, references


FRESH_SPLITS = {  # name: (plan section, splits whose stories must not be reused besides train/dev/test/mined)
    "test2": ("Plan Section 16 (V3): fresh CLUTRR-style test stories from the CLUTRR test templates", ()),
    "test3": ("Plan Section 21 (V6): fresh CLUTRR-style test stories, unseen by V4/V5 and every earlier test",
              ("test2",)),
    "test4": ("Plan Section 27 (HY): fresh CLUTRR-style test stories for the rules-then-neural hybrid, unseen by "
              "every earlier study", ("test2", "test3")),
    "test5": ("Plan Section 36 (F5): fresh CLUTRR-style test stories for the full-schedule 4B, unseen by every "
              "earlier study", ("test2", "test3", "test4")),
    "test6": ("Plan Section 37 (R1 and R2): fresh CLUTRR-style test stories for answers with a checked derivation and "
              "escalating before abstaining, unseen by every earlier study", ("test2", "test3", "test4", "test5")),
}


def clutrr_fresh(name="test2"):
    """Plan Sections 16 and 21: 1,800 fresh stories from CLUTRR's test templates, built like `test` (k = 2-20, 200 per
    length) with the split name in the seed; any story already used anywhere is dropped."""
    rules, names, pools, _ = clutrr.load_source()
    rows = clutrr.build(name, 0, rules, names, pools, spec=clutrr.SPLITS["test"])
    seen = {r["document"] for split in ("dev", "test", *FRESH_SPLITS[name][1])
            for r in read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")}
    seen |= {r["document"] for r in read_json(ROOT / "data/clutrr/train.json.gz")}
    seen |= {r["document"] for r in read_json(DATA / "clutrr-mine.inputs.json.gz")}
    kept = [r for r in rows if r["document"] not in seen]
    inputs = [{"id": r["id"], "k": r["k"], "document": r["document"], "question": r["question"]} for r in kept]
    references = {r["id"]: dict(r["reference"], k=r["k"]) for r in kept}
    return inputs, references, len(rows) - len(kept)


def clutrr_test2():
    return clutrr_fresh("test2")


def build_fresh(name="test2"):
    inputs, references, dropped = clutrr_fresh(name)
    out = ROOT / "data" / "clutrr"
    used = {r["id"] for split in ("dev", "test", *FRESH_SPLITS[name][1])
            for r in read_json(out / f"{split}.inputs.json.gz")}
    if used & {r["id"] for r in inputs}:
        raise AssertionError(f"{name} shares a story id with an earlier split")
    write_gz(out / f"{name}.inputs.json.gz", inputs)
    write_gz(out / f"{name}.references.json.gz", references)
    write_json(DATA / f"{name}-manifest.json", {
        "purpose": FRESH_SPLITS[name][0],
        "spec": {"pool": "test", "lengths": list(clutrr.SPLITS["test"][1]), "per_length": clutrr.SPLITS["test"][2],
                 "seed": f"clutrr|{name}|0|k|i"},
        "stories": len(inputs), "dropped_as_seen": dropped,
        "per_length": dict(Counter(str(r["k"]) for r in inputs)),
        "files": {n: sha256(out / n) for n in (f"{name}.inputs.json.gz", f"{name}.references.json.gz")}})
    print(f"{name}: {len(inputs)} stories ({dropped} dropped as already used)")


def build_test2():
    build_fresh("test2")


def medcalc_used(spec):
    """IDs of the training items the translators were trained on (xtasks.training_examples' choice)."""
    rows = read_json(ROOT / "data/medcalc/train.json.gz")
    used = set()
    for cid in sorted({r["calculator_id"] for r in rows}):
        pool = sorted((r for r in rows if r["calculator_id"] == cid and len(r["note"].split()) <= spec["max_note_words"]),
                      key=lambda r: hashlib.sha256(("pick|" + r["id"]).encode()).digest())
        used |= {r["id"] for r in pool[:spec["items_per_calculator"]]}
    return used


def medcalc_mine(per=40, max_words=1200):
    spec = load_config(ROOT / "configs/medcalc.yaml")["training"]
    used = medcalc_used(spec)
    rows = [r for r in read_json(ROOT / "data/medcalc/train.json.gz") if r["id"] not in used
            and len(r["note"].split()) <= max_words]
    chosen = []
    for cid in sorted({r["calculator_id"] for r in rows}):
        pool = sorted((r for r in rows if r["calculator_id"] == cid),
                      key=lambda r: hashlib.sha256(("mine|" + r["id"]).encode()).digest())
        chosen += pool[:per]
    inputs = [{k: r[k] for k in ("id", "calculator_id", "calculator", "output_type", "note", "question")} for r in chosen]
    references = {r["id"]: r["reference"] for r in chosen}
    return inputs, references


# ---------------------------------------------------------------- statements and premises

def clutrr_steps(row):
    """[(sentence, premise)] for one story: the premise is the sentence with up to CONTEXT earlier ones."""
    sentences = [s for s, _, _ in xtasks.segment(row["document"])]
    return [(s, " ".join(sentences[max(0, i - CONTEXT):i + 1])) for i, s in enumerate(sentences)]


def pw_steps(row):
    """ProofWriter (plan Section 22): [(sentence, premise)], the premise being the sentence with up to CONTEXT earlier ones."""
    s = row["sentences"]
    return [(x, " ".join(s[max(0, i - CONTEXT):i + 1])) for i, x in enumerate(s)]


def pw_flags(text, sentence, premise):
    """Deterministic checks on one ProofWriter translation (names only: crowd wording of attributes is V0's job)."""
    from . import proofwriter as pw
    read = pw.read_lines(text)
    if read is None:
        return ["format"]
    facts, rules = read
    flags = []
    named = sorted({n for n in pw.NAMES if re.search(rf"\b{n}\b", sentence)})
    if not facts and not rules and named:
        flags.append("none_with_name")
    if any(not re.search(rf"\b{n}\b", premise) for n, _ in facts):
        flags.append("name_not_in_text")
    if facts and any(n not in {f for f, _ in facts} for n in named):
        flags.append("named_person_missing")
    return flags


def pw_completeness(text, texts, premise, v0):
    """ProofWriter K: the share of supported canonical lines (stated by any of `texts`, V0 >= SUPPORTED against the
    premise) that this translation states; 1.0 when none is supported."""
    from . import proofwriter as pw
    supported = []
    for t in texts:
        for st in pw.statements(t) or []:
            x = v0.get(key(premise, st))
            if x is not None and x >= SUPPORTED and st not in supported:
                supported.append(st)
    if not supported:
        return 1.0
    mine = set(pw.statements(text) or [])
    return sum(st in mine for st in supported) / len(supported)


def clutrr_statements(text):
    facts = xtasks.read_relations(text)
    return None if facts is None else [f"{b} is {a}'s {xtasks.spell(w)}." for a, w, b in facts]


def medcalc_statement(parameter, value):
    kind = xtasks.kind(value)
    if value is None:
        return f"The note does not state the patient's {parameter}."
    if kind == "bool":
        return f"The patient has {parameter}." if value else f"The patient does not have {parameter}."
    if kind == "measurement":
        return f"The patient's {parameter} is {_number(value[0])} {value[1]}."
    if kind == "composite" and isinstance(value, list) and len(value) == 3:
        return f"The patient's {parameter} is {_number(value[1])} {value[2]} of {value[0]}."
    if kind in ("number", "string", "date"):
        return f"The patient's {parameter} is {_number(value) if kind == 'number' else value}."
    return f"The patient's {parameter} is {json.dumps(value, ensure_ascii=False)}."


def _number(x):
    return f"{x:g}" if isinstance(x, float) else str(x)


# ---------------------------------------------------------------- code checks

def clutrr_flags(text, sentence, premise, people):
    """Deterministic checks on one translated sentence; a non-empty list means the step failed.
    `people` are the story's names (a deployed system would take them from a name tagger)."""
    facts = xtasks.read_relations(text)
    if facts is None:
        return ["format"]
    flags = []
    named = [p for p in people if re.search(rf"\b{p}\b", sentence)]
    out = {x for a, _, b in facts for x in (a, b)}
    if not facts and len(named) >= 2:
        flags.append("none_with_two_names")
    if any(not re.search(rf"\b{n}\b", premise) for n in out):
        flags.append("name_not_in_text")
    if facts and any(p not in out for p in named):
        flags.append("named_person_missing")
    rels = defaultdict(set)
    for a, w, b in facts:
        rels[(a, b)].add(WORD[w][0])
    for (a, b), found in rels.items():
        back = rels.get((b, a))
        if back is None or not any(INVERSE[r] in back for r in found):
            flags.append("one_direction")
            break
    return flags


def clutrr_story_flags(texts):
    """Steps whose relations contradict another step's genders or relations (same story)."""
    genders, pairs, where = defaultdict(set), defaultdict(set), defaultdict(set)
    for i, text in enumerate(texts):
        for a, w, b in xtasks.read_relations(text) or []:
            rel, g = WORD[w]
            genders[b].add(g)
            k = (a, b, rel) if a < b else (b, a, INVERSE[rel])
            pairs[k[:2]].add(k[2])
            where[i].add((b, k[:2]))
    return {i for i, items in where.items() if any(len(genders[b]) > 1 or len(pairs[p]) > 1 for b, p in items)}


SUPPORTED = 0.5  # V0's own yes/no point: a relation scored at least this is "supported" (plan Section 16)


def completeness(text, texts, premise, v0):
    """Plan Section 16, CLUTRR: the share of supported relations that this translation implies. The supported
    relations are those stated by any of `texts` (both candidates) that V0 scores at least SUPPORTED against
    the premise; 1.0 when none is supported. `v0` maps key(premise, statement) to V0's score."""
    supported = []
    for t in texts:
        for a, w, b in xtasks.read_relations(t) or []:
            x = v0.get(key(premise, f"{b} is {a}'s {xtasks.spell(w)}."))
            if x is not None and x >= SUPPORTED and (a, w, b) not in supported:
                supported.append((a, w, b))
    if not supported:
        return 1.0
    stated = [f"{b} is {a}'s {w}." for a, w, b in xtasks.read_relations(text) or []]
    return sum(xtasks.holds(f, stated) for f in supported) / len(supported)


def medcalc_flags(row, parameter, text):
    ok, value = xtasks.read_value(text)
    if not ok:
        return ["format"]
    line = xtasks.parameter_formats()[(row["calculator_id"], parameter)]
    kind = xtasks.kind(value)
    if value is None:
        return []
    if line.startswith("one of") and json.dumps(value, ensure_ascii=False) not in line:
        return ["not_an_option"]
    wanted = {"a measurement": "measurement", "a plain number": "number", "true or false": "bool", "a date": "date"}
    for start, want in wanted.items():
        if line.startswith(start) and kind != want:
            return ["shape"]
    return []


# ---------------------------------------------------------------- scoring units (dev and test)

def units(task, split, sources):
    """Every (premise, statement) the verifiers score and every (prompt, text, size) the translators score.
    `sources` maps a translator size to its outputs.json for this task and split, or to a list of them (greedy,
    samples, feedback re-translations; plan Sections 18-19). A text of None (sentence not re-translated) is skipped.
    Every translation is scored under the plain translation prompt."""
    rows = read_json(ROOT / f"data/{task}/{split}.inputs.json.gz")
    lists = {size: ([paths] if isinstance(paths, (str, Path)) else list(paths)) for size, paths in sources.items()}
    outputs = [(size, {o["id"]: o for o in read_json(path)}) for size, paths in lists.items() for path in paths]
    entail, likelihood = {}, {}
    names = xtasks.training_parameters() if task == "medcalc" else None
    for row in rows:
        if task == "proofwriter":
            from . import proofwriter as pw
            steps = pw_steps(row)
            prompts = pw.prompts(row)
            for size, out in outputs:
                if row["id"] not in out:
                    continue
                for (sentence, premise), p, text in zip(steps, prompts, out[row["id"]]["texts"]):
                    if text is None:
                        continue
                    for statement in pw.statements(text) or []:
                        entail[key(premise, statement)] = {"premise": premise, "statement": statement}
                    likelihood[key(size, p, text)] = {"size": size, "prompt": p, "text": text}
        elif task == "clutrr":
            steps = clutrr_steps(row)
            sentences = [s for s, _ in steps]
            for size, out in outputs:
                if row["id"] not in out:
                    continue
                for i, ((sentence, premise), text) in enumerate(zip(steps, out[row["id"]]["texts"])):
                    if text is None:
                        continue
                    for statement in clutrr_statements(text) or []:
                        entail[key(premise, statement)] = {"premise": premise, "statement": statement}
                    p = xtasks.clutrr_prompt(sentences[max(0, i - CONTEXT):i], sentence)
                    likelihood[key(size, p, text)] = {"size": size, "prompt": p, "text": text}
        else:
            for size, out in outputs:
                for name, text in zip(names[row["calculator_id"]], out[row["id"]]["texts"]):
                    ok, value = xtasks.read_value(text)
                    if ok:
                        statement = medcalc_statement(name, value)
                        entail[key(row["note"], statement)] = {"premise": row["note"], "statement": statement}
                    p = xtasks.medcalc_prompt(row, name)
                    likelihood[key(size, p, text)] = {"size": size, "prompt": p, "text": text}
    return entail, likelihood


# ---------------------------------------------------------------- task pairs (training splits only)

def clutrr_pairs(inputs, references, mined, n, rng):
    """Half supported, half not. Negatives: a third from real translator errors, the rest edited gold."""
    positives, real_false, true_model, edited = [], [], [], []
    for row in inputs:
        ref = references[row["id"]]
        _, gold = xtasks.clutrr_gold(" ".join(c["text"] for c in ref["chunks"]), ref)
        world = [line for lines in gold for line in lines]
        people, gender = ref["people"], dict(zip(ref["people"], ref["genders"]))
        for i, ((sentence, premise), lines) in enumerate(zip(clutrr_steps(row), gold)):
            for line in lines:
                positives.append((premise, line))
                a, w, b = xtasks.read_relations(line)[0]
                rel, g = WORD[w]
                others = [p for p in people if p not in (a, b) and not re.search(rf"\b{p}\b", premise)]
                candidates = [f"{a} is {b}'s {xtasks.spell(w)}.",  # roles swapped
                              f"{b} is {a}'s {xtasks.spell(word(rng.choice([r for r in WORDS if r != rel]), g))}.",
                              f"{b} is {a}'s {xtasks.spell(word(rel, 'male' if g == 'female' else 'female'))}."]
                if others:
                    candidates.append(f"{rng.choice(others)} is {a}'s {xtasks.spell(w)}.")
                for c in candidates:
                    f = xtasks.read_relations(c)
                    if f and not xtasks.holds(f[0], world):
                        edited.append((premise, c))
            for out in mined.values():
                for statement in clutrr_statements(out[row["id"]]["texts"][i]) or []:
                    fact = xtasks.read_relations(statement)[0]
                    (true_model if xtasks.holds(fact, world) else real_false).append((premise, statement))
    return _balance(positives + true_model, real_false, edited, n, rng)


def _value_edits(value, note, rng):
    kind = xtasks.kind(value)
    out = []
    numbers = sorted({float(x) for x in re.findall(r"(?<![\d.])\d+(?:\.\d+)?", note)})
    if kind == "bool":
        out.append(not value)
    elif kind == "measurement":
        others = [x for x in numbers if not math.isclose(x, float(value[0]))]
        if others:
            out.append([rng.choice(others), value[1]])
        out.append([value[0], rng.choice([u for u in ("mg/dL", "mmol/L", "g/dL", "%", "kg", "cm", "years") if u != value[1]])])
        out.append(None)
    elif kind == "number":
        others = [x for x in numbers if not math.isclose(x, float(value))]
        if others:
            out.append(rng.choice(others))
        out.append(None)
    elif kind in ("string", "date"):
        out.append(None)
    return out


def medcalc_pairs(inputs, references, mined, n, rng):
    names = xtasks.training_parameters()
    formats = xtasks.parameter_formats()
    positives, real_false, true_model, edited = [], [], [], []
    for row in inputs:
        ref, note = references[row["id"]], row["note"]
        for j, name in enumerate(names[row["calculator_id"]]):
            gold = ref["entities"].get(name)
            positives.append((note, medcalc_statement(name, gold)))
            line = formats[(row["calculator_id"], name)]
            edits = _value_edits(gold, note, rng)
            if line.startswith("one of") and gold is not None:
                options = [json.loads(x) for x in re.findall(r'"[^"]*"', line.split(";")[0])]
                edits += [o for o in options if o != gold][:1]
            if gold is None:  # the note does not state it; a stated value is unsupported
                seen = [r for r in mined.values() if row["id"] in r and xtasks.read_value(r[row["id"]]["texts"][j])[1] is not None]
                edits += [xtasks.read_value(r[row["id"]]["texts"][j])[1] for r in seen[:1]]
            for e in edits:
                if not xtasks.same_value(e, gold):
                    edited.append((note, medcalc_statement(name, e)))
            for out in (o for o in mined.values() if row["id"] in o):
                ok, value = xtasks.read_value(out[row["id"]]["texts"][j])
                if ok:
                    pair = (note, medcalc_statement(name, value))
                    (true_model if xtasks.same_value(value, gold) else real_false).append(pair)
    return _balance(positives + true_model, real_false, edited, n, rng)


def _balance(positives, real_false, edited, n, rng):
    positives, real_false, edited = (set(x) for x in (positives, real_false, edited))
    conflicts = positives & (real_false | edited)  # e.g. one note reused by two calculators with different gold
    positives, real_false, edited = (sorted(x - conflicts) for x in (positives, real_false, edited))
    rng.shuffle(positives), rng.shuffle(real_false), rng.shuffle(edited)
    half = n // 2
    real = real_false[:min(len(real_false), half // 3 + 1)]
    negatives = real + [e for e in edited if e not in set(real)][:half - len(real)]
    if len(positives) < half or len(negatives) < half:
        raise ValueError(f"Not enough pairs: {len(positives)} supported, {len(negatives)} not")
    rows = [(p, s, True, "gold") for p, s in positives[:half]] + \
           [(p, s, False, "real" if i < len(real) else "edited") for i, (p, s) in enumerate(negatives)]
    return rows, {"supported": half, "real_errors": len(real), "edited": half - len(real),
                  "real_errors_available": len(real_false)}


def build_pairs(mined_dir, output, n=8000, seed=17):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report, task_rows = {}, []
    for task in ("clutrr", "medcalc"):
        inputs = read_json(DATA / f"{task}-mine.inputs.json.gz")
        references = read_json(DATA / f"{task}-mine.references.json.gz")
        mined = {size: {o["id"]: o for o in read_json(Path(mined_dir) / f"{task}-{size}" / "outputs.json")}
                 for size in ("0.8b", "4b")}
        if task == "medcalc":
            # Gold and edited pairs from every training note within the translators' length (all public
            # training data); real errors only from the held-out items (24 calculators have unused items).
            train = [r for r in read_json(ROOT / "data/medcalc/train.json.gz") if len(r["note"].split()) <= 1200]
            inputs, references = train, {r["id"]: r["reference"] for r in train}
        builder = clutrr_pairs if task == "clutrr" else medcalc_pairs
        rows, report[task] = builder(inputs, references, mined, n, random.Random(f"{seed}|{task}"))
        task_rows += [{"id": f"{task}-{key(p, s)}", "source": f"{task}-{kind}", "premise": p, "statement": s, "label": y}
                      for p, s, y, kind in rows]
    nli = read_json(DATA / "nli.json.gz")
    write_gz(output / "v2.json.gz", nli + task_rows)
    write_json(output / "report.json", dict(report, nli=len(nli), total=len(nli) + len(task_rows)))
    print(json.dumps(report))


def training_examples(source, spec):
    rows = read_json(source)
    rows.sort(key=lambda r: hashlib.sha256(("mix|" + r["id"]).encode()).digest())
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pair IDs")
    return [{"id": f"{r['id']}/entail", "prompt": prompt(r["premise"], r["statement"], ASKS[r.get("ask", "nli")]),
             "target": "Yes" if r["label"] else "No"} for r in rows]


def pw_attributes():
    from . import proofwriter as pw
    attrs = set()
    for row in read_json(ROOT / "data/proofwriter/train.json.gz"):
        for gold in row["reference"]["gold"]:
            facts, rules = pw.read_lines("\n".join(gold) or "None")
            attrs |= {a for _, a in facts} | {h for _, h in rules} | {c for conds, _ in rules for c in conds}
    return sorted(attrs)


def _pw_line(fact=None, rule=None):
    if fact:
        return f"{fact[0]} is {fact[1]}."
    conds, head = rule
    return f"If someone is {' and '.join(sorted(conds))} then they are {head}."


def pw_edits(line, sentence, attrs, names, rng, stated_facts=frozenset()):
    """Wrong versions of one gold line, of the kinds the translators produce (plan Section 26): a rule with an added
    condition (preferring an attribute word that appears in the sentence), a dropped condition, the conclusion
    swapped with a condition, another conclusion or condition; a fact with another attribute or another name."""
    from . import proofwriter as pw
    facts, rules = pw.read_lines(line)
    mentioned = [a for a in attrs if re.search(rf"\b{a}", sentence, re.I)]

    def other(exclude):
        pool = [a for a in mentioned if a not in exclude] or [a for a in attrs if a not in exclude]
        return rng.choice(pool)
    out = []
    for name, attr in facts:
        out.append(("fact_attribute", _pw_line(fact=(name, other({a for n, a in stated_facts if n == name} | {attr})))))
        out.append(("fact_name", _pw_line(fact=(rng.choice([n for n in names if n != name]), attr))))
    for conds, head in rules:
        out.append(("rule_added_condition", _pw_line(rule=(conds | {other(conds | {head})}, head))))
        if len(conds) > 1:
            drop = rng.choice(sorted(conds))
            out.append(("rule_dropped_condition", _pw_line(rule=(conds - {drop}, head))))
        swap = rng.choice(sorted(conds))
        out.append(("rule_reversed", _pw_line(rule=((conds - {swap}) | {head}, swap))))
        out.append(("rule_other_conclusion", _pw_line(rule=(conds, other(conds | {head})))))
        old = rng.choice(sorted(conds))
        out.append(("rule_other_condition", _pw_line(rule=((conds - {old}) | {other(conds | {head})}, head))))
    return out


def pw_pairs(split, n, seed=17, context_share=0.15):
    """Verifier pairs from ProofWriter's own NatLang split (plan Section 26): premise = a crowd sentence with up to
    CONTEXT earlier ones (as V0 sees it); statement = one canonical line. Supported: a gold line of the sentence
    (or, for context_share of the positives, of an earlier sentence in the premise). Not supported: an edit of a
    gold line of the sentence that is not a gold line of any sentence in the premise. Balanced 50/50. No translator
    output is used."""
    from . import proofwriter as pw
    rng = random.Random(f"{seed}|pw-pairs|{split}")
    if split == "train":
        rows = read_json(ROOT / "data/proofwriter/train.json.gz")
        golds = {r["id"]: r["reference"]["gold"] for r in rows}
    else:
        rows = read_json(ROOT / f"data/proofwriter/{split}.inputs.json.gz")
        golds = {k: v["gold"] for k, v in read_json(ROOT / f"data/proofwriter/{split}.references.json.gz").items()}
    attrs = pw_attributes()
    own, context, edited = [], [], []
    for row in rows:
        gold = golds[row["id"]]
        for i, (sentence, premise) in enumerate(pw_steps(row)):
            here = [pw.statements(g)[0] for g in gold[i]]
            earlier = [pw.statements(g)[0] for j in range(max(0, i - CONTEXT), i) for g in gold[j]]
            stated = pw.read_lines("\n".join(here + earlier) or "None")
            own += [(premise, s, "gold") for s in here]
            context += [(premise, s, "gold_context") for s in earlier]
            for g in here:
                for kind, s in pw_edits(g, sentence, attrs, pw.NAMES, rng, stated[0]):
                    f, r = pw.read_lines(s)
                    if not (f & stated[0]) and not (r & stated[1]):
                        edited.append((premise, pw.statements(s)[0], kind))
    for x in (own, context, edited):
        rng.shuffle(x)
    half = n // 2
    n_context = min(len(context), round(half * context_share))
    positives = context[:n_context] + own[:half - n_context]
    by_kind = defaultdict(list)
    for e in edited:
        by_kind[e[2]].append(e)
    negatives, kinds = [], sorted(by_kind)
    while len(negatives) < half:  # equal share of each edit kind while it lasts
        for k in kinds:
            if by_kind[k] and len(negatives) < half:
                negatives.append(by_kind[k].pop())
        if not any(by_kind.values()):
            raise ValueError(f"Only {len(negatives)} edited pairs")
    if len(positives) < half:
        raise ValueError(f"Only {len(positives)} supported pairs")
    out = [{"id": f"pw-{key(p, s)}", "source": f"proofwriter-{kind}", "premise": p, "statement": s, "label": y, "ask": "pw"}
           for (p, s, kind), y in [(x, True) for x in positives] + [(x, False) for x in negatives]]
    labels = defaultdict(set)
    for r in out:
        labels[r["id"]].add(r["label"])
    conflicts = sum(len(v) > 1 for v in labels.values())
    if conflicts:
        raise ValueError(f"{conflicts} pairs labelled both ways")
    seen, unique = set(), []
    for r in out:  # the same sentence and line can occur in several theories
        if r["id"] not in seen:
            seen.add(r["id"])
            unique.append(r)
    out = unique
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- scorers

def _batches(lengths, budget):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batch, width = [], 0
    for i in order:
        if batch and max(width, lengths[i]) * (len(batch) + 1) > budget:
            yield batch
            batch, width = [], 0
        batch.append(i)
        width = max(width, lengths[i])
    if batch:
        yield batch


def _forward(wrapper, tokenizer, sequences, positions, budget, reduce):
    """Teacher-forced forward passes, right-padded (a causal model ignores later padding); `reduce` maps
    one row's logits at its `positions` (next-token logits) to a number."""
    import torch
    lm = wrapper.lm
    device = next(lm.parameters()).device
    out = [None] * len(sequences)
    for batch in _batches([len(s) for s in sequences], budget):
        width = max(len(sequences[i]) for i in batch)
        ids = torch.tensor([sequences[i] + [tokenizer.pad_token_id] * (width - len(sequences[i])) for i in batch],
                           device=device)
        with torch.inference_mode():
            states = lm.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                              return_dict=True).last_hidden_state
            for row, i in enumerate(batch):
                logits = lm.lm_head(states[row, positions[i]]).float()
                out[i] = reduce(i, logits)
    return out


def score_qwen(config_path, size, adapter, unit_files, output, budget=24576, ask=ASK):
    """P(Yes) against P(No) for the first answer token, from a trained 0.8B verifier. Unit files map keys to
    {premise, statement}; a pairs file (list of rows with an id) is scored by id."""
    import torch
    from .model import encode_chat, load_adapter, load_model
    config = select_model(load_config(config_path), size)
    wrapper, tok = load_model(config["model"])
    load_adapter(wrapper, adapter)
    yes, no = (tok.encode(w, add_special_tokens=False) for w in ("Yes", "No"))
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("'Yes' and 'No' must be single tokens")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for path in unit_files:
        rows = read_json(path)
        if isinstance(rows, list):
            rows = {r["id"]: r for r in rows}
        keys = sorted(rows)
        sequences = [encode_chat(tok, prompt(rows[k]["premise"], rows[k]["statement"], ask)) for k in keys]
        started = time.perf_counter()
        scores = _forward(wrapper, tok, sequences, [[len(s) - 1] for s in sequences], budget,
                          lambda i, logits: float(torch.softmax(logits[0, [yes[0], no[0]]], -1)[0]))
        write_json(output / Path(path).name.replace(".json.gz", ".json"), dict(zip(keys, scores)))
        print(f"{Path(path).name}: {len(keys)} statements in {time.perf_counter() - started:.0f} s", flush=True)
    write_json(output / "receipt.json", {"adapter": sha256(adapter), "files": [str(p) for p in unit_files]})


def score_logprob(config_path, size, adapters, unit_files, output, budget=24576, shard=None):
    """Mean token log-probability (EOS included) of each translation under the translator that wrote it.
    `shard` (i, n) scores every n-th translation from the i-th (1-based), into its own file, so n jobs can share it."""
    import torch
    from .model import encode_chat, load_adapter, load_model
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = select_model(load_config(config_path), size)
    wrapper, tok = load_model(config["model"])
    loaded = None
    for task, path in unit_files:
        if loaded != task:
            from . import lora
            if loaded is None:
                load_adapter(wrapper, adapters[task])
            else:
                lora.restore(wrapper, torch.load(adapters[task], map_location="cpu", weights_only=True)["adapter"])
            loaded = task
        rows = {k: v for k, v in read_json(path).items() if v["size"] == size}
        keys = sorted(rows)
        if shard:
            keys = keys[shard[0] - 1::shard[1]]
        sequences, positions, targets = [], [], []
        for k in keys:
            prefix = encode_chat(tok, rows[k]["prompt"])
            target = tok.encode(rows[k]["text"], add_special_tokens=False) + [tok.eos_token_id]
            sequences.append(prefix + target[:-1])
            positions.append(list(range(len(prefix) - 1, len(prefix) + len(target) - 1)))
            targets.append(target)
        started = time.perf_counter()

        def mean_logprob(i, logits):
            lp = torch.log_softmax(logits, -1)
            return float(lp[torch.arange(len(targets[i])), torch.tensor(targets[i], device=lp.device)].mean())
        scores = _forward(wrapper, tok, sequences, positions, budget, mean_logprob)
        part = f".part{shard[0]}of{shard[1]}" if shard else ""
        write_json(output / Path(path).name.replace(".json.gz", f"{part}-{size}.json"), dict(zip(keys, scores)))
        print(f"{Path(path).name} ({size}): {len(keys)} translations in {time.perf_counter() - started:.0f} s", flush=True)
    write_json(output / f"receipt-{size}.json", {task: sha256(p) for task, p in adapters.items()})


def score_deberta(unit_files, output, window=400, stride=300, batch_size=64, local=False):
    """V0: P(entailment) from the public DeBERTa model; long premises are read in overlapping windows
    and the highest score is kept."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(V0["checkpoint"], revision=V0["revision"], local_files_only=local)
    model = AutoModelForSequenceClassification.from_pretrained(V0["checkpoint"], revision=V0["revision"],
                                                               local_files_only=local)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()  # float32: DeBERTa-v3 is known to overflow in float16
    entail = next(i for i, label in model.config.id2label.items() if label.lower().startswith("entail"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for path in unit_files:
        rows = read_json(path)
        keys = sorted(rows)
        pieces = []  # (unit index, premise window, statement)
        for i, k in enumerate(keys):
            ids = tok(rows[k]["premise"], add_special_tokens=False)["input_ids"]
            starts = range(0, max(1, len(ids) - window + stride), stride) if len(ids) > window else [0]
            for s in starts:
                pieces.append((i, tok.decode(ids[s:s + window]), rows[k]["statement"]))
        best = [0.0] * len(keys)
        started = time.perf_counter()
        for start in range(0, len(pieces), batch_size):
            chunk = pieces[start:start + batch_size]
            enc = tok([p for _, p, _ in chunk], [h for _, _, h in chunk], truncation="only_first", max_length=512,
                      padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                probs = torch.softmax(model(**enc).logits.float(), -1)[:, entail].tolist()
            for (i, _, _), p in zip(chunk, probs):
                best[i] = max(best[i], p)
        write_json(output / Path(path).name.replace(".json.gz", ".json"), dict(zip(keys, best)))
        print(f"{Path(path).name}: {len(keys)} statements, {len(pieces)} windows in "
              f"{time.perf_counter() - started:.0f} s", flush=True)
    write_json(output / "receipt.json", V0)


# ---------------------------------------------------------------- build (Mac)

CANDIDATES = {  # translator outputs scored by the verifiers: the X2-2 adapters chosen on dev
    ("clutrr", "dev"): {"0.8b": "runs/a6000/x2-translate-2/out/clutrr-0.8b/dev-final/outputs.json",
                        "4b": "runs/a6000/x2-translate-2/out/clutrr-4b/dev-update-100/outputs.json"},
    ("clutrr", "test"): {"0.8b": "runs/a6000/x2-test-1/out/clutrr-0.8b/test-final/outputs.json",
                         "4b": "runs/a6000/x2-test-1/out/clutrr-4b/test-update-100/outputs.json"},
    ("medcalc", "dev"): {"0.8b": "runs/a6000/x2-translate-2/out/medcalc-0.8b/dev-final/outputs.json",
                         "4b": "runs/a6000/x2-translate-2/out/medcalc-4b/dev-update-250/outputs.json"},
    ("medcalc", "test"): {"0.8b": "runs/a6000/x2-test-1/out/medcalc-0.8b/test-final/outputs.json",
                          "4b": "runs/a6000/x2-test-1/out/medcalc-4b/test-update-250/outputs.json"},
}


FRESH = {  # Plan Section 16: the same translators on the fresh CLUTRR stories (run v3-test2-1)
    ("clutrr", "test2"): {"0.8b": "runs/a6000/v3-test2-1/out/clutrr-0.8b/test2-final/outputs.json",
                          "4b": "runs/a6000/v3-test2-1/out/clutrr-4b/test2-update-100/outputs.json"},
    # Plan Section 17: CLUTRR's own released test sets (run v3-release-1)
    ("clutrr", "release"): {"0.8b": "runs/a6000/v3-release-1/out/clutrr-0.8b/release-final/outputs.json",
                            "4b": "runs/a6000/v3-release-1/out/clutrr-4b/release-update-100/outputs.json"},
}


def write_units(task, split, sources, output, cross=False):
    """Scoring units for one split from translator outputs that exist only on the server (runs v3-test2-1, v3-release-1).
    `cross` (plan Section 26): every translation is also scored by the other translator(s), not only by its author."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    entail, likelihood = units(task, split, sources)
    if cross:
        for v in list(likelihood.values()):
            for size in sources:
                likelihood[key(size, v["prompt"], v["text"])] = {"size": size, "prompt": v["prompt"], "text": v["text"]}
    write_gz(output / f"units-{task}-{split}.json.gz", entail)
    write_gz(output / f"likelihood-{task}-{split}.json.gz", likelihood)
    print(f"{task}-{split}: {len(entail)} statements, {len(likelihood)} translations")


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    files = {}
    nli = build_nli()
    write_gz(DATA / "nli.json.gz", nli)
    files["nli.json.gz"] = sha256(DATA / "nli.json.gz")
    for task, maker in (("clutrr", clutrr_mine), ("medcalc", medcalc_mine)):
        inputs, references = maker()
        write_gz(DATA / f"{task}-mine.inputs.json.gz", inputs)
        write_gz(DATA / f"{task}-mine.references.json.gz", references)
        files[f"{task}-mine.inputs.json.gz"] = sha256(DATA / f"{task}-mine.inputs.json.gz")
    counts = {}
    for (task, split), sources in CANDIDATES.items():
        entail, likelihood = units(task, split, {s: ROOT / p for s, p in sources.items()})
        write_gz(DATA / f"units-{task}-{split}.json.gz", entail)
        write_gz(DATA / f"likelihood-{task}-{split}.json.gz", likelihood)
        counts[f"{task}-{split}"] = {"statements": len(entail), "translations": len(likelihood)}
        files[f"units-{task}-{split}.json.gz"] = sha256(DATA / f"units-{task}-{split}.json.gz")
    hashes = read_json(NLI / "hashes.json")
    write_json(DATA / "manifest.json", {
        "public_sources": {n: {"repo": s["repo"], "license": s["license"], "take": s["take"],
                               "files": {Path(u).name: u for u in s["files"].values()}} for n, s in SOURCES.items()},
        "downloaded_file_sha256": hashes, "nli_sources": dict(Counter(r["source"] for r in nli)),
        "v0": V0, "candidates": {f"{t}-{s}": v for (t, s), v in CANDIDATES.items()}, "units": counts, "files": files})
    print(json.dumps(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    sub.add_parser("build")
    sub.add_parser("build-test2")
    p = sub.add_parser("build-fresh")
    p.add_argument("--name", required=True, choices=sorted(FRESH_SPLITS))
    p = sub.add_parser("units")
    p.add_argument("--task", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--source", action="append", required=True, help="size=path/to/outputs.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cross", action="store_true", help="Also score every translation under the other translator")
    p = sub.add_parser("pw-pairs", help="ProofWriter verifier pairs from a split's gold lines (plan Section 26)")
    p.add_argument("--split", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--mined", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score-qwen")
    p.add_argument("--config", type=Path, default=Path("configs/verify.yaml"))
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ask", choices=sorted(ASKS), default="nli", help="The question the verifier was trained with")
    p = sub.add_parser("score-deberta")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score-logprob")
    p.add_argument("--size", required=True)
    p.add_argument("--adapter-clutrr", type=Path, required=True)
    p.add_argument("--adapter-medcalc", type=Path, required=True)
    p.add_argument("--adapter-proofwriter", type=Path, help="Needed only for ProofWriter units (plan Section 22)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shard", help="i/n: score every n-th translation from the i-th (1-based)")
    for q in sub.choices.values():
        q.add_argument("--limit-files", nargs="*", help="Score only these unit files (smoke tests)")
    args = parser.parse_args()
    unit_files = [Path(f) for f in args.limit_files] if args.limit_files else \
        [DATA / f"units-{t}-{s}.json.gz" for t, s in CANDIDATES]
    if args.command == "download":
        download()
    elif args.command == "build":
        build()
    elif args.command == "build-test2":
        build_test2()
    elif args.command == "build-fresh":
        build_fresh(args.name)
    elif args.command == "units":
        sources = {}
        for x in args.source:
            size, path = x.split("=", 1)
            sources.setdefault(size, []).append(path)
        write_units(args.task, args.split, sources, args.output, args.cross)
    elif args.command == "pw-pairs":
        rows = pw_pairs(args.split, args.n)
        write_gz(args.output, rows)
        print(json.dumps({"pairs": len(rows), "sources": dict(Counter(r["source"] for r in rows))}))
    elif args.command == "pairs":
        build_pairs(args.mined, args.output)
    elif args.command == "score-qwen":
        score_qwen(args.config, "0.8b", args.adapter, unit_files, args.output, ask=ASKS[args.ask])
    elif args.command == "score-deberta":
        score_deberta(unit_files, args.output)
    else:
        files = [(f.name.split("-")[1], f) for f in
                 ([Path(str(f).replace("units-", "likelihood-")) for f in unit_files])]
        score_logprob(Path("configs/clutrr.yaml"), args.size,
                      {"clutrr": args.adapter_clutrr, "medcalc": args.adapter_medcalc,
                       **({"proofwriter": args.adapter_proofwriter} if args.adapter_proofwriter else {})}, files, args.output,
                      shard=tuple(int(x) for x in args.shard.split("/")) if args.shard else None)


if __name__ == "__main__":
    main()
