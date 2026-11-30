"""Translation pipelines for the new tasks (plan, Section 14): the model translates, code solves.

CLUTRR: code splits the story into sentences; the model rewrites each sentence (with up to CONTEXT
earlier sentences) as canonical relations, one per line, `B is A's son.`, or `None`; code composes the
relations along the chain with CLUTRR's sound rules and answers the question.

MedCalc-Bench Verified: for each parameter of the item's calculator, the model reads the note and
writes that parameter as JSON (`[140.0, "mm hg"]`, `true`, `"Female"`, ...) or `null` when the note
does not state it; code runs the reference calculator (data/medcalc/calculators, verified to
reproduce every gold answer from the gold parameters) and checks the accepted range.

ProofWriter NatLang (plan Section 22; module proofwriter): the model rewrites each crowd sentence as canonical
facts and rules; code chains the rules and answers every question of the theory (True, False, Unknown).

Condition T0 only: no checks and no repair.

    python -m slm_decomposition.xtasks run --task clutrr --config configs/clutrr.yaml --model 0.8b \
        --adapter A/adapter.pt --inputs data/clutrr/dev.inputs.json.gz --output OUT
    python -m slm_decomposition.xtasks score --run OUT --references data/clutrr/dev.references.json.gz
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import sys

from filelock import FileLock

from . import proofwriter as pw
from .clutrr import INVERSE, WORD, word
from .common import load_config, read_json, select_model, sha256, write_json
from .ladder import Ledger, ModelRunner, request, request_key

ROOT = Path(__file__).resolve().parents[2]
MODULES = ("common", "xtasks", "clutrr", "ladder", "model", "lora")
CONTEXT = 3

# ---------------------------------------------------------------- CLUTRR

# CLUTRR's family composition rules minus the two unsound ones (clutrr.UNSOUND); checked against the
# source YAML by tests/test_xtasks.py when the checkout is present.
RULES = {"child": {"child": "grand", "SO": "in-law", "sibling": "child"},
         "inv-child": {"child": "sibling", "inv-child": "inv-grand", "sibling": "inv-un"},
         "SO": {"inv-child": "inv-in-law", "grand": "grand", "child": "child"},
         "sibling": {"sibling": "sibling", "inv-grand": "inv-grand", "child": "un", "inv-child": "inv-child"},
         "grand": {"sibling": "grand"}}
# CLUTRR's full rule store, the two unsound rules included: what the labels of CLUTRR's own released test
# sets follow (plan Section 17). Checked against the source YAML by tests/test_xtasks.py.
RELEASE_RULES = {a: dict(row) for a, row in RULES.items()}
RELEASE_RULES["child"].update({"inv-grand": "inv-child", "inv-un": "sibling"})
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
STATEMENT = re.compile(r"^([A-Z][A-Za-z]+) is ([A-Z][A-Za-z]+)'s ([a-z]+(?:-in-law)?)\.?$")
QUERY = re.compile(r"^How is ([A-Z][A-Za-z]+) related to ([A-Z][A-Za-z]+)\?")
KIN = ("Rewrite the sentence as family relations, one per line, in the form '<name> is <name>'s <relation>.' "
       "Relations: son, daughter, father, mother, husband, wife, brother, sister, grandson, granddaughter, "
       "grandfather, grandmother, son-in-law, daughter-in-law, father-in-law, mother-in-law, nephew, niece, "
       "uncle, aunt. Write each relation in both directions (for example 'Ann is Bob's mother.' and then "
       "'Bob is Ann's son.'). Use the earlier sentences only to resolve pronouns and names. Write 'None' if "
       "the sentence states no family relation.")


def spell(w):
    return "niece" if w == "neice" else w


def unspell(w):
    return "neice" if w == "niece" else w


def segment(document):
    """Sentences with their character spans in the document."""
    out, start = [], 0
    for piece in SPLIT.split(document):
        begin = document.index(piece, start)
        out.append((piece, begin, begin + len(piece)))
        start = begin + len(piece)
    return out


def both_directions(a, w, b, gender_of_a):
    """'B is A's w.' and its inverse 'A is B's w'.', which states A's gender as well."""
    rel, _ = WORD[w]
    return [f"{b} is {a}'s {spell(w)}.", f"{a} is {b}'s {spell(word(INVERSE[rel], gender_of_a))}."]


def clutrr_gold(document, reference):
    """Gold relations per sentence. Each chunk edge goes to the first sentence of its chunk by which both
    people have been named (in that sentence or an earlier sentence of the chunk, which the translator
    sees as context); 'Their brother, Jackson, ...' and 'His name is Alonzo.' are where those facts are
    completed. Falls back to the last sentence of the chunk that names either person, then the first."""
    sentences = segment(document)
    gold = [[] for _ in sentences]
    gender = dict(zip(reference["people"], reference["genders"]))
    has = lambda name, i: re.search(rf"\b{name}\b", sentences[i][0]) is not None  # noqa: E731
    position = 0
    for chunk in reference["chunks"]:
        begin = document.index(chunk["text"], position)
        end = begin + len(chunk["text"])
        position = end
        inside = [i for i, (_, b, e) in enumerate(sentences) if b < end and e > begin]
        for a, w, b in chunk["edges"]:
            pick = next((i for n, i in enumerate(inside)
                         if any(has(a, j) for j in inside[:n + 1]) and any(has(b, j) for j in inside[:n + 1])), None)
            if pick is None:
                pick = next((i for i in reversed(inside) if has(a, i) or has(b, i)), inside[0])
            gold[pick] += both_directions(a, w, b, gender[a])
    return [s for s, _, _ in sentences], gold


def clutrr_prompt(context, sentence):
    earlier = "\n".join(context) if context else "(none)"
    return f"Earlier sentences:\n{earlier}\nSentence: {sentence}\n\n{KIN}"


def read_relations(text):
    """[(A, word, B)] from a translation, [] for 'None', None if a line does not parse."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].rstrip(".").casefold() == "none":
        return []
    out = []
    for line in lines:
        m = STATEMENT.match(line)
        if not m or unspell(m.group(3)) not in WORD:
            return None
        out.append((m.group(2), unspell(m.group(3)), m.group(1)))
    return out or None


def holds(fact, world):
    """Is 'B is A's w' true of the story? `world` is the story's gold translation (all sentences)."""
    a, w, b = fact
    return clutrr_solve(world, f"How is {b} related to {a}?")[0] in (w, spell(w))


def relations_correct(text, gold, world):
    """A sentence's translation is right when it parses, every relation it states is true of the story
    (with the right genders), and the relations it states give each gold relation of the sentence,
    gender included. Any equivalent set of facts counts: 'Amy is Maria's sister' and 'Lucinda is
    Maria's sister' give 'Lucinda is Amy's sister'."""
    facts = read_relations(text)
    if facts is None:
        return False
    if not all(holds(f, world) for f in facts):
        return False
    stated = [f"{b} is {a}'s {w}." for a, w, b in facts]
    return all(holds(f, stated) for g in gold for f in read_relations(g))


def clutrr_solve(texts, question):
    """Compose the translated relations from the question's second person to its first."""
    m = QUERY.match(question)
    if not m:
        return None, "bad_question"
    target, source = m.group(1), m.group(2)
    edges, genders = defaultdict(list), {}
    for text in texts:
        facts = read_relations(text)
        if facts is None:
            return None, "malformed_statement"
        for a, w, b in facts:
            rel, g = WORD[w]
            genders[b] = g
            if rel == "SO":  # CLUTRR's couples are a husband and a wife
                genders.setdefault(a, "male" if g == "female" else "female")
            edges[a].append((rel, b))
            edges[b].append((INVERSE[rel], a))
    frontier, seen = [(source, None)], {(source, None)}
    while frontier:
        nxt = []
        for person, rel in frontier:
            for r, other in edges.get(person, []):
                composed = r if rel is None else RULES.get(rel, {}).get(r)
                if composed is None or (other, composed) in seen or other == source:
                    continue
                if other == target:
                    if target not in genders:
                        return None, "unknown_gender"
                    return word(composed, genders[target]), "solved"
                seen.add((other, composed))
                nxt.append((other, composed))
        frontier = nxt
    return None, "unsolved"


def clutrr_solve_any_order(texts, question, rules=None):
    """Plan Section 17: the same sound rules as clutrr_solve, applied in any order. clutrr_solve composes
    left to right from the question's second person, so it cannot answer 'Stanley's daughter Sandra, her
    husband James, his daughter Teresa' (no rule for son-in-law's daughter), which CLUTRR's own proofs
    solve as husband's daughter = daughter, then daughter's daughter. Here every pair of known relations
    that a rule combines adds a new one, round by round, until nothing changes; a relation found in an
    earlier round is kept over a later one, so the shortest derivation wins, as in clutrr_solve.
    `rules` defaults to the sound RULES; RELEASE_RULES gives CLUTRR's own conventions."""
    rules = RULES if rules is None else rules
    m = QUERY.match(question)
    if not m:
        return None, "bad_question"
    target, source = m.group(1), m.group(2)
    known, genders = {}, {}
    for text in texts:
        facts = read_relations(text)
        if facts is None:
            return None, "malformed_statement"
        for a, w, b in facts:
            rel, g = WORD[w]
            genders[b] = g
            if rel == "SO":
                genders.setdefault(a, "male" if g == "female" else "female")
            if a != b:
                known.setdefault((a, b), rel)
                known.setdefault((b, a), INVERSE[rel])
    while (source, target) not in known:
        by_start = defaultdict(list)
        for (a, b), r in sorted(known.items()):
            by_start[a].append((b, r))
        new = {}
        for (a, b), r1 in sorted(known.items()):
            for c, r2 in by_start[b]:
                composed = rules.get(r1, {}).get(r2)
                if composed is None or c == a or (a, c) in known or (a, c) in new:
                    continue
                new[(a, c)] = composed
        if not new:
            return None, "unsolved"
        for (a, c), r in new.items():
            known[(a, c)] = r
            known.setdefault((c, a), INVERSE[r])
    if target not in genders:
        return None, "unknown_gender"
    return word(known[(source, target)], genders[target]), "solved"


# ---------------------------------------------------------------- MedCalc

CALCULATORS = ROOT / "data" / "medcalc" / "calculators"
META = {"file path", "explanation function", "calculator name", "type", "question", "Question"}
# The MME calculator (ID 49) takes a dose and doses per day for each drug of its conversion table
# (calculators/mme.py, `mme_drug`); its schema entry lists no parameters.
MME_DRUGS = ("Codeine", "FentaNYL buccal", "HYDROcodone", "HYDROmorphone", "Methadone", "Morphine", "OxyCODONE",
             "OxyMORphone", "Tapentadol", "TraMADol", "Buprenorphine")
EXTRACT = ("Write this parameter's value from the note as JSON in the format given, or null if the note "
           "does not state it. Use the patient's values when first admitted, before treatment. Reply with the "
           "JSON only.")
# The calculator interface (data/medcalc/calculators): the categories each calculator accepts. Shapes,
# units and examples of the other parameters come from the training gold (`parameter_formats`).
GCS = "glasgow_coma_score.py"
OPTIONS = {
    (15, "Ascites"): ["absent", "slight", "moderate"],
    (15, "Encephalopathy"): ["No Encephalopathy", "Grade 1-2", "Grade 3-4"],
    (18, "Suspicion History"): ["Slightly suspicious", "Moderately suspicious", "Highly suspicious"],
    (18, "Electrocardiogram Test"): ["Normal", "Non-specific repolarization disturbance", "Significant ST deviation"],
    (18, "Initial troponin"): ["less than or equal to normal limit",
                               "between the normal limit or up to three times the normal limit",
                               "greater than three times normal limit"],
    (21, "Best eye response"): ["eyes open spontaneously", "eye opening to verbal command", "eye opening to pain",
                                "no eye opening", "not testable"],
    (21, "Best verbal response"): ["oriented", "confused", "inappropriate words", "incomprehensible sounds",
                                   "no verbal response", "not testable"],
    (21, "Best motor response"): ["obeys commands", "localizes pain", "withdrawal from pain", "flexion to pain",
                                  "extension to pain", "no motor response"],
    (28, "Surgery Type"): ["Nonoperative", "Emergency", "Elective"],
    (32, "Liver disease severity"): ["none", "mild", "moderate to severe"],
    (32, "Diabetes mellitus"): ["none or diet-controlled", "uncomplicated", "end-organ damage"],
    (32, "Solid tumor"): ["none", "localized", "metastatic"],
    (36, "Surgery Type"): ["none", "minor", "major", "laparoscopic", "arthroscopic",
                           "elective major lower extremity arthroplasty"],
    (36, "Mobility"): ["normal", "on bed rest", "confined to bed >72 hours"],
    (9, "Race"): ["Black", "White", "Asian", "Hispanic", "Other"],
}
STEROIDS = ["Betamethasone IV", "Cortisone PO", "Dexamethasone IV", "Dexamethasone PO", "Hydrocortisone IV",
            "Hydrocortisone PO", "MethylPrednisoLONE IV", "MethylPrednisoLONE PO", "PrednisoLONE PO",
            "PredniSONE PO", "Triamcinolone IV"]
OPTIONS[(24, "target steroid")] = STEROIDS
# Parameters with no value in the training gold: their shape, from the calculator code.
UNSEEN = {(10, "weight"): [70.0, "kg"], (17, "age"): [60, "years"], (28, "Mean arterial pressure"): [85, "mm Hg"],
          (43, "DOBUTamine"): [5, "mcg/kg/min"], (43, "norEPINEPHrine"): [0.1, "mcg/kg/min"],
          (43, "EPINEPHrine"): [0.1, "mcg/kg/min"]}
_FORMATS = {}
# Unit spellings the calculators' converters accept, for mapping 'mm hg', 'umol/L', 'feet', ... to them.
UNIT_WORDS = {"feet": "ft", "foot": "ft", "inch": "in", "inches": "in", "pounds": "lbs", "lb": "lbs",
              "mm³": "mm^3", "mcl": "µL", "ul": "µL", "mcg": "µg", "ug": "µg", "umol": "µmol", "mm": "mmol",
              "meq": "mEq", "mmhg": "mm Hg", "kg/m2": "kg/m^2", "kg/m²": "kg/m^2", "°c": "degrees celsius",
              "°f": "degrees fahrenheit", "c": "degrees celsius", "f": "degrees fahrenheit"}
_FUNCTIONS = {}


def schema():
    return json.loads((CALCULATORS / "name_to_python.json").read_text())


def parameters(calculator_id, extra=()):
    """The calculator's parameter names (dataset spelling), plus names seen in its training items."""
    names = [k for k in schema()[str(calculator_id)] if k not in META]
    if calculator_id == 49:
        names = [f"{drug} {part}" for drug in MME_DRUGS for part in ("Dose", "Dose Per Day")]
    return names + sorted(set(extra) - set(names))


def training_parameters():
    rows = read_json(ROOT / "data" / "medcalc" / "train.json.gz")
    seen = defaultdict(set)
    for r in rows:
        seen[r["calculator_id"]] |= set(r["reference"]["entities"])
    return {cid: parameters(cid, seen[cid]) for cid in map(int, schema())}


def kind(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "date" if re.fullmatch(r"\d{2}/\d{2}/\d{4}", value) else "string"
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], (int, float)) and isinstance(value[1], str):
        return "measurement"
    return "composite"


def parameter_formats():
    """{(calculator_id, name): format line} from the training gold and the calculator code."""
    if _FORMATS:
        return _FORMATS
    seen = defaultdict(list)
    for r in read_json(ROOT / "data" / "medcalc" / "train.json.gz"):
        for name, value in r["reference"]["entities"].items():
            if value is not None:
                seen[(r["calculator_id"], name)].append(value)
    for cid, names in training_parameters().items():
        for name in names:
            key, values = (cid, name), seen.get((cid, name), [])
            if cid == 49 and not values:  # other drugs of the MME table show the shape
                part = "Dose Per Day" if name.endswith("Dose Per Day") else "Dose"
                values = [v for (c, n), vs in seen.items() if c == 49 and n.endswith(part) and
                          (part == "Dose Per Day" or not n.endswith("Per Day")) for v in vs]
            if key in UNSEEN:
                values = [UNSEEN[key]]
            kinds = Counter(map(kind, values))
            main = kinds.most_common(1)[0][0] if kinds else "bool"
            if key in OPTIONS or name == "sex":
                options = OPTIONS.get(key, ["Female", "Male"])
                line = "one of " + ", ".join(json.dumps(o) for o in options)
            elif cid == 24 and name == "input steroid":
                line = ('["<steroid and route>", dose, "unit"], for example ["Hydrocortisone IV", 100, "mg"]; '
                        "steroid and route one of " + ", ".join(json.dumps(o) for o in STEROIDS))
            elif main == "measurement":
                units = Counter(v[1] for v in values if kind(v) == "measurement")
                example = next(v for v in values if kind(v) == "measurement" and v[1] == units.most_common(1)[0][0])
                line = (f"a measurement [value, \"unit\"] in the note's unit, for example "
                        f"{json.dumps(example, ensure_ascii=False)}")
            elif main == "number":
                line = f"a plain number, for example {json.dumps(values[0])}"
            elif main == "date":
                line = 'a date "MM/DD/YYYY"'
            elif main == "string":
                line = "one of " + ", ".join(json.dumps(o) for o in sorted(set(values)))
            else:
                line = "true or false"
            _FORMATS[key] = line
    return _FORMATS


def medcalc_prompt(row, parameter):
    line = parameter_formats()[(row["calculator_id"], parameter)]
    return (f"Patient note:\n{row['note']}\n\nCalculator: {row['calculator']}\nParameter: {parameter}\n"
            f"Format: {line}\n\n{EXTRACT}")


def canonical_unit(unit):
    """The converters' spelling of a unit: 'mm hg' -> 'mm Hg', 'umol/L' -> 'µmol/L', 'feet' -> 'ft'."""
    known = _known_units()
    if unit in known:
        return unit
    folded = {u.casefold().replace(" ", ""): u for u in known}
    plain = unit.strip().casefold().replace(" ", "")
    if plain in folded:
        return folded[plain]
    if plain in UNIT_WORDS:
        return UNIT_WORDS[plain]
    parts = [UNIT_WORDS.get(p, p) for p in plain.split("/")]
    joined = "/".join(parts)
    return folded.get(joined.casefold().replace(" ", ""), unit)


_UNITS = set()


def _known_units():
    if not _UNITS:
        for r in read_json(ROOT / "data" / "medcalc" / "train.json.gz"):
            for v in r["reference"]["entities"].values():
                if kind(v) == "measurement":
                    _UNITS.add(v[1])
        _UNITS.update({"µmol/L", "mEq/L", "mm^3", "µL", "kPa", "ft", "in", "lbs", "mcg/kg/min"})
    return _UNITS


def calculator(calculator_id):
    if calculator_id not in _FUNCTIONS:
        if str(CALCULATORS) not in sys.path:
            sys.path.insert(0, str(CALCULATORS))
        entry = schema()[str(calculator_id)]
        spec = importlib.util.spec_from_file_location(f"medcalc_{calculator_id}", CALCULATORS / entry["file path"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _FUNCTIONS[calculator_id] = getattr(module, entry["explanation function"])
    return _FUNCTIONS[calculator_id]


def run_calculator(calculator_id, entities):
    names = schema()[str(calculator_id)]
    return calculator(calculator_id)({names.get(k, k): v for k, v in entities.items()})["Answer"]


def in_range(answer, ref):
    if ref["output_type"] == "date" or isinstance(answer, (tuple, list, str)):
        shown = str(tuple(answer) if isinstance(answer, list) else answer)
        return shown.replace(" ", "") == ref["answer"].replace(" ", "")
    return float(ref["lower"]) - 1e-9 <= float(answer) <= float(ref["upper"]) + 1e-9


def read_value(text):
    try:
        return True, json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        return False, None


def same_value(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    return a is None and b is None


def medcalc_solve(row, names, texts):
    entities = {}
    for name, text in zip(names, texts):
        ok, value = read_value(text)
        if not ok:
            return None, "malformed_parameter"
        if kind(value) == "measurement":
            value = [value[0], canonical_unit(value[1])]
        if value is not None:
            entities[name] = value
    try:
        return run_calculator(row["calculator_id"], entities), "solved"
    except Exception:  # noqa: BLE001  (a wrong or missing parameter can break any calculator)
        return None, "calculator_error"


# ---------------------------------------------------------------- training data

def training_examples(task, source, spec):
    rows = read_json(source)
    if task == "proofwriter":
        if len(rows) != spec["parents"]:
            raise ValueError("Training theory count differs from the configured allocation")
        rows.sort(key=lambda r: hashlib.sha256(("mix|" + r["id"]).encode()).digest())
        return [{"id": f"{r['id']}/s{i}/proofwriter", "prompt": p, "target": "\n".join(g) or "None"}
                for r in rows for i, (p, g) in enumerate(zip(pw.prompts(r), r["reference"]["gold"]))]
    if task == "clutrr":
        if len(rows) != spec["parents"]:
            raise ValueError("Training story count differs from the configured allocation")
        rows.sort(key=lambda r: hashlib.sha256(("mix|" + r["id"]).encode()).digest())
        examples = []
        for r in rows:
            sentences, gold = clutrr_gold(r["document"], r["reference"])
            for i, (s, g) in enumerate(zip(sentences, gold)):
                examples.append({"id": f"{r['id']}/s{i}/clutrr", "prompt": clutrr_prompt(sentences[max(0, i - CONTEXT):i], s),
                                 "target": "\n".join(g) or "None"})
        return examples
    names = training_parameters()
    per, limit = spec["items_per_calculator"], spec["max_note_words"]
    chosen = []
    for cid in sorted({r["calculator_id"] for r in rows}):
        pool = sorted((r for r in rows if r["calculator_id"] == cid and len(r["note"].split()) <= limit),
                      key=lambda r: hashlib.sha256(("pick|" + r["id"]).encode()).digest())
        chosen += pool[:per]
    if len(chosen) != spec["parents"]:
        raise ValueError(f"MedCalc training items: {len(chosen)}, configured parents: {spec['parents']}")
    examples = []
    for r in sorted(chosen, key=lambda r: hashlib.sha256(("mix|" + r["id"]).encode()).digest()):
        for name in names[r["calculator_id"]]:
            value = r["reference"]["entities"].get(name)
            examples.append({"id": f"{r['id']}/{name}/medcalc", "prompt": medcalc_prompt(r, name),
                             "target": json.dumps(value, ensure_ascii=False)})
    random.Random(spec["seed"]).shuffle(examples)
    return examples


# ---------------------------------------------------------------- runner

def requests_for(task, row, settings, names, sample=None):
    """`sample` None is greedy decoding; an integer k draws seeded sample k (ladder.sampled_run; plan Section 18)."""
    if task == "proofwriter":
        return [request("proofwriter", p, settings["caps"]["sentence"], sample) for p in pw.prompts(row)]
    if task == "clutrr":
        sentences = [s for s, _, _ in segment(row["document"])]
        return [request("clutrr", clutrr_prompt(sentences[max(0, i - CONTEXT):i], s), settings["caps"]["sentence"], sample)
                for i, s in enumerate(sentences)]
    return [request("medcalc", medcalc_prompt(row, n), settings["caps"]["parameter"], sample)
            for n in names[row["calculator_id"]]]


def run(config_path, model, task, adapter, inputs, directory, limit=None, runner=None, log=print, sample=None):
    config = select_model(load_config(config_path), model)
    settings = config["translation"]
    rows = read_json(inputs)[:limit]
    names = training_parameters() if task == "medcalc" else None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".writer.lock"), timeout=0):
        code = {name: sha256(Path(__file__).with_name(name + ".py")) for name in MODULES}
        receipt = {"mode": "translate", "task": task, "config_sha256": sha256(config_path),
                   "model": {k: config["model"][k] for k in ("checkpoint", "revision")},
                   "inputs_sha256": sha256(inputs), "adapter": sha256(adapter) if adapter else "none",
                   "code": code, "ids": [r["id"] for r in rows]}
        if sample is not None:
            receipt["sample"] = sample
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != receipt:
            raise ValueError(f"Incompatible run in {directory}. Choose a fresh output directory.")
        write_json(path, receipt)
        if runner is None:
            runner = ModelRunner(config, {"default": adapter} if adapter else {}, settings["batch_size"])
        ledger = Ledger(directory / "generations.jsonl")
        wanted = {}
        for row in rows:
            row["requests"] = requests_for(task, row, settings, names, sample)
            for req in row["requests"]:
                req["key"] = request_key(runner.adapter_id(req["role"]), req)
                wanted.setdefault(req["key"], req)
        missing = [req for key, req in wanted.items() if key not in ledger.records]
        log(f"{len(rows)} items, {len(wanted)} requests, {len(missing)} to generate")
        for start in range(0, len(missing), settings["chunk"]):
            ledger.add(runner.generate(missing[start:start + settings["chunk"]]))
            log(f"generated {min(start + settings['chunk'], len(missing))}/{len(missing)}")
        outputs = []
        for row in rows:
            texts = [ledger.records[req["key"]]["text"] for req in row["requests"]]
            if task == "clutrr":
                answer, status = clutrr_solve(texts, row["question"])
            elif task == "proofwriter":
                answer, status = pw.solve(texts, row["questions"])
            else:
                answer, status = medcalc_solve(row, names[row["calculator_id"]], texts)
                answer = list(answer) if isinstance(answer, tuple) else answer
            outputs.append({"id": row["id"], "texts": texts, "answer": answer, "status": status,
                            "calls": [req["key"] for req in row["requests"]]})
        write_json(directory / "outputs.json", outputs)
        write_json(directory / "completed.json", {"manifest_sha256": sha256(path), "n": len(outputs),
                                                  "outputs_sha256": sha256(directory / "outputs.json")})
        log(f"Complete: {directory / 'outputs.json'}")


# ---------------------------------------------------------------- scoring

def wilson(k, n, z=1.959964):
    if n == 0:
        return [math.nan, math.nan]
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate(k, n):
    return {"n": n, "correct": k, "accuracy": k / n if n else math.nan, "wilson95": wilson(k, n)}


def score(directory, references_path):
    directory = Path(directory)
    receipt = read_json(directory / "manifest.json")
    outputs, references = read_json(directory / "outputs.json"), read_json(references_path)
    task = receipt["task"]
    answers, steps, translated = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    status, items = Counter(), []
    names = training_parameters() if task == "medcalc" else None
    for row in outputs:
        ref = references[row["id"]]
        status[row["status"]] += 1
        if task == "proofwriter":  # answers per question, grouped by proof depth; steps per sentence
            marks = [pw.lines_correct(t, g) for t, g in zip(row["texts"], ref["gold"])]
            right = {q: row["answer"].get(q) == a for q, a in ref["answers"].items()}
            for q, ok in right.items():
                for g in (f"depth={ref['depth'][q]}", "all"):
                    answers[g][ok] += 1
            for g in ("theory", "all"):
                translated[g][all(marks)] += 1
                for m in marks:
                    steps[g][m] += 1
            items.append({"id": row["id"], "group": "theory", "correct": right, "steps": marks, "status": row["status"]})
            continue
        if task == "clutrr":
            group = f"k={ref['k']}"
            document = " ".join(c["text"] for c in ref["chunks"])
            _, gold = clutrr_gold(document, ref)
            world = [line for lines in gold for line in lines]
            marks = [relations_correct(t, g, world) for t, g in zip(row["texts"], gold)]
            correct = row["answer"] == spell(ref["answer"]) or row["answer"] == ref["answer"]
        else:
            group = ref["category"]
            gold_values = [ref["entities"].get(n) for n in names[ref["calculator_id"]]]
            marks = [read_value(t)[0] and same_value(read_value(t)[1], g) for t, g in zip(row["texts"], gold_values)]
            correct = row["answer"] is not None and in_range(row["answer"], ref)
        for g in (group, "all"):
            answers[g][correct] += 1
            translated[g][all(marks)] += 1
            for m in marks:
                steps[g][m] += 1
        items.append({"id": row["id"], "group": group, "correct": correct, "steps": marks, "status": row["status"]})
    order = sorted(set(answers) | set(steps), key=lambda g: (g != "all", int(g.split("=")[1]) if "=" in g else 0, g))
    result = {"task": task, "model": receipt["model"], "adapter": receipt["adapter"],
              "answers": {g: rate(answers[g][True], sum(answers[g].values())) for g in order if answers[g]},
              "fully_translated": {g: rate(translated[g][True], sum(translated[g].values())) for g in order if translated[g]},
              "steps": {g: rate(steps[g][True], sum(steps[g].values())) for g in order if steps[g]},
              "status": dict(status), "items": items, "references_sha256": sha256(references_path)}
    write_json(directory / "scores.json", result)
    a, s = result["answers"]["all"], result["steps"]["all"]
    print(f"{directory}: answers {a['correct']}/{a['n']} ({a['accuracy'] * 100:.1f}%); "
          f"steps {s['accuracy'] * 100:.2f}% of {s['n']}; status {dict(status)}")
    return result


def dev_accuracy(scores, min_k=None):
    """Answer accuracy from a scored run: all items, or only CLUTRR stories with k >= min_k."""
    answers = scores["answers"]
    if min_k is None:
        return answers["all"]["accuracy"]
    cells = [v for name, v in answers.items() if name.startswith("k=") and int(name[2:]) >= min_k]
    return sum(c["correct"] for c in cells) / sum(c["n"] for c in cells)


def choose(candidates, output, min_k=None):
    """Copy the adapter whose scored dev run is best (all items, or k >= min_k); ties go to the earlier candidate, so
    list candidates from fewest to most updates. This is the rule that chose the X2-2 4B stop (plan Section 14)."""
    import shutil
    table = [(dev_accuracy(read_json(Path(d) / "scores.json"), min_k), -i, d, a) for i, (d, a) in enumerate(candidates)]
    accuracy, _, run, adapter = max(table)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adapter, output)
    write_json(output.with_suffix(".json"), {"chosen": adapter, "dev_run": run, "metric": f"k>={min_k}" if min_k else "all",
                                             "dev_accuracy": accuracy, "candidates": {a: acc for acc, _, _, a in table},
                                             "sha256": sha256(output)})
    print(f"chose {adapter} (dev {'k>=' + str(min_k) if min_k else 'all'} {accuracy * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("choose", help="Choose a checkpoint on dev")
    p.add_argument("--candidate", action="append", required=True, help="dev_run_dir=adapter_path, fewest updates first")
    p.add_argument("--min-k", type=int, help="Score only CLUTRR stories with k >= this")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--task", choices=("clutrr", "medcalc", "proofwriter"), required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True, help="Adapter checkpoint, or 'none'")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--sample", type=int, help="Draw seeded sample k instead of greedy decoding (plan Section 18)")
    p = sub.add_parser("score")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        adapter = None if args.adapter == "none" else Path(args.adapter)
        run(args.config, args.model, args.task, adapter, args.inputs, args.output, args.limit, sample=args.sample)
    elif args.command == "choose":
        choose([tuple(c.split("=", 1)) for c in args.candidate], args.output, args.min_k)
    else:
        score(args.run, args.references)


if __name__ == "__main__":
    main()
