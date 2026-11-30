"""Generate fresh two-chain MathGAP panels at controlled depths for the component-ladder study.

The grammar reproduces the study panel: one anchored statement per chain, signed relation
statements in random orientation ("more", "less" or "fewer"), shuffled statements, and a
"more"/"less" comparison question. Names and units are MathGAP v1 vocabulary (revision
5724e4f; agents.csv SHA-256 ed07df2b..., entities.csv SHA-256 fea7ea9d...). A document needing
more holders than the 52 MathGAP names also draws from SUPPLEMENTARY_NAMES, and its reference
records how many it used.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

from .common import read_json, sha256
from .routing import component_layout
from .source_check import parse_fact, query, solve_source

NAMES = (
    "John", "Emma", "Michael", "Sophia", "William", "Olivia", "James", "Ava", "Alexander", "Mia",
    "Daniel", "Isabella", "Matthew", "Abigail", "Joseph", "Emily", "David", "Charlotte", "Andrew",
    "Harper", "Christopher", "Amelia", "Joshua", "Evelyn", "Nicholas", "Elizabeth", "Ryan", "Sofia",
    "Benjamin", "Avery", "Samuel", "Ella", "Jackson", "Scarlett", "Nathan", "Grace", "Jonathan",
    "Chloe", "Elijah", "Victoria", "Christian", "Lily", "Liam", "Hannah", "Jacob", "Mila", "Mason",
    "Layla", "Logan", "Natalie", "Henry", "Lucy",
)
SUPPLEMENTARY_NAMES = (
    "Ethan", "Aiden", "Lucas", "Owen", "Caleb", "Isaac", "Leo", "Julian", "Aaron", "Adam",
    "Zoe", "Nora", "Hazel", "Aria", "Stella", "Violet", "Aurora", "Ruby", "Alice", "Clara",
)
UNITS = (
    "chairs", "tables", "sofas", "beds", "desks", "lamps", "bookshelves", "mirrors", "rugs",
    "couches", "clocks", "vases", "plants", "paintings", "televisions", "computers", "keyboards",
    "mice", "headphones", "speakers", "phones", "wallets", "keys", "watches", "bottles", "mugs",
    "plates", "spoons", "forks", "knives", "cups", "bowls", "pots", "pans", "ovens",
    "refrigerators", "microwaves", "toasters", "blenders", "juicers", "vacuum cleaners",
    "washing machines", "irons", "hairdryers", "toothbrushes", "towels", "bottles of shampoo",
    "bottles of soap", "rolls of toilet paper", "trash cans", "umbrellas",
)
# Value ranges observed in the study data: anchors and magnitudes 2-20, quantities 2-123.
ANCHOR = (2, 20)
MAGNITUDE = (2, 20)
QUANTITY = (2, 120)
SIGNS = ("positive", "negative", "zero")

# Panel name -> (updates per operand, development size, confirmation size). Sizes follow the
# experiment plan. D32 needs 66 holders, so it always draws from the extended name pool; D16n is a
# development-only control at depth 16 with the same extended pool, to separate name and depth effects.
PANELS = {
    "D8": ((8, 8), 128, 512),
    "D16": ((16, 16), 128, 512),
    "D32": ((32, 32), 64, 256),
    "U16a": ((4, 12), 64, 256),
    "U16b": ((2, 14), 64, 256),
    "D16n": ((16, 16), 64, 0),
}
EXTENDED = {"D16n"}
# D64 would need 130 distinct holders per document, more than the 72 available names.


def _walk(rng, depth, target_end=None):
    """Signed updates that keep every quantity in range; optionally force the endpoint."""
    for _ in range(1000):
        values = [rng.randint(*ANCHOR)]
        for step in range(depth):
            last = step == depth - 1
            if last and target_end is not None:
                delta = target_end - values[-1]
                if not MAGNITUDE[0] <= abs(delta) <= MAGNITUDE[1]:
                    break
            else:
                delta = rng.randint(*MAGNITUDE) * rng.choice((1, -1))
                if not QUANTITY[0] <= values[-1] + delta <= QUANTITY[1]:
                    delta = -delta
                if not QUANTITY[0] <= values[-1] + delta <= QUANTITY[1]:
                    delta = MAGNITUDE[0] if values[-1] + MAGNITUDE[0] <= QUANTITY[1] else -MAGNITUDE[0]
            values.append(values[-1] + delta)
        else:
            if target_end is None or values[-1] == target_end:
                return values
        if depth == 0 and target_end is not None and ANCHOR[0] <= target_end <= ANCHOR[1]:
            return [target_end]
    return None


def _relation(rng, new, previous, delta, unit):
    if rng.random() < 0.5:
        subject, other, amount = new, previous, delta
    else:
        subject, other, amount = previous, new, -delta
    word = "more" if amount > 0 else rng.choice(("less", "fewer"))
    return f"{subject} has {abs(amount)} {unit} {word} than {other}."


def make_case(seed, depths, sign, extended_names=False):
    """Build one public case and its reference key, or None when the draw is infeasible."""
    if sign not in SIGNS:
        raise ValueError(sign)
    rng = random.Random(seed)
    holders_needed = sum(d + 1 for d in depths)
    extended = extended_names or holders_needed > len(NAMES)
    pool = list(NAMES) + (list(SUPPLEMENTARY_NAMES) if extended else [])
    if holders_needed > len(pool):
        raise ValueError("Not enough distinct names for this depth")
    names = rng.sample(pool, holders_needed)
    unit = rng.choice(UNITS)
    first = _walk(rng, depths[0])
    second = _walk(rng, depths[1], first[-1] if sign == "zero" else None)
    if first is None or second is None:
        return None
    if sign != "zero" and first[-1] == second[-1]:
        return None
    chains, statements, start = [], [], 0
    for values in (first, second):
        holders = names[start:start + len(values)]
        start += len(values)
        lines = [f"{holders[0]} has {values[0]} {unit}."]
        lines += [_relation(rng, holders[j], holders[j - 1], values[j] - values[j - 1], unit)
                  for j in range(1, len(values))]
        chains.append({"holders": holders, "values": values, "lines": lines})
        statements.extend(lines)
    order = list(range(len(statements)))
    rng.shuffle(order)
    document = [statements[i] for i in order]
    position = {old: new for new, old in enumerate(order, 1)}

    # Question: random holder order; the relation word sets the requested sign.
    x, y = rng.sample((0, 1), 2)
    gap = chains[x]["values"][-1] - chains[y]["values"][-1]
    if sign == "zero":
        relation = rng.choice(("more", "less"))
    else:
        relation = "more" if (gap > 0) == (sign == "positive") else "less"
    answer = gap if relation == "more" else -gap
    question = (f"How many {unit} does {chains[x]['holders'][-1]} have {relation} than "
                f"{chains[y]['holders'][-1]}?")
    offset = 0
    for chain in chains:
        chain["path"] = [position[offset + j] for j in range(len(chain["lines"]))]
        offset += len(chain["lines"])
    text = "\n".join(document)
    case_id = "mg-ladder-" + hashlib.sha256(json.dumps([text, question]).encode()).hexdigest()[:20]
    reference = {
        "answer": answer,
        "direction": "first_minus_second" if relation == "more" else "second_minus_first",
        "sign": sign,
        "depths": [depths[x], depths[y]],
        "unit": unit,
        "max_quantity": max(max(first), max(second)),
        "supplementary_names": sum(n in SUPPLEMENTARY_NAMES for n in names),
        "children": [
            {"name": chains[i]["holders"][-1], "unit": unit, "value": chains[i]["values"][-1],
             "path": chains[i]["path"], "holders": chains[i]["holders"], "values": chains[i]["values"]}
            for i in (x, y)
        ],
    }
    return {"id": case_id, "document": text, "question": question}, reference


def signatures(case):
    """Two duplicate keys: the pair of signed update sequences, and the premise-number multiset."""
    layout = component_layout(case)
    lines = case["document"].splitlines()
    numbers = tuple(sorted(abs(parse_fact(line).amount) for line in lines))
    if not layout:
        return None, numbers
    sequences = []
    for _, path in layout:
        holder = parse_fact(lines[path[0] - 1]).subject
        sequence = [parse_fact(lines[path[0] - 1]).amount]
        for i in path[1:]:
            fact = parse_fact(lines[i - 1])
            new = fact.other if fact.subject == holder else fact.subject
            sequence.append(fact.amount if fact.subject == new else -fact.amount)
            holder = new
        sequences.append(tuple(sequence))
    return tuple(sorted(sequences)), numbers


def validate(case, reference):
    """The symbolic solver, the oracle layout and the reference must agree exactly."""
    if solve_source(case) != reference["answer"]:
        raise ValueError(f"Symbolic answer disagrees for {case['id']}")
    layout = component_layout(case)
    if not layout or query(case) is None:
        raise ValueError(f"No oracle route for {case['id']}")
    expected = sorted(tuple(child["path"]) for child in reference["children"])
    if sorted(tuple(path) for _, path in layout) != expected:
        raise ValueError(f"Oracle route differs from the reference for {case['id']}")
    holders = [n for child in reference["children"] for n in child["holders"]]
    if len(set(holders)) != len(holders):
        raise ValueError(f"Repeated holder name in {case['id']}")


def generate(panel, split, n, depths, taken):
    """Draw n validated cases with balanced answer signs, skipping any duplicate signature."""
    cases, references = [], {}
    for index in range(n):
        sign = SIGNS[index % len(SIGNS)]
        for attempt in range(1000):
            made = make_case(f"ladder|{panel}|{split}|{index}|{attempt}", depths, sign, panel in EXTENDED)
            if made is None:
                continue
            case, reference = made
            keys = signatures(case)
            if case["id"] in references or any(k in taken for k in keys if k is not None):
                continue
            validate(case, reference)
            taken.update(k for k in keys if k is not None)
            cases.append(case)
            references[case["id"]] = reference
            break
        else:
            raise RuntimeError(f"Could not draw case {index} of {panel}/{split}")
    return cases, references


def existing_signatures(paths):
    taken = set()
    for path in paths:
        for row in read_json(path):
            case = {k: row[k] for k in ("id", "document", "question")}
            taken.update(k for k in signatures(case) if k is not None)
    return taken


def write_gz(path, data):
    """Deterministic gzip JSON; returns the SHA-256 of the decompressed bytes."""
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw)
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/ladder"))
    parser.add_argument("--exclude", type=Path, nargs="*",
                        default=[Path("data/train.json.gz"), Path("data/inputs.json.gz")])
    parser.add_argument("--panels", nargs="*", default=list(PANELS))
    args = parser.parse_args()
    taken = existing_signatures(args.exclude)
    manifest = {"generator": "slm_decomposition.panels",
                "note": "SHA-256 values are of the decompressed JSON",
                "exclude": {str(p): sha256(p) for p in args.exclude}, "panels": {}}
    for panel in args.panels:
        depths, dev, confirm = PANELS[panel]
        for split, n in (("dev", dev), ("confirm", confirm)):
            if not n:
                continue
            cases, references = generate(panel, split, n, depths, taken)
            inputs = args.output / f"{panel}-{split}.inputs.json.gz"
            keys = args.output / f"{panel}-{split}.references.json.gz"
            manifest["panels"][f"{panel}-{split}"] = {
                "depths": list(depths), "n": n, "inputs_sha256": write_gz(inputs, cases),
                "references_sha256": write_gz(keys, references),
                "signs": {s: sum(r["sign"] == s for r in references.values()) for s in SIGNS},
                "max_quantity": max(r["max_quantity"] for r in references.values()),
                "cases_with_supplementary_names": sum(r["supplementary_names"] > 0 for r in references.values()),
            }
            print(f"{panel}-{split}: {n} cases", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
