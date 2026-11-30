"""ProofWriter's NatLang theories (ParaRules) as a translation task (plan Section 22).

Source (CC BY): ProofWriter dataset V2020.12.3 (Tafjord, Dalvi Mishra and Clark, 2021; allenai.org/data/proofwriter),
OWA/NatLang: theories that crowd workers rewrote in their own words, with each crowd sentence mapped to the
synthetic facts and rules it paraphrases. 8 names, 10 attributes, no negation; every rule has the form
"if someone is A (and B ...) then they are C". Questions are synthetic ("Charlie is kind.", "Charlie is not kind.")
and are read by code. Open-world answers: True, False or Unknown.

The model rewrites each crowd sentence (with up to CONTEXT earlier sentences) as canonical lines,
`Charlie is kind.` or `If someone is kind and round then they are red.`, or `None`; code chains the rules
forward and answers every question of the theory. The canonical lines are rendered here from ProofWriter's
own representations, so the parser is the exact inverse of the renderer.

    python -I -m slm_decomposition.proofwriter build     # writes data/proofwriter (needs the downloaded source)
    python -m slm_decomposition.proofwriter choose --candidate DEV_RUN=ADAPTER ... --output CHOSEN.pt
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from .common import read_json, sha256, write_json
from .panels import write_gz

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = Path(os.environ.get("SLM_EXTERNAL", Path.home() / "SLMsDecomposition-runs" / "external"))
ZIP = EXTERNAL / "proofwriter" / "proofwriter-dataset-V2020.12.3.zip"
ZIP_SHA256 = "bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26"
SOURCE = EXTERNAL / "proofwriter" / "unpacked" / "proofwriter-dataset-V2020.12.3" / "OWA" / "NatLang"
OUT = ROOT / "data" / "proofwriter"
CONTEXT = 3
INSTRUCTION = ("Rewrite the sentence as facts and rules, one per line, each in the form '<name> is <attribute>.' or "
               "'If someone is <attribute> and <attribute> then they are <attribute>.' (one or more attributes after "
               "'If someone is'). Write None if the sentence states no fact or rule.")
FACT = re.compile(r"^([A-Z][a-z]+) is ([a-z]+)\.?$")
RULE = re.compile(r"^If someone is ([a-z]+(?: and [a-z]+)*) then they are ([a-z]+)\.?$")
QUESTION = re.compile(r"^([A-Z][a-z]+) is (not )?([a-z]+)\.$")
ANSWERS = ("True", "False", "Unknown")
NAMES = ("Alan", "Bob", "Charlie", "Dave", "Eric", "Fred", "Gary", "Harry")  # every name of NatLang (train, dev, test)


def _atoms(representation):
    return re.findall(r'\("([^"]*)" "([^"]*)" "([^"]*)" "([^"]*)"\)', representation)


def render(item):
    """Canonical line of a ProofWriter triple or rule representation."""
    rep = item["representation"]
    if "->" not in rep:
        (name, rel, attr, pol), = _atoms(rep)
        if rel != "is" or pol != "+":
            raise ValueError(f"Not an attribute fact: {rep}")
        return f"{name} is {attr}."
    lhs, rhs = rep.split("->")
    conds, (head,) = _atoms(lhs), _atoms(rhs)
    if any(a[0] != "someone" or a[1] != "is" or a[3] != "+" for a in conds + [head]):
        raise ValueError(f"Not a 'someone is' rule: {rep}")
    return f"If someone is {' and '.join(a[2] for a in conds)} then they are {head[2]}."


def read_lines(text):
    """(facts, rules) from a translation: facts {(name, attr)}, rules {(frozenset(conds), attr)}; ([], []) for
    'None'; None if any line does not parse."""
    lines = [line.strip() for line in (text or "").strip().splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].rstrip(".").casefold() == "none":
        return set(), set()
    if not lines:
        return None
    facts, rules = set(), set()
    for line in lines:
        m = FACT.match(line)
        if m:
            facts.add((m.group(1), m.group(2)))
            continue
        m = RULE.match(line)
        if not m:
            return None
        rules.add((frozenset(m.group(1).split(" and ")), m.group(2)))
    return facts, rules


def statements(text):
    """The canonical lines a translation states (each one checked by V0), [] for None, None if unparsable."""
    read = read_lines(text)
    if read is None:
        return None
    facts, rules = read
    return ([f"{n} is {a}." for n, a in sorted(facts)] +
            [f"If someone is {' and '.join(sorted(c))} then they are {h}." for c, h in sorted(rules, key=lambda r: (sorted(r[0]), r[1]))])


def closure(facts, rules):
    known = set(facts)
    names = {n for n, _ in known}
    changed = True
    while changed:
        changed = False
        for conds, head in rules:
            for n in names:
                if (n, head) not in known and all((n, c) in known for c in conds):
                    known.add((n, head))
                    changed = True
    return known


def solve(texts, questions):
    """Answers ({question id: 'True'|'False'|'Unknown'}) from the translations of a theory's sentences, and a status.
    Unparsable lines are skipped (their sentence contributes nothing)."""
    facts, rules, bad = set(), set(), 0
    for t in texts:
        read = read_lines(t)
        if read is None:
            bad += 1
            continue
        facts |= read[0]
        rules |= read[1]
    known = closure(facts, rules)
    out = {}
    for q in questions:
        m = QUESTION.match(q["question"])
        if not m:
            out[q["id"]] = None
            continue
        name, negated, attr = m.groups()
        out[q["id"]] = ("False" if negated else "True") if (name, attr) in known else "Unknown"
    return out, ("ok" if not bad else f"{bad} unparsable")


def lines_correct(text, gold):
    """A sentence's translation is right when it parses and states exactly the gold facts and rules (as sets; the
    order of lines and of a rule's conditions does not matter)."""
    read, want = read_lines(text), read_lines("\n".join(gold) or "None")
    return read is not None and read[0] == want[0] and read[1] == want[1]


def prompt(context, sentence):
    earlier = "\n".join(context) if context else "(none)"
    return f"Earlier sentences:\n{earlier}\nSentence: {sentence}\n\n{INSTRUCTION}"


def prompts(row):
    s = row["sentences"]
    return [prompt(s[max(0, i - CONTEXT):i], x) for i, x in enumerate(s)]


def convert(record):
    """(input row, reference) of one NatLang theory."""
    order = sorted(record["sentences"], key=lambda k: int(k[4:]))
    sentences = [record["sentences"][k] for k in order]
    items = {**record["triples"], **record["rules"]}
    gold = [[] for _ in order]
    for key in sorted(record["mappings"], key=lambda k: (k.startswith("rule"), int(re.sub(r"\D", "", k)))):
        gold[order.index(record["mappings"][key])].append(render(items[key]))
    questions = [{"id": q, "question": v["question"]} for q, v in record["questions"].items()]
    answers = {q: str(v["answer"]) for q, v in record["questions"].items()}
    depth = {q: v["QDep"] for q, v in record["questions"].items()}
    ident = "pw-" + hashlib.sha256(record["id"].encode()).hexdigest()[:16]
    row = {"id": ident, "sentences": sentences, "questions": questions}
    return row, {"source_id": record["id"], "gold": gold, "answers": answers, "depth": depth}


def read_split(split):
    with open(SOURCE / f"meta-{split}.jsonl") as handle:
        return [json.loads(line) for line in handle]


def build():
    if sha256(ZIP) != ZIP_SHA256:
        raise SystemExit("The downloaded ProofWriter zip does not match the recorded checksum")
    OUT.mkdir(parents=True, exist_ok=True)
    files, counts = {}, {}
    seen = {}
    for split in ("train", "dev", "test"):
        rows, refs = [], {}
        for record in read_split(split):
            row, ref = convert(record)
            got, status = solve(["\n".join(g) or "None" for g in ref["gold"]], row["questions"])
            if status != "ok" or got != ref["answers"]:
                raise AssertionError(f"Gold lines do not reproduce the answers of {record['id']}")
            for s in row["sentences"]:
                seen.setdefault(s, set()).add(split)
            rows.append(row)
            refs[row["id"]] = ref
        if split == "train":
            write_gz(OUT / "train.json.gz", [dict(r, reference=refs[r["id"]]) for r in rows])
            names = ["train.json.gz"]
        else:
            write_gz(OUT / f"{split}.inputs.json.gz", rows)
            write_gz(OUT / f"{split}.references.json.gz", refs)
            names = [f"{split}.inputs.json.gz", f"{split}.references.json.gz"]
        files.update({n: sha256(OUT / n) for n in names})
        counts[split] = {"theories": len(rows), "sentences": sum(len(r["sentences"]) for r in rows),
                         "questions": sum(len(r["questions"]) for r in rows)}
    shared = {f"{a}&{b}": sum(1 for v in seen.values() if {a, b} <= v) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    write_json(OUT / "manifest.json", {
        "source": {"dataset": "ProofWriter V2020.12.3, OWA/NatLang (ParaRules)", "url":
                   "https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip",
                   "page": "https://allenai.org/data/proofwriter", "license": "CC BY", "zip_sha256": ZIP_SHA256,
                   "files": {f"meta-{s}.jsonl": sha256(SOURCE / f"meta-{s}.jsonl") for s in ("train", "dev", "test")}},
        "counts": counts, "identical_sentences_across_splits": shared, "files": files,
        "check": "gold lines reproduce every answer of every split with the code solver"})
    print(json.dumps({"counts": counts, "shared_sentences": shared}))


def choose(candidates, output):
    """Copy the adapter whose dev run (scored) has the highest answer accuracy; ties go to the earlier candidate,
    so list candidates from fewest to most updates (plan Section 13.14: the stop is chosen on dev)."""
    table = [(read_json(Path(d) / "scores.json")["answers"]["all"]["accuracy"], -i, d, a)
             for i, (d, a) in enumerate(candidates)]
    accuracy, _, run, adapter = max(table)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adapter, output)
    write_json(output.with_suffix(".json"), {"chosen": adapter, "dev_run": run, "dev_accuracy": accuracy,
                                             "candidates": {a: acc for acc, _, _, a in table}, "sha256": sha256(output)})
    print(f"chose {adapter} (dev answers {accuracy * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    p = sub.add_parser("choose")
    p.add_argument("--candidate", action="append", required=True, help="dev_run_dir=adapter_path, fewest updates first")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build()
    else:
        choose([tuple(c.split("=", 1)) for c in args.candidate], args.output)


if __name__ == "__main__":
    main()
