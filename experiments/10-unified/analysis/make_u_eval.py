"""Prepare public inference prompts and separate scoring keys for the unified experiments."""
import argparse
import re
from collections import defaultdict
from pathlib import Path

from slm_decomposition import fuzzy, proofwriter, unified as u, xtasks
from slm_decomposition.common import read_json
from slm_decomposition.panels import write_gz

ROOT = Path(__file__).resolve().parents[3]
TASKS = ("quantity", "kinship", "rules", "calculator", "hops")


def unit(prompt, source, kind="line", **fields):
    return dict(prompt=prompt, source=source, kind=kind, **fields)


def paired(data, stem):
    public = read_json(data / f"{stem}.inputs.json.gz")
    references = read_json(data / f"{stem}.references.json.gz")
    if len(public) != len(references) or {r["id"] for r in public} != set(references):
        raise ValueError(f"Input and reference IDs differ in {stem}")
    return [(row, references[row["id"]]) for row in public]


def prepare(task, directory, stems):
    names = xtasks.training_parameters() if task == "calculator" else None
    for stem in stems:
        for row, ref in paired(directory, stem):
            pid = f"{task}/{stem}/{row['id']}"
            group = f"{task}/{row['id']}"
            if task == "quantity":
                sentences = fuzzy.segment(row["document"])
                units = [unit(fuzzy.translation_prompt(sentences[max(0, i - fuzzy.CONTEXT):i], s), s)
                         for i, s in enumerate(sentences)]
                units.append(unit(fuzzy.question_prompt(row["question"]), row["question"], "question"))
                gold = [s["gold"] for s in ref["sentences"]] + [[ref["question_gold"]["gold"]]]
                group = f"{task}/{ref['canonical']['id']}"
                yield dict(id=pid, task=task, units=units), dict(group=group, units=gold, answer=ref["answer"])
            elif task == "kinship":
                sentences = [s for s, _, _ in xtasks.segment(row["document"])]
                units = [unit(xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], s), s)
                         for i, s in enumerate(sentences)]
                _, gold = xtasks.clutrr_gold(row["document"], ref)
                match = re.match(r"^(How is .+? related to .+?\?)", row["question"])
                if not match:
                    raise ValueError(f"Unrecognized CLUTRR question in {pid}")
                yield (dict(id=pid, task=task, units=units, question=match[1]),
                       dict(group=group, units=gold, answer=ref["answer"]))
            elif task == "rules":
                units = [unit(p, s) for p, s in zip(proofwriter.prompts(row), row["sentences"], strict=True)]
                for q in row["questions"]:
                    match = proofwriter.QUESTION.match(q["question"])
                    if not match:
                        raise ValueError(f"Unrecognized ProofWriter question in {pid}")
                    name, negated, attribute = match.groups()
                    question = f"Is {name} {negated or ''}{attribute}?"
                    yield (dict(id=f"{pid}/{q['id']}", task=task, units=units, question=question),
                           dict(group=group, units=ref["gold"], answer=ref["answers"][q["id"]]))
            elif task == "calculator":
                units = [unit(xtasks.medcalc_prompt(row, name), row["note"], "parameter", name=name)
                         for name in names[row["calculator_id"]]]
                yield (dict(id=pid, task=task, units=units, question=f"Compute: {row['calculator_id']}"),
                       dict(group=group, units=[ref["entities"].get(v["name"]) for v in units], answer=ref))
            else:
                units = [unit(u.hops_body(row["question"]), row["question"], "decomposition")]
                gold = [u.hop_line(k, q) for k, q in enumerate(row["decomposition"], 1)]
                yield (dict(id=pid, task=task, units=units, paragraphs=row["paragraphs"]),
                       dict(group=group, units=[gold], answer=ref, hop_questions=gold))


def dev_panels():
    data = ROOT / "data"
    return {
        "quantity": (data / "phase2", [f"D{d}-{tier}-dev" for d in (8, 16, 32) for tier in ("F0", "F1", "F2")]),
        "kinship": (data / "clutrr", ["dev"]),
        "rules": (data / "proofwriter", ["dev"]),
        "calculator": (data / "medcalc", ["dev"]),
        "hops": (data / "musique-d0", ["dev500"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", nargs=3, action="append", metavar=("TASK", "DIRECTORY", "STEM"),
                        help="Specify an explicit panel per occurrence. Default: all five repository dev tasks.")
    parser.add_argument("--limit-per-task", type=int, help="Use a deterministic prefix for smoke tests.")
    args = parser.parse_args()
    panels = args.panel or [(task, folder, stem) for task, (folder, stems) in dev_panels().items() for stem in stems]
    counts = defaultdict(int)
    cases, refs = [], {}
    for task, folder, stem in panels:
        if task not in TASKS:
            parser.error(f"Unknown task {task}")
        for case, ref in prepare(task, Path(folder), [stem]):
            if args.limit_per_task is not None and counts[task] >= args.limit_per_task:
                break
            if case["id"] in refs or len(case["units"]) != len(ref["units"]):
                raise ValueError(f"Duplicate or misaligned item: {case['id']}")
            counts[task] += 1
            cases.append(case)
            refs[case["id"]] = ref
    if not cases:
        raise ValueError("No items selected")
    for name, rows in (("inputs", cases), ("references", refs)):
        print(name, write_gz(args.output / f"{name}.json.gz", rows))
    print(dict(counts))


if __name__ == "__main__":
    main()
