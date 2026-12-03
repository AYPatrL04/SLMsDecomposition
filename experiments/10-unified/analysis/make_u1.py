"""Plan Section 46, U1: the training mixtures of the unified translator and the unified step solver, all gold data.

Translator: each task's own translation examples (unchanged sentence blocks and instructions) behind a task tag
(unified.translation_prompt); MedCalc targets written as IR parameter lines; MuSiQue questions -> hop lines.
Step solver: MathGAP's B0 mixture unchanged (stepsolve.training_examples), plus child problems in the same
Given/Statements/Question/Value format built from the gold IR graphs of CLUTRR (compose), ProofWriter (apply a
rule, with one in eight a premise removed -> INSUFFICIENT) and MuSiQue (read a hop from the 10 code-filtered
paragraphs, the supporting one always included, earlier gold answers substituted). MedCalc has no model step.
Each task is capped at CAP examples, chosen by a hash.

    python experiments/10-unified/analysis/make_u1.py --musique PATH/musique_ans_v1.0_train.jsonl --output runs/local/u1
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

from slm_decomposition import stepsolve, unified as U, xtasks
from slm_decomposition import proofwriter as pw
from slm_decomposition.common import load_config, read_json
from slm_decomposition.fuzzy import translation_examples

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))

CAP, KEEP = 8000, 10


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cap(rows, tag):
    return sorted(rows, key=lambda r: h(f"{tag}|{r['id']}"))[:CAP]


def musique_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def quantity_translations():
    rows = read_json(ROOT / "data/phase2/train.json.gz")
    ex = []
    for r in rows:
        n = len(r["reference"]["sentences"])
        for i, e in enumerate(translation_examples(r["reference"])):
            ex.append({"id": f"{r['id']}/" + ("question" if i == n else f"s{i}"), "prompt": U.translation_prompt("quantity", e["prompt"]),
                       "target": e["target"]})
    return ex


def translator(musique):
    out = {"quantity": quantity_translations()}
    cfg = {t: load_config(ROOT / f"configs/{t}.yaml")["training"] for t in ("clutrr", "proofwriter", "medcalc")}
    out["kinship"] = [dict(e, prompt=U.translation_prompt("kinship", e["prompt"]))
                      for e in xtasks.training_examples("clutrr", ROOT / "data/clutrr/train.json.gz", cfg["clutrr"])]
    out["rules"] = [dict(e, prompt=U.translation_prompt("rules", e["prompt"]))
                    for e in xtasks.training_examples("proofwriter", ROOT / "data/proofwriter/train.json.gz", cfg["proofwriter"])]
    out["calculator"] = [{"id": e["id"], "prompt": U.translation_prompt("calculator", U.parameter_body(e["prompt"])),
                          "target": U.parameter_target(e["id"].split("/")[1], json.loads(e["target"]))}
                         for e in xtasks.training_examples("medcalc", ROOT / "data/medcalc/train.json.gz", cfg["medcalc"])]
    out["hops"] = [{"id": r["id"], "prompt": U.translation_prompt("hops", U.hops_body(r["question"])),
                    "target": "\n".join(U.hop_line(k, q["question"]) for k, q in enumerate(r["question_decomposition"], 1))}
                   for r in musique]
    return {task: cap(rows, f"tr|{task}") for task, rows in out.items()}


def kinship_steps():
    ex = []
    for r in read_json(ROOT / "data/clutrr/train.json.gz"):
        _, gold = xtasks.clutrr_gold(r["document"], r["reference"])
        target, source = r["reference"]["query"][1], r["reference"]["query"][0]
        lines = U.parse(["\n".join(g) or "None" for g in gold])
        g = U.build("kinship", lines, f"How is {target} related to {source}?")
        if g.error:
            continue
        genders = {}
        for line in lines:
            if line.kind == "kinship":
                a, w, b = line.data
                genders[b] = xtasks.WORD[w][1]
        given = None
        for k, s in enumerate(s for s in g.steps if s["op"] == "compose"):
            who = s["person"]
            if who not in genders:
                break
            rel = xtasks.word(s["result"], genders[who])
            ex.append({"id": f"{r['id']}/c{k}", "prompt": U.child_prompt(given, [lines[s["lines"][0]].text],
                                                                          f"How is {who} related to {source}?", U.COMPOSE),
                       "target": f"Value: {who} is {source}'s {xtasks.spell(rel)}."})
            given = f"{who} is {source}'s {xtasks.spell(rel)}."
    return ex


def rules_steps():
    ex = []
    for r in read_json(ROOT / "data/proofwriter/train.json.gz"):
        lines = U.parse(["\n".join(g) or "None" for g in r["reference"]["gold"]])
        facts = {l.data for l in lines if l.kind == "property"}
        rules = [l for l in lines if l.kind == "rule"]
        known, changed = set(facts), True
        while changed:
            changed = False
            for l in rules:
                conds, head = l.data
                for n in sorted({n for n, _ in known}):
                    if (n, head) in known or not all((n, c) in known for c in conds):
                        continue
                    known.add((n, head))
                    changed = True
                    eid = f"{r['id']}/{n}-{head}"
                    given = [f"{n} is {c}." for c in conds]
                    if int(h(eid)[:8], 16) % 8 == 0 and len(given) > 1:  # one in eight: a premise removed
                        drop = int(h(eid + "|drop")[:8], 16) % len(given)
                        ex.append({"id": eid + "/insufficient", "prompt": U.child_prompt(
                            " ".join(g for j, g in enumerate(given) if j != drop), [l.text], f"Is {n} {head}?", U.APPLY),
                            "target": U.INSUFFICIENT})
                    ex.append({"id": eid, "prompt": U.child_prompt(" ".join(given), [l.text], f"Is {n} {head}?", U.APPLY),
                               "target": f"Value: {n} is {head}."})
    return ex


def hop_steps(musique):
    ex = []
    for r in musique:
        answers = {}
        for k, q in enumerate(r["question_decomposition"], 1):
            question = U.substitute(U.hop_line(k, q["question"]).split(": ", 1)[1], answers)
            keep = U.filter_paragraphs(r["paragraphs"], question, KEEP)
            if q["paragraph_support_idx"] not in keep:
                keep = sorted(keep[:-1] + [q["paragraph_support_idx"]])
            ex.append({"id": f"{r['id']}/#{k}", "prompt": U.child_prompt(
                None, [U.paragraph_text(r["paragraphs"][i]) for i in keep], question, U.READ),
                "target": f"Value: {q['answer']}"})
            answers[k] = q["answer"]
    return ex


def solver(musique):
    spec = load_config(ROOT / "configs/stepsolve.yaml")["training"]
    out = {"quantity": stepsolve.training_examples(ROOT / "data/train.json.gz", spec), "kinship": kinship_steps(),
           "rules": rules_steps(), "hops": hop_steps(musique)}
    return {task: cap(rows, f"sv|{task}") for task, rows in out.items()}


def write(path, mixture):
    rows = [dict(e, task=task) for task, ex in mixture.items() for e in ex]
    rows.sort(key=lambda e: h("mix|" + e["task"] + "|" + e["id"]))
    with gzip.open(path, "wt") as f:
        json.dump(rows, f)
    return {task: len(ex) for task, ex in mixture.items()}, h(json.dumps(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--musique", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/local/u1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    musique = [r for r in musique_rows(args.musique) if r["answerable"]]
    stats = {}
    for name, build in (("translator", translator), ("solver", solver)):
        counts, digest = write(args.output / f"{name}.json.gz", build(musique))
        stats[name] = {"examples": counts, "total": sum(counts.values()), "sha256": digest}
        print(name, stats[name], flush=True)
    (args.output / "manifest.json").write_text(json.dumps(stats, indent=1) + "\n")


if __name__ == "__main__":
    main()
