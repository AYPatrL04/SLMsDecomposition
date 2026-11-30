"""Plan Sections 18-19 (CLUTRR): more translation candidates for V3, and re-translation with V3's feedback.

Section 18 draws seeded samples (`xtasks run --sample k`). This module builds Section 19's feedback
re-translations. A step is *open* when the two greedy translations disagree, or when the one V3 would keep (the
0.8B text, as in V3) has a problem. For each translator whose greedy text has a problem, the step is translated
again (greedy) with the original prompt, the previous answer and the problems found:
  - code checks (verify.clutrr_flags and the story check), as plain sentences;
  - statements V0 scores below 0.5 against the premise ("not supported");
  - relations the other translator states that V0 supports (>= 0.5) and this text does not imply ("missing").
Only V0, code and the other candidate are used; no gold and nothing fitted. Every re-translation is later scored
under the plain translation prompt (verify.units).

    python -m slm_decomposition.candidates feedback --split test2 --size 0.8b --adapter A.pt \
        --greedy 0.8b=G08/outputs.json --greedy 4b=G4/outputs.json --v0 SCORES/v0/units-clutrr-test2.json --output DIR
"""
import argparse
import json
from pathlib import Path

from filelock import FileLock

from . import verify, xtasks
from .common import load_config, read_json, select_model, sha256, write_json
from .ladder import Ledger, ModelRunner, request, request_key

ROOT = Path(__file__).resolve().parents[2]
FLAG_TEXT = {
    "format": "The answer is not in the required format: one '<name> is <name>'s <relation>.' per line, or 'None'.",
    "none_with_two_names": "The sentence names two or more people, but the answer says None.",
    "name_not_in_text": "The answer uses a name that does not appear in the text.",
    "named_person_missing": "A person named in the sentence is missing from the answer.",
    "one_direction": "Each relation must be written in both directions.",
    "story": "The answer contradicts the relations or genders given for another sentence of the story.",
}


def equivalent(t1, t2):
    """The two translations state the same relations (each implies the other); as verify_analysis._clutrr_equivalent."""
    f1, f2 = xtasks.read_relations(t1), xtasks.read_relations(t2)
    if f1 is None or f2 is None:
        return False
    s1 = [f"{b} is {a}'s {w}." for a, w, b in f1]
    s2 = [f"{b} is {a}'s {w}." for a, w, b in f2]
    return all(xtasks.holds(f, s2) for f in f1) and all(xtasks.holds(f, s1) for f in f2)


def supported(texts, premise, v0):
    out = []
    for t in texts:
        for a, w, b in xtasks.read_relations(t) or []:
            x = v0.get(verify.key(premise, f"{b} is {a}'s {xtasks.spell(w)}."))
            if x is not None and x >= verify.SUPPORTED and (a, w, b) not in out:
                out.append((a, w, b))
    return out


def problems(text, sentence, premise, people, story_flagged, both, v0):
    """Plain-English problems of one translation (empty list: nothing found)."""
    found = [FLAG_TEXT[f] for f in verify.clutrr_flags(text, sentence, premise, people)]
    if story_flagged:
        found.append(FLAG_TEXT["story"])
    for st in verify.clutrr_statements(text) or []:
        x = v0.get(verify.key(premise, st))
        if x is not None and x < verify.SUPPORTED:
            found.append(f"'{st}' is not supported by the text.")
    stated = [f"{b} is {a}'s {w}." for a, w, b in xtasks.read_relations(text) or []]
    for a, w, b in supported(both, premise, v0):
        if not xtasks.holds((a, w, b), stated):
            found.append(f"A relation the text supports is missing: '{b} is {a}'s {xtasks.spell(w)}.'")
    return found


def feedback_prompt(prompt, text, found):
    listed = "\n".join(f"- {p}" for p in found)
    return (f"{prompt}\n\nYour previous answer was:\n{text}\n\nA check found these problems:\n{listed}\n\n"
            "Write the corrected answer in the same format.")


def plan(split, greedy, v0, size):
    """Per story: for each sentence, (feedback prompt, problems) for `size`, or None."""
    rows = read_json(ROOT / f"data/clutrr/{split}.inputs.json.gz")
    refs = read_json(ROOT / f"data/clutrr/{split}.references.json.gz")
    outs = {s: {o["id"]: o for o in read_json(p)} for s, p in greedy.items()}
    other = "4b" if size == "0.8b" else "0.8b"
    result = {}
    for row in rows:
        pieces = verify.clutrr_steps(row)
        sentences = [s for s, _ in pieces]
        texts = {s: outs[s][row["id"]]["texts"] for s in ("0.8b", "4b")}
        story = {s: verify.clutrr_story_flags(texts[s]) for s in texts}
        people = refs[row["id"]]["people"]
        items = []
        for i, (sentence, premise) in enumerate(pieces):
            mine, kept = texts[size][i], texts["0.8b"][i]
            both = [texts[size][i], texts[other][i]]
            kept_problems = problems(kept, sentence, premise, people, i in story["0.8b"], both, v0)
            open_ = not equivalent(texts["0.8b"][i], texts["4b"][i]) or bool(kept_problems)
            found = problems(mine, sentence, premise, people, i in story[size], both, v0) if open_ else []
            if found:
                prompt = xtasks.clutrr_prompt(sentences[max(0, i - xtasks.CONTEXT):i], sentence)
                items.append((feedback_prompt(prompt, mine, found), found))
            else:
                items.append(None)
        result[row["id"]] = items
    return result


def feedback_run(config_path, size, adapter, split, greedy, v0_path, directory, runner=None, log=print):
    config = select_model(load_config(config_path), size)
    settings = config["translation"]
    v0 = read_json(v0_path)
    planned = plan(split, greedy, v0, size)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".writer.lock"), timeout=0):
        receipt = {"mode": "feedback", "task": "clutrr", "split": split, "size": size,
                   "config_sha256": sha256(config_path), "adapter": sha256(adapter),
                   "greedy": {s: sha256(p) for s, p in greedy.items()}, "v0": sha256(v0_path),
                   "code": {n: sha256(Path(__file__).with_name(n + ".py")) for n in ("candidates", "verify", "xtasks", "ladder", "model")}}
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != receipt:
            raise ValueError(f"Incompatible run in {directory}. Choose a fresh output directory.")
        write_json(path, receipt)
        if runner is None:
            runner = ModelRunner(config, {"default": adapter}, settings["batch_size"])
        ledger = Ledger(directory / "generations.jsonl")
        wanted = {}
        for items in planned.values():
            for item in items:
                if item:
                    req = request("clutrr", item[0], settings["caps"]["sentence"])
                    req["key"] = request_key(runner.adapter_id("clutrr"), req)
                    wanted.setdefault(req["key"], req)
        missing = [r for k, r in wanted.items() if k not in ledger.records]
        n_steps = sum(len(v) for v in planned.values())
        log(f"{len(planned)} stories, {n_steps} sentences, {len(wanted)} re-translations, {len(missing)} to generate")
        for start in range(0, len(missing), settings["chunk"]):
            ledger.add(runner.generate(missing[start:start + settings["chunk"]]))
            log(f"generated {min(start + settings['chunk'], len(missing))}/{len(missing)}")
        outputs = []
        for story_id, items in planned.items():
            texts, notes = [], []
            for item in items:
                if item:
                    req = request("clutrr", item[0], settings["caps"]["sentence"])
                    texts.append(ledger.records[request_key(runner.adapter_id("clutrr"), req)]["text"])
                    notes.append(item[1])
                else:
                    texts.append(None)
                    notes.append(None)
            outputs.append({"id": story_id, "texts": texts, "feedback": notes})
        write_json(directory / "outputs.json", outputs)
        write_json(directory / "completed.json", {"manifest_sha256": sha256(path), "n": len(outputs),
                                                   "re_translations": len(wanted)})
    log(f"wrote {directory / 'outputs.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("feedback")
    p.add_argument("--config", type=Path, default=Path("configs/clutrr.yaml"))
    p.add_argument("--split", required=True)
    p.add_argument("--size", required=True, choices=("0.8b", "4b"))
    p.add_argument("--adapter", required=True)
    p.add_argument("--greedy", action="append", required=True, help="size=path/to/outputs.json (both sizes)")
    p.add_argument("--v0", type=Path, required=True, help="V0 scores of the greedy units (units-clutrr-<split>.json)")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("plan", help="Count open steps and re-translations without a model (Mac)")
    p.add_argument("--split", required=True)
    p.add_argument("--greedy", action="append", required=True)
    p.add_argument("--v0", type=Path, required=True)
    args = parser.parse_args()
    greedy = dict(x.split("=", 1) for x in args.greedy)
    if args.command == "feedback":
        feedback_run(args.config, args.size, args.adapter, args.split, greedy, args.v0, args.output)
    else:
        v0 = read_json(args.v0)
        for size in ("0.8b", "4b"):
            planned = plan(args.split, greedy, v0, size)
            n = sum(len(v) for v in planned.values())
            k = sum(1 for v in planned.values() for x in v if x)
            print(json.dumps({"size": size, "sentences": n, "re_translations": k}))


if __name__ == "__main__":
    main()
