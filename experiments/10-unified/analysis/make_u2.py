"""Build matched verifier mixtures or mine errors from a training-only fold."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import yaml

from slm_decomposition import fuzzy, proofwriter, stepsolve, train, unified as u, xtasks
from slm_decomposition.common import load_config, read_json, select_model, sha256, write_json
from slm_decomposition.ladder import Ledger
from slm_decomposition.musique import normalize_answer
from slm_decomposition.panels import write_gz
from slm_decomposition.unified_eval import verifier_prompt

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/unified-translator.yaml"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def group(row):
    return row["task"], row["id"].split("/", 1)[0]


def split(rows):
    fit, held = [], []
    for row in rows:
        target = held if int(digest(group(row))[:8], 16) % 5 == 0 else fit
        target.append(row)
    fit_prompts = {r["prompt"] for r in fit}
    return fit, [r for r in held if r["prompt"] not in fit_prompts]


def write_training(output, rows):
    data = output / "examples.json.gz"
    write_gz(data, rows)
    config = load_config(CONFIG)
    config.pop("_path", None)
    config["data"] = {"train": "examples.json.gz"}
    config["training"]["parents"] = len(rows)
    config["training"]["seed"] = 17
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return data


def fold(args):
    rows = read_json(args.source)
    fit, held = split(rows)
    if not fit or not held:
        raise ValueError("The training fold and held-out fold must both be nonempty")
    data = write_training(args.output, fit)
    write_gz(args.output / "held.json.gz", held)
    expected = digest(train.training_examples(data, {"roles": ["examples"], "parents": len(fit)}))
    write_json(args.output / "fold.json", {"source": sha256(args.source), "fit": sha256(data),
               "held": sha256(args.output / "held.json.gz"), "training_examples_sha256": expected,
               "n_fit": len(fit), "n_held": len(held)})


def corrupt(row, boundary):
    text, task = row["target"], row["task"]
    if boundary == "execution" and not (re.search(r"^Value:", text, re.M) or text == "INSUFFICIENT"):
        return None
    if boundary == "execution" and task == "hops":
        candidates = re.findall(r"^S\d+: (.*?): ", row["prompt"], re.M)
        other = next((p for p in candidates if normalize_answer(p) and
                      normalize_answer(p) not in normalize_answer(text) and
                      normalize_answer(text.removeprefix("Value: ")) not in normalize_answer(p)), None)
        return f"Value: {other}" if other else None
    if task == "calculator":
        parsed = u.parse_line(text)
        if parsed.kind != "parameter":
            return None
        name, value = parsed.data
        if isinstance(value, bool):
            return u.parameter_target(name, not value)
        if isinstance(value, (float, int)):
            return u.parameter_target(name, value + 1)
        if xtasks.kind(value) == "measurement":
            return u.parameter_target(name, [value[0] + 1, value[1]])
        return u.parameter_target(name, None) if value is not None else None
    lines = text.splitlines()
    options = []
    if boundary == "translation" and task in ("kinship", "rules", "quantity"):
        if task == "kinship" and len(lines) > 2:
            options.append("\n".join(lines[:-2]))
        elif task != "kinship" and len(lines) > 1:
            options.append("\n".join(lines[:-1]))
        if text != "None":
            options.append("None")
    if task == "quantity":
        changed = re.sub(r"\b(more|fewer) than\b", lambda m: "fewer than" if m[1] == "more" else "more than", text, count=1)
        if changed == text:
            if boundary == "execution":
                changed = re.sub(r"(?<= = )-?\d+(?= [a-z])", lambda m: str(int(m[0]) + 1),
                                 lines[-1], count=1)
                changed = "\n".join(lines[:-1] + [changed])
            else:
                changed = re.sub(r"\b\d+\b", lambda m: str(int(m[0]) + 1), text, count=1)
        if changed != text:
            options.extend([changed, changed])
    elif task == "kinship":
        alternatives = {"daughter": "son", "son": "daughter", "mother": "father", "father": "mother",
                        "brother": "sister", "sister": "brother", "grandson": "granddaughter",
                        "granddaughter": "grandson"}
        changed = re.sub(r"\b(" + "|".join(alternatives) + r")\.", lambda m: alternatives[m[1]] + ".", text, count=1)
        if changed != text:
            options.extend([changed, changed])
    elif task == "rules":
        if text == "INSUFFICIENT":
            match = re.search(r"Question: Is (\w+) (\w+)\?", row["prompt"])
            return f"Value: {match[1]} is {match[2]}." if match else None
        changed = re.sub(r"\bis (?!not\b)([a-z]+)\.", r"is not \1.", text, count=1)
        if changed != text:
            options.extend([changed, changed])
        elif lines and boundary == "translation":
            match = re.search(r"(If someone is )([a-z]+)(.*then they are )([a-z]+)\.", lines[-1])
            if match and match[2] != match[4]:
                options.append("\n".join(lines[:-1] + [f"{match[1]}{match[4]}{match[3]}{match[2]}."]))
    elif task == "hops" and boundary == "translation":
        if len(lines) > 1:
            options.append("\n".join(lines[:-1]))
        body = re.sub(r"(?<!^)(?<= )#\d+", f"#{len(lines) + 1}", text, count=1)
        if body != text:
            options.append(body)
    if not options:
        return None
    return options[int(digest([row["id"], boundary])[:8], 16) % len(options)]


def is_clear_error(row, prediction, boundary):
    gold, task = row["target"], row["task"]
    if not prediction or prediction.strip() == gold.strip():
        return False
    if boundary == "translation":
        if task == "quantity":
            if fuzzy.normalize_question(gold) is not None:
                return not fuzzy.question_correct(prediction, gold)
            return not fuzzy.sentence_correct(prediction, [] if gold == "None" else gold.splitlines())
        if task == "rules":
            return not proofwriter.lines_correct(prediction, [] if gold == "None" else gold.splitlines())
        if task == "kinship":
            got = xtasks.read_relations(prediction)
            expected = xtasks.read_relations(gold) or []
            if got is None or (expected and not got):
                return True
            relations = {(a, b): w for a, w, b in expected}
            return any((a, b) in relations and relations[(a, b)] != w for a, w, b in got)
        if task == "calculator":
            got, gold = u.parse_line(prediction), u.parse_line(gold)
            return (got.kind != "parameter" or got.data[0] != gold.data[0]
                    or not xtasks.same_value(got.data[1], gold.data[1]))
        return any(not u.HOP.fullmatch(line) for line in prediction.splitlines() if line.strip())
    if task == "hops":
        candidate = normalize_answer(u.read_value(prediction))
        return not candidate or f" {candidate} " not in f" {normalize_answer(row['prompt'])} "
    expected, candidate = u.read_value(gold), u.read_value(prediction)
    if expected is None:
        return gold == "INSUFFICIENT" and bool(candidate)
    if not candidate:
        return True
    if task == "quantity":
        actual, target = stepsolve.prompts.child_value(prediction), stepsolve.prompts.child_value(gold)
        return bool(target and (not actual or tuple(x.casefold() if isinstance(x, str) else x for x in actual) !=
                                tuple(x.casefold() if isinstance(x, str) else x for x in target)))
    if task in ("kinship", "rules"):
        actual, target = u.parse_line(candidate.rstrip(".") + "."), u.parse_line(expected.rstrip(".") + ".")
        return actual.kind != target.kind or actual.data != target.data
    return False


def mine(args):
    import torch

    receipt = read_json(args.fold / "fold.json")
    for file, key in (("examples.json.gz", "fit"), ("held.json.gz", "held")):
        if sha256(args.fold / file) != receipt[key]:
            raise ValueError("The mining fold changed after preparation")
    checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=True)
    if checkpoint["training_examples_sha256"] != receipt["training_examples_sha256"]:
        raise ValueError("The mining adapter was not trained on this fold")
    held = read_json(args.fold / "held.json.gz")
    eligible = [r for r in held if corrupt(r, args.boundary) is not None]
    chosen = []
    for task in sorted({r["task"] for r in eligible}):
        chosen.extend(sorted((r for r in eligible if r["task"] == task), key=lambda r: digest(r["id"]))[:args.cap])
    cfg = select_model(load_config(CONFIG), "0.8b")
    runner = stepsolve.Runner(cfg, args.adapter, args.batch_size)
    ledger = Ledger(args.output.with_suffix(".jsonl"))
    requests = [stepsolve.request("node", r["prompt"], 256) for r in chosen]
    for request in requests:
        request["key"] = stepsolve.request_key(runner.weights_id, request)
    pending = {r["key"]: r for r in requests if r["key"] not in ledger.records}
    for start in range(0, len(pending), 128):
        ledger.add(runner.generate(list(pending.values())[start:start + 128]))
    rows = []
    for row, request in zip(chosen, requests, strict=True):
        prediction = ledger.records[request["key"]]["text"]
        if is_clear_error(row, prediction, args.boundary):
            rows.append({"task": row["task"], "id": row["id"], "group": list(group(row)),
                         "prediction": prediction})
    write_json(args.output, {"source": receipt["source"], "boundary": args.boundary,
                             "adapter": sha256(args.adapter), "rows": rows, "scanned": len(chosen)})


def mixture(args):
    inputs = {"translation": args.translator, "execution": args.solver}
    pairs = defaultdict(list)
    held_by_key, sources = {}, {}
    for boundary, path in inputs.items():
        sources[boundary] = sha256(path)
        fit, held = split(read_json(path))
        for row in fit:
            alternative = corrupt(row, boundary)
            if alternative is not None and alternative != row["target"]:
                pairs[(boundary, row["task"])].append((row, alternative))
        held_by_key[boundary] = {(r["task"], r["id"]): r for r in held}
    real = defaultdict(list)
    seen = set()
    for path in args.mined:
        data = read_json(path)
        boundary = data["boundary"]
        if data["source"] != sources[boundary]:
            raise ValueError("Mined examples must come from the corresponding training mixture")
        for item in data["rows"]:
            key = (item["task"], item["id"])
            row = held_by_key[boundary].get(key)
            if row is None or not is_clear_error(row, item["prediction"], boundary):
                raise ValueError(f"Ineligible held-out example: {key}")
            if (boundary, key) not in seen:
                real[(boundary, item["task"])].append((row, item["prediction"]))
                seen.add((boundary, key))
    if args.mined and not any(real.values()):
        raise ValueError("No eligible mined errors were found")
    variants = {"v-synth": []}
    if args.mined:
        variants["v-real"] = []
    counts = {}
    for (boundary, task), pool in sorted(pairs.items()):
        synth = sorted(pool, key=lambda x: digest(x[0]["id"]))[:args.cap]
        actual = sorted(real[(boundary, task)], key=lambda x: digest(x[0]["id"]))[:len(synth) // 2]
        counts[f"{boundary}/{task}"] = {"pairs": len(synth), "real_replacements": len(actual)}
        for variant in variants:
            chosen = synth if variant == "v-synth" else actual + synth[len(actual):]
            for row, negative in chosen:
                for label, text in (("Yes", row["target"]), ("No", negative)):
                    variants[variant].append(dict(task=task, id=f"{boundary}/{row['id']}/{label}",
                                                  prompt=verifier_prompt(boundary, row["prompt"], text), target=label))
    for name, rows in variants.items():
        if not rows:
            raise ValueError("No verifier training examples")
        rows.sort(key=lambda r: digest([r["task"], r["id"]]))
        data = write_training(args.output / name, rows)
        write_json(data.parent / "manifest.json", {"source_sha256": sources, "mined_sha256": [sha256(p) for p in args.mined],
                                                  "pairs": counts, "examples": len(rows), "data": sha256(data)})
        print(name, Counter(r["task"] for r in rows), len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for name in ("fold", "mine", "mixture"):
        mode = modes.add_parser(name)
        mode.add_argument("--output", type=Path, required=True)
        if name == "fold":
            mode.add_argument("--source", type=Path, required=True)
        elif name == "mine":
            mode.add_argument("--fold", type=Path, required=True)
            mode.add_argument("--adapter", type=Path, required=True)
            mode.add_argument("--boundary", choices=("translation", "execution"), required=True)
            mode.add_argument("--batch-size", type=int, default=8)
            mode.add_argument("--cap", type=int, default=500)
        else:
            mode.add_argument("--translator", type=Path, required=True)
            mode.add_argument("--solver", type=Path, required=True)
            mode.add_argument("--mined", type=Path, action="append", default=[])
            mode.add_argument("--cap", type=int, default=500)
    args = parser.parse_args()
    if hasattr(args, "cap") and args.cap < 1:
        parser.error("--cap must be positive")
    {"fold": fold, "mine": mine, "mixture": mixture}[args.command](args)


if __name__ == "__main__":
    main()
