"""Score the selected E2 run by wording and audit held-out relation directions."""
import argparse
from collections import Counter
from pathlib import Path

from slm_decomposition import action_fields, fuzzy, unified, unified_metrics as metrics
from slm_decomposition.common import read_json, write_json


def facts(text):
    lines = [unified.parse_line(value) for value in text.splitlines() if value.strip()]
    return [line.data if line.kind == "quantity" else fuzzy.parse_fact(line.data.canonical())
            for line in lines if line.kind in ("quantity", "action")]


def action_audit(folder):
    by_stem = {}
    scans = Counter()
    for row in read_json(folder / "outputs.json"):
        if row["task"] != "quantity":
            continue
        _, stem, case_id = row["id"].split("/", 2)
        if stem not in by_stem:
            by_stem[stem] = read_json(Path(f"data/phase2/{stem}.references.json.gz"))
        sent = by_stem[stem][case_id]["sentences"]
        for event in row["events"]:
            source = event.get("source")
            if source is None or source >= len(sent):
                continue
            sentence = sent[source]
            gold = action_fields.gold_actions(sentence)
            text = event["text"].strip()
            guess = [action_fields.parse(line, allow_unmapped=True) for line in text.splitlines()
                     if line.strip() and line.strip().casefold() not in ("none", "none.")]
            actual = facts(text)
            scans["sentences"] += 1
            valid_none = not gold and text.casefold() in ("none", "none.")
            scans["literal_exact"] += valid_none or (bool(gold) and tuple(guess) == tuple(gold))
            scans["signed_exact"] += valid_none or (bool(gold) and len(actual) == len(text.splitlines())
                                                     and Counter(actual) == Counter(fuzzy.parse_fact(g) for g in sentence["gold"]))
            for action in gold:
                if action.phrase != "to match":
                    continue
                expected = fuzzy.parse_fact(action.canonical())
                scans["to_match_facts"] += 1
                exact = any((f.subject, f.other, f.unit, f.amount) ==
                            (expected.subject, expected.other, expected.unit, expected.amount) or
                            (f.other, f.subject, f.unit, -f.amount) ==
                            (expected.subject, expected.other, expected.unit, expected.amount) for f in actual)
                if exact:
                    scans["to_match_correct"] += 1
                    continue
                inverse = expected.amount * -1
                flipped = any((f.subject, f.other, f.unit, f.amount) ==
                              (expected.subject, expected.other, expected.unit, inverse) or
                              (f.other, f.subject, f.unit, -f.amount) ==
                              (expected.subject, expected.other, expected.unit, inverse) for f in actual)
                scans["to_match_sign_flip" if flipped else "to_match_other_error"] += 1
    return dict(scans)


def score(root, comparison, expected_action):
    panel = root / "panels"
    inputs, refs = panel / "inputs.json.gz", panel / "references.json.gz"
    selection = read_json(root / "selected.json")
    chosen = root / selection["selected"]
    manifest, rows = metrics.load_run(chosen, inputs, refs)
    if ("action_fields" in manifest["options"]) != expected_action:
        raise ValueError("E2 evaluation used an unexpected translator prompt")
    if manifest["adapters"]["translator"] != selection["candidates"][selection["selected"]]["adapter_sha256"]:
        raise ValueError("Selected adapter and predictions differ")
    result = {"selection": selection, "tasks": {task: metrics.full_metrics(items)
                                               for task, items in metrics.per_task(rows).items()},
              "mathgap_by_wording": {}, "paired": {}, "mathgap_fidelity": action_audit(chosen)}
    for tier in ("F0", "F1", "F2"):
        qrows = [r for r in rows if r["id"].split("/", 2)[1].endswith(f"-{tier}-dev")]
        result["mathgap_by_wording"][tier] = metrics.full_metrics(qrows)
    for spec in comparison:
        label, path = spec.split("=", 1)
        baseline, cases = metrics.load_run(Path(path), inputs, refs)
        if (baseline["accelerator"], baseline["dtype"]) != (manifest["accelerator"], manifest["dtype"]):
            raise ValueError(f"{label} used a different GPU or dtype")
        result["paired"][label] = metrics.paired_report(rows, cases)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="append", default=[])
    parser.add_argument("--action-fields", action="store_true")
    args = parser.parse_args()
    write_json(args.output, score(args.root, args.baseline, args.action_fields))
