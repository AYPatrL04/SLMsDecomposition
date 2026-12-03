"""Replay eligibility, generation coverage and labels for completed U2 mining runs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from slm_decomposition import stepsolve, unified as ir, unified_metrics as metrics
from slm_decomposition.common import read_json, sha256, write_json

from make_u2 import corrupt, digest, group, is_clear_error


def audit_role(root, role, cap):
    mined = read_json(root / f"mined-{role}.json")
    boundary = mined["boundary"]
    fold = root / f"fold-{role}"
    fit_file, held_file = fold / "examples.json.gz", fold / "held.json.gz"
    receipt = read_json(fold / "fold.json")
    if (receipt["source"], receipt["fit"], receipt["held"]) != (
        mined["source"], sha256(fit_file), sha256(held_file)
    ):
        raise ValueError(f"{role} fold provenance differs from the mining receipt")
    adapter_receipt = read_json(fold / "adapter/adapter-receipt.json")
    if adapter_receipt["training_examples_sha256"] != receipt["training_examples_sha256"]:
        raise ValueError(f"{role} adapter was trained on different examples")
    fit, held = read_json(fit_file), read_json(held_file)
    if {group(r) for r in fit} & {group(r) for r in held} or {r["prompt"] for r in fit} & {r["prompt"] for r in held}:
        raise ValueError(f"{role} fit and mining examples overlap")

    with (root / f"mined-{role}.jsonl").open() as file:
        ledger = {record["key"]: record for record in map(json.loads, file)}
    chosen_keys, labelled, by_task = set(), [], {}
    for task in sorted({r["task"] for r in held}):
        rows = [r for r in held if r["task"] == task]
        eligible = [r for r in rows if corrupt(r, boundary) is not None]
        chosen = sorted(eligible, key=lambda r: digest(r["id"]))[:cap]
        counts = Counter(held=len(rows), eligible=len(eligible), scanned=len(chosen),
                         mined=0, exact_gold=0, other_unlabelled=0)
        keys = set()
        for row in chosen:
            key = stepsolve.request_key(mined["adapter"], stepsolve.request("node", row["prompt"], 256))
            keys.add(key)
            record = ledger[key]
            prediction = record["text"]
            counts[f"stop_{record['stop']}"] += 1
            if is_clear_error(row, prediction, boundary):
                counts["mined"] += 1
                labelled.append(dict(task=task, id=row["id"], group=list(group(row)), prediction=prediction))
            elif prediction.strip() == row["target"].strip():
                counts["exact_gold"] += 1
            else:
                counts["other_unlabelled"] += 1
                if task == "hops" and boundary == "execution" and metrics.token_f1(
                    ir.read_value(prediction) or "", ir.read_value(row["target"]) or ""
                ) < 0.8:
                    counts["unlabelled_hop_value_f1_below_0.8"] += 1
        counts["unique_requests"] = len(keys)
        chosen_keys.update(keys)
        by_task[task] = dict(counts)
    if labelled != mined["rows"] or set(ledger) != chosen_keys or sum(
        stats["scanned"] for stats in by_task.values()
    ) != mined["scanned"]:
        raise ValueError(f"{role} replay does not match the mining outputs")
    return {"boundary": boundary, "fit": len(fit), "held": len(held), "cap_per_task": cap,
            "scanned": mined["scanned"], "mined": len(labelled), "ledger_requests": len(ledger), "tasks": by_task}


def audit(root, cap):
    roles = {role: audit_role(root, role, cap) for role in ("translator", "solver")}
    mixture = read_json(root / "verifiers/v-real/manifest.json")
    pairs = sum(cell["pairs"] for cell in mixture["pairs"].values())
    replacements = sum(cell["real_replacements"] for cell in mixture["pairs"].values())
    if replacements != sum(role["mined"] for role in roles.values()) or mixture["examples"] != pairs * 2:
        raise ValueError("Mined labels do not match the verifier mixture")
    return {"roles": roles, "verifier_pairs": pairs, "real_pair_replacements": replacements,
            "real_fraction": replacements / pairs, "mixture_cells": mixture["pairs"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.root, args.cap))
