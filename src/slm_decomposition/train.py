"""Train the single shared adapter from the locked short-chain parent problems."""

import argparse
from collections import Counter
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from filelock import FileLock
import torch
from torch.nn import functional as F

from . import lora
from .common import load_config, read_json, select_model, sha256, write_json
from .fuzzy import translation_examples
from .model import encode_chat, load_model, synchronize
from .ladder_data import ladder_examples
from .training_data import assemble


def translation_training(source, spec):
    """Phase 2 translator (A3): one example per sentence and per question of the short-chain passages."""
    if spec["roles"] != ["translate"]:
        raise ValueError("The translate role trains alone, from the Phase 2 passages")
    rows = read_json(source)
    if len(rows) != spec["parents"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training passage count or IDs differ from the configured allocation")
    rows.sort(key=lambda row: hashlib.sha256(("mix|" + row["id"]).encode()).digest())
    examples = []
    for row in rows:
        n = len(row["reference"]["sentences"])
        for i, example in enumerate(translation_examples(row["reference"])):
            examples.append({"id": f"{row['id']}/" + ("question" if i == n else f"s{i}/translate"), **example})
    return examples


def training_examples(source, spec):
    if spec.get("roles") == ["examples"]:  # plan Section 46: a prebuilt mixture of {id, prompt, target, task} rows
        rows = read_json(source)
        if len(rows) != spec["parents"] or len({(r["task"], r["id"]) for r in rows}) != len(rows):
            raise ValueError("Example count or IDs differ from the configured allocation")
        return [{"id": f"{r['task']}:{r['id']}/{r['task']}", "prompt": r["prompt"], "target": r["target"]} for r in rows]
    if spec.get("roles") == ["entail"]:
        from .verify import training_examples as entail_examples
        return entail_examples(source, spec)
    if spec.get("roles") in (["clutrr"], ["medcalc"], ["proofwriter"]):
        from .xtasks import training_examples as task_examples
        return task_examples(spec["roles"][0], source, spec)
    if "translate" in spec.get("roles", []):
        return translation_training(source, spec)
    if spec.get("roles") == ["stepsolve"]:
        from .stepsolve import training_examples as step_examples
        return step_examples(source, spec)
    parents = read_json(source)
    if len(parents) != spec["parents"] or len({row["id"] for row in parents}) != len(parents):
        raise ValueError("Training parent count or IDs differ from the configured allocation")
    parents.sort(key=lambda row: hashlib.sha256(("mix|" + row["id"]).encode()).digest())
    # The default role list reproduces the archived study mixture exactly.
    role_names = spec.get("roles", ["study"])
    unknown = set(role_names) - {"study", "route", "verify", "evaluate", "program"}
    if unknown or not role_names:
        raise ValueError(f"Unknown or empty training roles: {sorted(unknown)}")
    examples = []
    for i, row in enumerate(parents):
        if "study" in role_names:
            examples.extend(assemble(row, i, spec["planner_every_parents"]))
        examples.extend(ladder_examples(row, i, role_names, spec))
    return examples


def tokenize(tokenizer, examples, limit):
    encodings = []
    for row in examples:
        prefix = encode_chat(tokenizer, row["prompt"])
        target = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if not prefix or len(prefix) + len(target) > limit:
            raise ValueError(f"Training example outside the configured token limit: {row['id']}")
        encodings.append((prefix, target))
    return encodings


def target_loss(model, example):
    """Mean cross entropy over one response, including EOS; prompts receive no loss."""
    prefix, target = example
    device = next(model.parameters()).device
    ids = torch.tensor([prefix + target[:-1]], device=device)
    states = model.lm.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, return_dict=True).last_hidden_state
    logits = model.lm.lm_head(states[:, -len(target):]).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.tensor(target, device=device))


def saved_state(model, state, full):
    """LoRA: the adapter tensors. Full fine-tuning (plan Section 39): every decoder weight, stored in bfloat16."""
    if not full:
        return {"adapter": state}
    return {"full": {name[len("lm."):]: p.to(torch.bfloat16) for name, p in state.items()}}


def epoch_order(examples, seed, balance_tasks=False):
    rng = random.Random(seed)
    if not balance_tasks:
        order = list(range(len(examples)))
        rng.shuffle(order)
        return order
    pools = {}
    for index, row in enumerate(examples):
        task = row["id"].rsplit("/", 1)[-1]
        pools.setdefault(task, []).append(index)
    size = max(map(len, pools.values()))
    samples = []
    for task in sorted(pools):
        pool = pools[task]
        draws = []
        while len(draws) < size:
            rng.shuffle(pool)
            draws.extend(pool[:size - len(draws)])
        samples.append(draws)
    rng.shuffle(samples)
    return [index for draw in zip(*samples, strict=True) for index in draw]


def train(config, source, output, max_updates=None, save_at=(), stop_after=None, full=False,
          segment_end=None, resume_state=None):
    """`save_at`: updates after which an intermediate adapter is saved as checkpoint-{update}.pt.

    `full`: train every weight of the decoder instead of a LoRA adapter (plan Section 39), with
    `training.full_learning_rate`, fp32 master weights and bfloat16 autocast where the GPU supports it.
    """
    if max_updates is not None and max_updates < 1:
        raise ValueError("--max-updates must be positive")
    if (segment_end is not None or resume_state is not None) and (full or max_updates is not None):
        raise ValueError("Segmented runs support planned LoRA training")
    spec = dict(config["training"], full=full) if full else config["training"]
    if full:
        os.environ["SLM_DTYPE"] = "float32"  # master weights; SLM_DTYPE would otherwise override the config
    seed = spec["seed"]
    examples = training_examples(source, spec)
    mixture = hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
    counts = Counter(row["id"].rsplit("/", 1)[-1] for row in examples)
    print(f"Prepared {len(examples)} training examples; SHA-256 {mixture}", flush=True)
    torch.manual_seed(seed)
    model, tok = load_model(config["model"])
    torch.manual_seed(seed)
    if full:
        model.requires_grad_(False)
        model.lm.requires_grad_(True)
        layout = {"full": True, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    else:
        layout = lora.attach(model, spec)
    base_rate = spec["full_learning_rate"] if full else spec["learning_rate"]
    encodings = tokenize(tok, examples, spec["max_sequence_tokens"])
    if spec["gradient_checkpointing"]:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.lm.enable_input_require_grads()
    model.lm.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=base_rate, weight_decay=spec["weight_decay"])
    accumulation = spec["accumulation"]
    balance_tasks = spec.get("balance_tasks", False)
    if balance_tasks and spec["roles"] != ["examples"]:
        raise ValueError("Task balancing requires a prebuilt labelled mixture")
    draws_per_epoch = max(counts.values()) * len(counts) if balance_tasks else len(examples)
    updates_per_epoch = math.ceil(draws_per_epoch / accumulation)
    available = updates_per_epoch * spec["epochs"]
    total = spec.get("planned_updates", available)
    if not 0 < total <= available:
        raise ValueError("Planned updates exceed the scheduled epochs")
    stop = total if max_updates is None else min(total, max_updates)
    if stop_after is not None:  # a planned early stop (plan 13.14): the schedule stays that of the full run
        stop = min(stop, stop_after)
    if any(not 0 < u < stop for u in save_at):
        raise ValueError(f"--save-at updates must lie between 1 and {stop - 1}")
    end = stop if segment_end is None else segment_end
    if not 0 < end <= stop:
        raise ValueError(f"Segment endpoint must lie between 1 and {stop}")
    device = next(model.parameters()).device
    autocast = (torch.autocast(device.type, dtype=torch.bfloat16)
                if full and device.type == "cuda" and torch.cuda.is_bf16_supported() else contextlib.nullcontext())
    initial = lora.adapter_state(model)
    history = []
    used_tokens = Counter()
    prior_seconds = 0.0
    provenance = {"examples": mixture, "spec": spec, "stop": stop, "layout": layout,
                  "model": config["model"]["checkpoint"], "revision": config["model"]["revision"],
                  "device": str(device), "dtype": str(next(model.lm.parameters()).dtype)}
    if resume_state is not None:
        resume = torch.load(resume_state, map_location="cpu", weights_only=True)
        if resume["provenance"] != provenance or not 0 < len(resume["history"]) < end:
            raise ValueError("The continuation does not match the saved training state")
        lora.restore(model, resume["adapter"])
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(resume["cuda_rng"], device)
        history = resume["history"]
        used_tokens.update(resume["optimizer_exposure"])
        prior_seconds = resume["seconds"]
    completed = len(history)
    started = time.perf_counter()
    for epoch in range(spec["epochs"]):
        if (epoch + 1) * updates_per_epoch <= completed:
            continue
        order = epoch_order(examples, seed + epoch, balance_tasks)
        for index in range(0, len(order), accumulation):
            if epoch * updates_per_epoch + index // accumulation < completed:
                continue
            group = order[index:index + accumulation]
            step = len(history) + 1
            warmup = spec["warmup_updates"]
            if step <= warmup:
                fraction = step / warmup
            else:
                fraction = 1 - (1 - spec["final_lr_fraction"]) * (step - warmup) / (total - warmup)
            rate = base_rate * fraction
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for j in group:
                prefix, target = encodings[j]
                used_tokens.update(examples=1, input_tokens=len(prefix), target_tokens=len(target))
                with autocast:
                    loss = target_loss(model, encodings[j]) / len(group)
                loss.backward()
                group_loss += float(loss.detach())
            if not math.isfinite(group_loss):
                raise FloatingPointError(f"Nonfinite target loss at update {step}")
            norm = torch.nn.utils.clip_grad_norm_(trainable, spec["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            history.append({"update": step, "loss": group_loss, "gradient_norm": float(norm),
                            "learning_rate": rate})
            if step in save_at:
                torch.save({**saved_state(model, lora.adapter_state(model), full), "metadata": layout, "training_spec": spec,
                            "model_id": config["model"]["checkpoint"], "revision": config["model"]["revision"],
                            "training_examples_sha256": mixture, "updates_completed": step},
                           output / f"checkpoint-{step}.pt")
            if step == completed + 1 or step % 24 == 0 or step == end:
                print(f"Update {step}/{stop}: target loss {group_loss:.4f}", flush=True)
            if step == end:
                break
        if len(history) == end:
            break
    synchronize(device)
    elapsed = prior_seconds + time.perf_counter() - started
    state = lora.adapter_state(model)
    if end < stop:
        temporary = output / "train-state.tmp"
        torch.save({"provenance": provenance, "adapter": state, "optimizer": optimizer.state_dict(),
                    "history": history, "optimizer_exposure": dict(used_tokens), "seconds": elapsed,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, temporary)
        os.replace(temporary, output / "train-state.pt")
        print(f"Saved continuation state after update {end}/{stop}", flush=True)
        return
    change = math.sqrt(sum(float((p - initial[k]).double().square().sum()) for k, p in state.items()))
    if not math.isfinite(change) or change <= 0:
        raise RuntimeError("Adapter parameters did not acquire a finite update")
    model.lm.eval()
    checkpoint = {**saved_state(model, state, full), "metadata": layout, "training_spec": spec,
                  "model_id": config["model"]["checkpoint"], "revision": config["model"]["revision"],
                  "training_examples_sha256": mixture, "updates_completed": len(history)}
    name = "adapter" if stop == total or stop_after is not None else "smoke-adapter"
    temporary = output / (name + ".tmp")
    torch.save(checkpoint, temporary)
    if not full:  # the saved adapter round-trips into the model
        lora.restore(model, torch.load(temporary, weights_only=True, map_location="cpu")["adapter"])
    receipt = {
        "model": checkpoint["model_id"], "revision": checkpoint["revision"], "seed": seed,
        "parents": spec["parents"], "examples": len(examples), "tasks": counts,
        "training_examples_sha256": mixture, "updates": len(history), "planned_updates": total,
        "trainable_parameters": layout["trainable_parameters"], "adapter_l2_change": change,
        "training_input_tokens": sum(len(prefix) for prefix, _ in encodings),
        "training_target_tokens": sum(len(target) for _, target in encodings),
        "optimizer_exposure": used_tokens,
        "device": str(device), "seconds": elapsed, "history": history,
        "checkpoint_sha256": sha256(temporary), "stopped_after": stop_after,
    }
    write_json(output / (name + "-receipt.json"), receipt)
    os.replace(temporary, output / (name + ".pt"))
    print(f"Saved {output / (name + '.pt')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.yaml"))
    parser.add_argument("--data", type=Path, help="Override the configured training set (JSON or JSON.gz)")
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    parser.add_argument("--max-updates", type=int, help="Stop early for a local smoke test")
    parser.add_argument("--seed", type=int, help="Override training.seed (adapter initialization and example order)")
    parser.add_argument("--model", help="An entry of the config's `models` (for example 0.8b); replaces the base model")
    parser.add_argument("--stop-after", type=int, help="Planned early stop: save adapter.pt after this many updates")
    parser.add_argument("--save-at", default="", help="Comma-separated updates after which to save checkpoint-{update}.pt")
    parser.add_argument("--segment-end", type=int, help="Save an optimizer continuation at this global update")
    parser.add_argument("--resume-state", type=Path, help="Continue from a prior segment's train-state.pt")
    parser.add_argument("--full", action="store_true", help="Train every weight instead of a LoRA adapter (plan Section 39)")
    args = parser.parse_args()
    config = select_model(load_config(args.config), args.model)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".train.lock"), timeout=0):
        if any(args.output.glob("*.pt")):
            raise FileExistsError(f"An adapter already exists in {args.output}. Use a new output directory.")
        save_at = tuple(sorted({int(u) for u in args.save_at.split(",") if u.strip()}))
        train(config, args.data or Path(config["data"]["train"]), args.output, args.max_updates, save_at, args.stop_after,
              args.full, args.segment_end, args.resume_state)


if __name__ == "__main__":
    main()
