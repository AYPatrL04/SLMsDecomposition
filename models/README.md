# Fine-tuned weights worth keeping

This folder keeps copies of the fine-tuned adapters behind the project's positive or headline results, so they don't depend on the run folders in `runs/`. All are LoRA adapters: rank 16 on the attention projections, loaded on top of the named Qwen3.5 base model and revision.

- `registry.json` gives each file's SHA-256, size, base model, source run, what it does, the evidence for keeping it, and the licence of its training data.
- `collect.py` copies the files and rebuilds the registry. Add an entry there when a new result earns a model its place, then run `python models/collect.py`.

The weights themselves (`*.pt`) are not in Git; only this README, `collect.py` and `registry.json` are tracked.

| Folder | Models | Why they are kept |
|---|---|---|
| `step-solver/` | B0's 0.8B (update 800), 2B (900) and 4B (800); the 0.8B with seeds 2 and 3 | B1 (pre-registered): the trained 0.8B beats the frozen 2B and matches the 4B; it adds no errors of its own (C1-dev, C1S) |
| `mathgap-translator/` | T1a translators at 0.8B, 2B and 4B | the 0.8B is B1's pipeline translator; the 2B and 4B are its reviewers (G1) |
| `clutrr-translator/` | the 0.8B (seeds 17, 2, 3), the 4B at X2's stop, and the 4B on its full schedule (seeds 17, 2, 3) | pre-registered fresh-set results: neural pipeline 92.1–92.6%, rules-first 94.4–95.5%, R1/R2 |
| `proofwriter-translator/` | 0.8B and 4B on their full schedules | test 95.6% and 96.9% |
| `medcalc-translator/` | 0.8B and 4B (250 updates) | test 74.5% and 77.5%, ahead of the frozen 4B (63.0%) |
| `ladder/` | adapter A1, seeds 17, 2, 3 | P5 (pre-registered): chunked solving confirmed on all seeds |
| `unified/` | the U1 translator and step solver | **pending**: trained, not yet evaluated |

**Licences.** Adapters trained on CLUTRR inherit CC BY-NC 4.0, so they are non-commercial. MedCalc data is CC BY-SA 4.0; ProofWriter and MuSiQue are CC BY 4.0. The base models' licences are those on their model cards. Nothing here is released.

Not kept: the 0.8B step verifiers V1/V2 (they did not beat the translators' own probabilities), the 0.8B step solver trained in full (61% against 99.5% for LoRA), and the first B0 round (trained before the data fix). They remain in `runs/`.
