# Part 2: verified translation on fuzzy text (plan Section 13; Phase 2, T1a)

The turn from the ladder to translation: the model only translates each sentence of a MathGAP problem written in looser wording into a typed fact, and code solves. T1a measured which model size is enough (0.8B, 2B, 4B) and how untuned models do, before checks and repair were built.

**Status: T1a complete (exploratory, November 26, 2026); the rest of Phase 2 was superseded** by the move to real text tasks (Part 3). Results: [docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md](../../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md), Section 13.13.

## Files

- `specs/`: the three T1a runs.
- `analysis/`: the T1a readouts (they print their tables).
- Shared code: `src/slm_decomposition/` (`fuzzy`, `probe`, `translate`); data [data/phase2/](../../data/phase2/README.md) and `data/probes/`.

## Analysis scripts and their results

Run from the repository root, e.g. `python experiments/2-fuzzy-text/analysis/<script>.py --help`. Each script's docstring gives its exact command line.

| Script | What it reads out | Result |
|---|---|---|
| [`t1a_errors.py`](analysis/t1a_errors.py) | Sentence-test strata, the "to match" construction and the passage prediction | printed |
| [`t1a_probe.py`](analysis/t1a_probe.py) | Untuned models on "X would need N more to match Y", with and without the adapter | printed |

## Runs

Each run is a spec file in `specs/`; see [pipeline/README.md](../../pipeline/README.md) to run one. **Ran on** says where the run's outputs live after fetching: `runs/a6000/<run>` (NVIDIA RTX A6000, bfloat16, usually the `kernels` image) or `runs/v100/<run>` (NVIDIA V100, float32, `SLM_DTYPE=float32`, no flash-linear-attention). Outputs differ slightly between the two, so every comparison in the plan runs all its conditions on one GPU type; never compare numbers across them. `runs/` is not in Git.

| Run | Stage | Plan section | Ran on | What it does |
|---|---|---|---|---|
| [`t1a-4b-checkpoints-1`](specs/t1a-4b-checkpoints.json) | T1a | 13.13 | A6000 | retrain the 4B translator A3 (seed 17, same recipe and data as t1a-sweep-1) saving the adapter after updates 6, 12, 25, 50, 100, 250 and 500, and run  |
| [`t1a-base-probe-1`](specs/t1a-base-probe.json) | T1a | 13.13 | A6000 | the untuned Qwen3.5 0.8B, 2B and 4B (no adapter), zero-shot and with 8 worked examples, on the 710 'would need N more to match' sentences and 1,300 co |
| [`t1a-sweep-1`](specs/t1a-sweep.json) | T1a | 13.13 | A6000 | train the translator adapter A3 at 0.8B, 2B and 4B (seed 17, A1's recipe) and run the sentence-level test and translate-then-solve (T0) on the F0-F2 d |
