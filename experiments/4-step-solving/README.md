# Part 4: a small model solves step by step, and each step is checked (plan Section 39; Stage B)

The next layer: the model, not code, does the arithmetic, one or a few updates per call (k = 1, 2 or 4) over the structure it is given, carrying each value forward, and every step carries confidence signals (its own probability P, agreement with a second sample A, its own review R, and a code check C). The bar is a frozen model given the same structure. Design: plan Sections 31, 32 and 39.

**Status: in progress (development data only).** B0 (readiness: 0.8B, 2B and 4B, frozen and trained), SBD (harder panels), SBD2 (whether step checks rank answers where errors exist) and SBD3 (the same probes with the trained 2B) are done. B1, the pre-registered test, is not yet frozen. Results so far: [docs/REPORT.md](../../docs/REPORT.md), Section 11.14. Headline so far: the trained 0.8B (LoRA) answers 100%, 100% and 98.4% of 16-update dev questions at k = 1, 2, 4 (frozen: about 1%; trained in all weights: 61%), and stays near the ceiling on 32-update and unequal chains; the 2B and 4B LoRA reach 100%, 100% and 99.2%. The best frozen model given the same structure, the bar for B1, is the 2B at one update per call (84.4%); the frozen 4B reaches 70.3% at two updates per call but only 8.6% at one, through a format slip. Where solvers do err, ranking answers by their weakest step (probability or code check) beats the final step alone by a wide margin.

## Files

- `specs/`: one JSON file per run; `make_sb.py` writes the B0 specs.
- `analysis/`: `verify_sb.py` (readiness, the stop rule, the dev choices) and `verify_sbd.py` (the SBD and SBD2 readouts).
- `results/`: the JSON outputs.
- Shared code: `src/slm_decomposition/stepsolve.py` (prompts, gold targets, parsers, checks, arms) and `sb_panels.py` (B1 panels); settings [configs/stepsolve.yaml](../../configs/stepsolve.yaml); panels [data/ladder/](../../data/ladder/README.md); training parents `data/train.json.gz`.

## Analysis scripts and their results

Run from the repository root, e.g. `python experiments/4-step-solving/analysis/<script>.py --help`. Each script's docstring gives its exact command line.

| Script | What it reads out | Result |
|---|---|---|
| [`verify_sb.py`](analysis/verify_sb.py) | B0: readiness, the stop rule per size and regime (`stop`), dev choices | `results/sb_stop.json` (written when B0 finishes) |
| [`verify_sbd.py`](analysis/verify_sbd.py) | SBD, SBD2 and SBD3: accuracy by sign, node and chain accuracy, first wrong node, AURC per signal | [verify_sbd.json](results/verify_sbd.json) |

## Runs

Each run is a spec file in `specs/`; see [pipeline/README.md](../../pipeline/README.md) to run one. **Ran on** says where the run's outputs live after fetching: `runs/a6000/<run>` (NVIDIA RTX A6000, bfloat16, usually the `kernels` image) or `runs/v100/<run>` (NVIDIA V100, float32, `SLM_DTYPE=float32`, no flash-linear-attention). Outputs differ slightly between the two, so every comparison in the plan runs all its conditions on one GPU type; never compare numbers across them. `runs/` is not in Git.

| Run | Stage | Plan section | Ran on | What it does |
|---|---|---|---|---|
| [`sb-b0-0.8b-F-2`](specs/sb-b0-0.8b-F.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sb-b0-0.8b-T-2`](specs/sb-b0-0.8b-T.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sb-b0-0.8b-U-2`](specs/sb-b0-0.8b-U.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sb-b0-2b-F-2`](specs/sb-b0-2b-F.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sb-b0-2b-T-2`](specs/sb-b0-2b-T.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sb-b0-4b-F-2`](specs/sb-b0-4b-F.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sb-b0-4b-T-2`](specs/sb-b0-4b-T.json) | SB-B0 | 39 | A6000 | a small model solves two-chain MathGAP questions step by step |
| [`sbd-anchor-1`](specs/sbd-anchor.json) | SB-D | 39 | V100 | the rerun's trained 0.8B (LoRA, update 800) solving two-chain MathGAP questions step by step on harder ladder panels, to inform the B1 panel design |
| [`sbd-d32-1`](specs/sbd-d32.json) | SB-D | 39 | V100 | the rerun's trained 0.8B (LoRA, update 800) solving two-chain MathGAP questions step by step on harder ladder panels, to inform the B1 panel design |
| [`sbd-signals-1`](specs/sbd-signals.json) | SB-D | 39 | V100 | the rerun's trained 0.8B (LoRA, update 800) solving two-chain MathGAP questions step by step on harder ladder panels, to inform the B1 panel design |
| [`sbd-unequal-1`](specs/sbd-unequal.json) | SB-D | 39 | V100 | the rerun's trained 0.8B (LoRA, update 800) solving two-chain MathGAP questions step by step on harder ladder panels, to inform the B1 panel design |
| [`sbd2-ck100-1`](specs/sbd2-ck100.json) | SB-D2 | 39 | V100 | the rerun's 0.8B LoRA at checkpoint 100 solving step by step with every step signal, to preview whether step checks rank answers where errors exist |
| [`sbd2-ck300-1`](specs/sbd2-ck300.json) | SB-D2 | 39 | V100 | the rerun's 0.8B LoRA at checkpoint 300 solving step by step with every step signal, to preview whether step checks rank answers where errors exist |
| [`sbd2-full-k1-1`](specs/sbd2-full-k1.json) | SB-D2 | 39 | V100 | the rerun's 0.8B full fine-tune, final weights solving step by step with every step signal, to preview whether step checks rank answers where errors e |
| [`sbd2-full-k24-1`](specs/sbd2-full-k24.json) | SB-D2 | 39 | V100 | the rerun's 0.8B full fine-tune, final weights solving step by step with every step signal, to preview whether step checks rank answers where errors e |
| [`sbd3-2b-anchor-1`](specs/sbd3-2b-anchor.json) | SB-D3 | 39 | V100 | the rerun's trained 2B (LoRA, update 900) on D16-dev and D16n-dev, the same probe as sbd-anchor-1 for the 0.8B |
| [`sbd3-2b-ck100-1`](specs/sbd3-2b-ck100.json) | SB-D3 | 39 | V100 | the rerun's 2B LoRA at checkpoint 100 solving D16-dev step by step with every step signal, as sbd2-ck100-1 for the 0.8B |
| [`sbd3-2b-ck600-1`](specs/sbd3-2b-ck600.json) | SB-D3 | 39 | V100 | the rerun's 2B LoRA at checkpoint 600 solving D16-dev four updates per call with every step signal |
| [`sbd3-2b-d32-1`](specs/sbd3-2b-d32.json) | SB-D3 | 39 | V100 | the rerun's trained 2B (LoRA, update 900) on D32-dev, the same probe as sbd-d32-1 for the 0.8B |
| [`sbd3-2b-signals-1`](specs/sbd3-2b-signals.json) | SB-D3 | 39 | V100 | the rerun's trained 2B (LoRA, update 900) on D32-dev at k = 4 with every step signal, the same probe as sbd-signals-1 for the 0.8B |
| [`sbd3-2b-unequal-1`](specs/sbd3-2b-unequal.json) | SB-D3 | 39 | V100 | the rerun's trained 2B (LoRA, update 900) on U16a-dev and U16b-dev, the same probe as sbd-unequal-1 for the 0.8B |
