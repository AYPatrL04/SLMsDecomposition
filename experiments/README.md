# Experiments

One folder per part of the plan ([docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md](../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md)). Each holds:

- `README.md`: what the part asks, its status and headline, its analysis scripts with their result files, and every run with its plan section and the GPU type it ran on;
- `specs/`: one JSON file per run (run them with [pipeline/local.py](../pipeline/README.md)); `make_*.py` regenerate the larger studies' specs;
- `analysis/`: the scripts that read the fetched runs;
- `results/`: the scripts' outputs.

Code shared by all parts is in `src/slm_decomposition/`, settings in `configs/`, data in `data/`.

| Part | Plan sections | Question | Status | Results |
|---|---|---|---|---|
| [0-original-study](0-original-study/README.md) | 2 (starting point) | Does splitting long MathGAP chains into short checked calls beat whole-problem solving with one 4B adapter? | Complete | [README](0-original-study/README.md), [results](0-original-study/results/mathgap.json) |
| [1-ladder](1-ladder/README.md) | 1–12 (P0–P5) | Replacing programmed parts with learned ones one at a time: which learned part limits reliability as chains get deeper? | Complete | [REPORT](../docs/REPORT.md) Sections 1–10 |
| [2-fuzzy-text](2-fuzzy-text/README.md) | 13 (T1a) | Can a small model translate each sentence of loosely worded problems, and what size is enough? | T1a complete; rest superseded by Part 3 | Plan Section 13.13 |
| [3-translation](3-translation/README.md) | 14–38 | On real text (CLUTRR, ProofWriter, MedCalc), does a small trained translator with checked choice among samples, rules first and a code solver give reliable answers that know when to stop and point at their errors? | Complete | [REPORT](../docs/REPORT.md) Section 11, [SUMMARY](../docs/SUMMARY.md) |
| [4-step-solving](4-step-solving/README.md) | 31, 32, 39 | Can a small trained model do the solving steps itself, and do per-step checks tell when an answer is wrong? | In progress (development data) | [REPORT](../docs/REPORT.md) Section 11.14 |

**Naming.** A run is `<spec name>-<n>`, where `n` counts reruns of the same spec. Stage codes (X2, V3, F5, R12, SB-B0, ...) match the plan's section titles. Each part's run table says whether a run's outputs are in `runs/a6000/` or `runs/v100/`. Numbers are compared only within one GPU type, because bfloat16 on the A6000 and float32 on the V100 give slightly different outputs.

**Pre-registration.** Plan sections marked *pre-registered* fixed their tests, analysis script (by SHA-256) and data before the data existed; *exploratory* sections did not. The plan records both, and the report says which kind each result is.
