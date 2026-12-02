# Decomposition-Based Learning and Reasoning for Small Language Models

Can small language models (Qwen3.5 0.8B–4B) handle long chains of reasoning reliably? The project's current answer is a division of labour: a small trained model **translates** each sentence of a problem into typed facts, **code** builds the graph of steps, a solver (code, or a small trained model) works out each step, and every answer carries a **confidence**, so that uncertain answers are flagged or dropped and the system points at the step that caused them. Reliability (accuracy on the answers kept) is the headline measure.

A one-page summary of the findings is in [docs/SUMMARY.md](docs/SUMMARY.md); the full results are in [docs/REPORT.md](docs/REPORT.md); the design, every study and its pre-registered tests are in [docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md](docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md).

## Repository map

| Folder | Contents |
|---|---|
| [`experiments/`](experiments/README.md) | One folder per part of the plan, each with its run specs, analysis scripts, results and a README listing every run |
| [`docs/`](docs/) | The experiment plan, the results report, the summary, literature reviews, and the [reorganization note](docs/REORGANIZATION.md) |
| [`pipeline/`](pipeline/README.md) | Environment (Dockerfiles, exact package lists) and the runners that execute a run spec on your machine |
| `src/slm_decomposition/` | All model, training, inference, translation, verification and scoring code, shared by every part |
| `configs/` | Model, training and decoding settings per task |
| [`data/`](data/README.md) | Every panel and test set, built deterministically, with manifests and checksums |
| `tests/` | `python -m pytest -q` (104 tests, CPU only) |
| `runs/` | Run outputs (not in Git): `runs/a6000/`, `runs/v100/` by the GPU type a run used, `runs/local/` for local runs |

## The parts

| Part | What it asks | Status |
|---|---|---|
| [0. Original MathGAP study](experiments/0-original-study/README.md) | Splitting long arithmetic chains into short checked calls, one 4B adapter | Complete |
| [1. Component ladder](experiments/1-ladder/README.md) | Which learned component limits reliability as chains get deeper | Complete |
| [2. Fuzzy-text translation](experiments/2-fuzzy-text/README.md) | Model size needed to translate loosely worded sentences | T1a complete |
| [3. Translation layer](experiments/3-translation/README.md) | Small translators, checked choice among samples, rules first, confidence and pointing at errors, on CLUTRR, ProofWriter and MedCalc | Complete |
| [4. Step solving](experiments/4-step-solving/README.md) | A small trained model does the solving steps, and each step is checked | In progress |
| [5. Graph construction](experiments/5-graph-construction/README.md) | Whether the graph built by code from translated facts is right, and which of its errors a review catches | G0 and G1 done |
| [6. Solving built graphs](experiments/6-solve-built-graphs/README.md) | The trained step solver on graphs that code builds from translated facts (C1-dev) | Done |
| [7. Re-translation](experiments/7-retranslation/README.md) | Re-translating the sentences the translators disagree on (TR) | TR1 done |
| [8. B1 on translated graphs](experiments/8-b1-translated/README.md) | The step solver's pre-registered test, end to end, on fresh panels | Done: all four tests hold |
| [9. MuSiQue (Stage D)](experiments/9-musique/README.md) | A task whose steps code cannot express: multi-hop reading comprehension | D0 pilot done |
| [10. Unified across tasks](experiments/10-unified/README.md) | One IR, graph builder and executor, with shared translator, solver and verification | U0 and U1 training done |

## Getting started

1. Set up the environment and download the models: [pipeline/README.md](pipeline/README.md).
2. Check it: `python -m pytest -q`.
3. Pick a run from a part's README and run its spec: `python pipeline/local.py experiments/<part>/specs/<spec>.json --gpus 0`.
4. Analyse it with the part's `analysis/` script listed next to the result it produced.

## Related work

[MathGAP](https://github.com/eth-lre/mathgap-experiments) provides the arithmetic proof generator; [CLUTRR](https://github.com/facebookresearch/clutrr), [ProofWriter](https://allenai.org/data/proofwriter) and [MedCalc-Bench Verified](https://github.com/nikhilk7153/MedCalc-Bench-Verified) provide the text tasks. The report's Section 11 and [docs/SHORT_TO_LONG_RESEARCH_REVIEW.md](docs/SHORT_TO_LONG_RESEARCH_REVIEW.md) compare the approach with translate-then-solve, sampling-and-choosing and verifier work.
