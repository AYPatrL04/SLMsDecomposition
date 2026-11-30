# Repository reorganization (November 30, 2026)

The repository was reorganized so that each part of the plan has its own folder. No experiment code, data or result changed; only file locations, the paths written inside files, and the names used for the two GPU machines.

## Where things moved

| Before | Now |
|---|---|
| `README.md` (the original MathGAP study) | [`experiments/0-original-study/README.md`](../experiments/0-original-study/README.md); the top-level README is now a map of the project |
| `results/` | `experiments/0-original-study/results/` |
| `analysis/LEARNED_PIPELINE_EXPERIMENT_PLAN.md`, the summary, reviews and real-world notes | `docs/` |
| `analysis/results/REPORT.md`, `SUMMARY.md` | `docs/` |
| `analysis/results/README.md` (ladder overview) | `experiments/1-ladder/OVERVIEW.md` |
| `analysis/LADDER_ANALYSIS_SPEC.md`, `analysis/p1/` | `experiments/1-ladder/` |
| `analysis/results/*.py` | `experiments/<part>/analysis/` |
| `analysis/results/*.json` | `experiments/<part>/results/` |
| `server/stages/*.json`, `make_*.py` (run specs) | `experiments/<part>/specs/` |
| `server/pipeline/run.py`, `local.py` | `pipeline/` |
| `server/Dockerfile*`, `server/image*-freeze.txt` | `pipeline/environment/` (`requirements-base.txt`, `requirements-kernels.txt`) |
| `runs/<first GPU server>/`, `runs/<GPU cluster>/` (not in Git) | `runs/a6000/`, `runs/v100/` |

Result files whose names carried a machine name now carry the GPU type (`_a6000`, `_v100`). Scripts that located the repository root by folder depth were adjusted for their new depth. Every path in the plan, the report, the specs, the scripts and the tests was rewritten to the new layout; all 98 tests pass.

## What was removed from the repository

- Machine-specific tooling (connection, job submission and the automatic fetch-and-analyse loop for two particular servers), their server ledgers and setup scripts. What a reader needs to run the experiments elsewhere is in [`pipeline/`](../pipeline/README.md).
- Run outputs that do not support any reported result (none were in Git): GPU environment and precision checks (`e0-*`), the reference run for them, the first X2 translator run (`x2-translate-1`, superseded by `x2-translate-2` after its bugs were fixed), and the first round of B0 step-solving runs (`sb-b0-*-1`), whose training mixture had no negative answers (REPORT Section 11.14). The report keeps the numbers the first B0 round produced, as the record of that gap.
- Logs of the automatic fetch-and-analyse loop.

## Hashes recorded in the plan that changed

The plan records the SHA-256 of files frozen before their test data existed. Three of them changed in this reorganization, only in the paths they contain (and, for `make_ma.py`, the machine name in its spec descriptions). Their logic is unchanged.

| File | SHA-256 recorded in the plan (before) | SHA-256 now |
|---|---|---|
| `experiments/3-translation/analysis/verify_r12.py` | `b0d0d89d649be729ab89fad1448a425224fbe2f671f1f768aa1221245b4a9f0e` | `0fa125f2cb027bcbe29a9c4e42942c2550ee8e29182e77d3e7ce4f57ddc92092` |
| `experiments/3-translation/analysis/verify_ma.py` | `75ee750a6a2ae6ab03a5cebd65094e279c4d5283afaac407d4d93a390981cd00` | `bc9f8eeca8a3aa7bc9694b742744468b34fae61c6ed90f548e11d4d573a72e75` |
| `experiments/3-translation/specs/make_ma.py` | `96f08fd9fe921dfd4b156a22d0ea4121fde300cf4c7d53f24c401b0832b8bcaa` | `52d5d8858028fa663551f3e606c6abd9fc98abc4b46693760de84a4659f6ae4c` |

The files frozen by hash in the tests (`xtasks.py`, `rulebased.py`, `clutrr.py`) and the data files were not touched.
