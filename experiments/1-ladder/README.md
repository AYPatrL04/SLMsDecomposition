# Part 1: the component ladder on MathGAP (plan Sections 1–12; phases P0–P5)

Can a small model (Qwen3.5-4B, one LoRA adapter trained on short chains) solve much deeper two-chain comparisons when the work is split into short, checked calls, and which learned component limits reliability as depth grows: routing, carry verification, merging or final evaluation? Starting with every part programmed, one part at a time is replaced by a learned version, at 8, 16 and 32 updates per chain.

**Status: complete** (P5 confirmation November 25, 2026). Results: [docs/REPORT.md](../../docs/REPORT.md), Sections 1–10; overview: [OVERVIEW.md](OVERVIEW.md); pre-registered tests: [LADDER_ANALYSIS_SPEC.md](LADDER_ANALYSIS_SPEC.md). Headline: short local calls stay reliable with depth while whole-question methods fail; a learned router and a learned final checker did not work, so later parts keep the graph in code.

## Files

- `specs/`: one JSON file per run (P1 environment check, P2 routing, P3 verification, P4 depth, P5 confirmation and its exploratory re-runs).
- `analysis/`: scripts that tabulate and diagnose the scored runs.
- `results/`: [P1_ARCHIVED_COMPARISON.md](results/P1_ARCHIVED_COMPARISON.md) (the environment check against the archived study). The ladder's tables are generated from the runs by `collect_results.py`.
- Shared code: `src/slm_decomposition/` (`panels`, `ladder_roles`, `ladder_data`, `programs`, `ladder`, `ladder_score`, `source_check`); settings [configs/ladder.yaml](../../configs/ladder.yaml); panels [data/ladder/](../../data/ladder/README.md).

## Analysis scripts and their results

Run from the repository root, e.g. `python experiments/1-ladder/analysis/<script>.py --help`. Each script's docstring gives its exact command line.

| Script | What it reads out | Result |
|---|---|---|
| [`collect_results.py`](analysis/collect_results.py) | Every scored ladder run as plain tables (the source of REPORT Sections 3–7) | printed |
| [`compare_p1.py`](analysis/compare_p1.py) | P1: the retrained A0 against the archived study | [P1_ARCHIVED_COMPARISON.md](results/P1_ARCHIVED_COMPARISON.md) |
| [`retest_with_fixes.py`](analysis/retest_with_fixes.py) | The frozen D8/D16 hypotheses re-tested with the trace-fix re-runs (REPORT 7.7) | `runs/a6000/retest_with_fixes.json` |
| [`diagnose_merge_feedback.py`](analysis/diagnose_merge_feedback.py) | Why the neural merger fails when both amounts are right (REPORT 7.7) | printed |
| [`diagnose_program_chunks.py`](analysis/diagnose_program_chunks.py) | Where text and program chunks fail on one panel (REPORT 7.6) | printed |
| [`diagnose_text_vs_program.py`](analysis/diagnose_text_vs_program.py) | Why text and program chunks lose different questions (REPORT 7.6) | printed |

## Runs

Each run is a spec file in `specs/`; see [pipeline/README.md](../../pipeline/README.md) to run one. **Ran on** says where the run's outputs live after fetching: `runs/a6000/<run>` (NVIDIA RTX A6000, bfloat16, usually the `kernels` image) or `runs/v100/<run>` (NVIDIA V100, float32, `SLM_DTYPE=float32`, no flash-linear-attention). Outputs differ slightly between the two, so every comparison in the plan runs all its conditions on one GPU type; never compare numbers across them. `runs/` is not in Git.

| Run | Stage | Plan section | Ran on | What it does |
|---|---|---|---|---|
| [`p1-environment-1`](specs/p1-environment.json) | P1 | 8, 12 | A6000 | ladder smoke test on a 1-update adapter, then retrain A0 (seed 17) and replay the full 1,024-question study panel for comparison with the archived agg |
| [`p2-a0-check-1`](specs/p2-a0-check.json) | P2 | 8, 12 | A6000 | run L1 with the P1 A0 adapter on the D8 development panel, to tell whether A1's weak L1 (80/128) comes from A1's extra roles or from the new panel |
| [`p2-router-2`](specs/p2-router-2.json) | P2 | 8, 12 | A6000 | the router prompt now names the statement through which the holder was reached, and A1 is retrained (seed 17) with that line; then L1, L2- (L2m) and L |
| [`p2-router-1`](specs/p2-router.json) | P2 | 8, 12 | A6000 | train A1 (seed 17, all ladder roles), then run L1, L2- (L2m) and L2 on the D8 and D16 development panels for Gate A |
| [`p2-seeds-1`](specs/p2-seeds.json) | P2 | 8, 12 | A6000 | retrain A1 (revision-1 data) with seeds 2 and 3 and run L1 on the D8 development panel; seed 17 gave 116/128, and the first A1 (nearly identical data) |
| [`p3-verify-1`](specs/p3-verify.json) | P3 | 8, 12 | A6000 | Verifier and evaluator development with oracle routes (Gate A failed after revision 1): run L2no, L3o, L4o and L4do with the seed-17 A1 from p2-router |
| [`p4-depth-1`](specs/p4-depth.json) | P4 | 8, 12 | A6000 | run every baseline and oracle-route condition on the U16a, U16b, D16n and D32 development panels with the seed-17 A1 from p2-router-2, to fix caps bef |
| [`p5-confirm-s17-1`](specs/p5-confirm-s17.json) | P5 | 8, 12 | A6000 | every non-learned-route condition on the D8, D16, D32, U16a and U16b confirmation panels, plus L2 on D8 for H1; Holm-combined H1-H6 after D16 |
| [`p5-confirm-s3-1`](specs/p5-confirm-s3.json) | P5 | 8, 12 | A6000 | Confirmation, seed 3 only (split from p5-confirm-seeds-1 steps 6-10 to run on GPU 1; frozen spec of 2026-11-23): D8: L1, L2, L2no, L3o, L4o, L1m; D16: |
| [`p5-confirm-seeds-1`](specs/p5-confirm-seeds.json) | P5 | 8, 12 | A6000 | only the conditions named in H1-H6, on their hypothesis panels (D8: L1, L2, L2no, L3o, L4o, L1m; D16: L1, B1, B3, B4, B6, L1p), Holm-combined per seed |
| [`p5x-flat-fix-1`](specs/p5x-flat-fix.json) | P5x | 8, 12 | A6000 | after the 'S1=R6:' label fix (2026-11-25), Flat (B4) on the D16 confirmation panel and L1m on the D8 confirmation panel, for seeds 17, 2 and 3 |
| [`p5x-l1-fix-1`](specs/p5x-l1-fix.json) | P5x | 8, 12 | A6000 | L1 on the D8 confirmation panel for seeds 17, 2 and 3 after the fix that accepts 'S1=R6:' line labels in trace assembly and the source check (2026-11- |
| [`p5x-l1d16-fix-1`](specs/p5x-l1d16-fix.json) | P5x | 8, 12 | A6000 | L1 on the D16 confirmation panel for seeds 17, 2 and 3 with both trace fixes (2026-11-25) |
| [`p5x-l1p-fix-1`](specs/p5x-l1p-fix.json) | P5x | 8, 12 | A6000 | L1p (program chunks) on the D16 confirmation panel for seeds 17, 2 and 3 after both trace fixes of 2026-11-25 ('S1=R6:' labels, and '# R<n>' comments  |
