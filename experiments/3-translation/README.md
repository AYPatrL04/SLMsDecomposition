# Part 3: the translation layer on real text tasks (plan Sections 14–38)

A small trained model translates each sentence into typed facts; code builds the graph and solves; every answer carries a confidence, so low-confidence answers can be flagged or dropped. Tasks: CLUTRR kinship stories (main), ProofWriter NatLang, and MedCalc-Bench (clinical notes, the only real-world task). Studies, in order: X1/X2 baselines and translators (14), the V verifiers (15–19), more samples V6 (21, 23), ProofWriter P1 (22), seed checks S (24), the dev check (25), cross-scoring VX/VT (26, 28), rules first HY (26.1, 27), longer training L4/PWL/PW2/PWS (29, 30, 33, 34), the reliability ledger R0/VXE (32.3, 35), unseen fresh sets F5 (36, 36.1), checked derivations and the cascade R1/R2 (37), MedCalc reliability MA (38).

**Status: complete.** Results: [docs/REPORT.md](../../docs/REPORT.md), Section 11 (11.16 is R1/R2), and [docs/SUMMARY.md](../../docs/SUMMARY.md). Headline: trained 0.8B–4B translators beat frozen models by a wide margin; choosing among sampled translations adds 5–7 points on CLUTRR; rules first with a neural fallback reaches 94–95% on unseen stories; the least confident sentence of a wrong answer is the mistranslated one in 60% of cases, and sampling only where unsure matches sampling everywhere at a quarter of the cost.

## Files

- `specs/`: one JSON file per run; `make_*.py` wrote the specs of the larger studies (V6–V9, F5, R1/R2, MA).
- `analysis/`: the analysis scripts; the pre-registered ones were frozen before their test data existed (their SHA-256 are in the plan; see [docs/REORGANIZATION.md](../../docs/REORGANIZATION.md) for three that changed only in paths).
- `results/`: each script's JSON output. A `_v100` or `_a6000` suffix names the GPU type the study ran on.
- Shared code: `src/slm_decomposition/` (`translate`, `verify`, `candidates`, `xtasks`, `rulebased`, `derivation`, `direct`, `clutrr`, `clutrr_release`, `proofwriter`, `medcalc`); settings `configs/translate.yaml`, `clutrr.yaml`, `proofwriter.yaml`, `medcalc.yaml`, `verify.yaml`; data `data/clutrr/`, `data/proofwriter/`, `data/medcalc/`, `data/verify/`. `xtasks.py`, `rulebased.py` and `clutrr.py` are frozen by hash (tests check them); do not edit them.

## Analysis scripts and their results

Run from the repository root, e.g. `python experiments/3-translation/analysis/<script>.py --help`. Each script's docstring gives its exact command line.

| Script | What it reads out | Result |
|---|---|---|
| [`verify_analysis.py`](analysis/verify_analysis.py) | V: step verifiers V0–V2 against code checks and translator confidence (Section 15) | [verify_results.json](results/verify_results.json) |
| [`verify_failures.py`](analysis/verify_failures.py) | Where the step verifiers fail (Section 15) | [verify_failures.json](results/verify_failures.json) |
| [`verify_v3.py`](analysis/verify_v3.py) | V3 on fresh set test2 (Section 16) | [verify_v3_results.json](results/verify_v3_results.json) |
| [`verify_release.py`](analysis/verify_release.py) | V3 on CLUTRR's released test sets (Section 17) | [verify_release_results.json](results/verify_release_results.json) |
| [`verify_candidates.py`](analysis/verify_candidates.py) | V4/V5: more candidates, feedback (Sections 18–19) | [V100](results/verify_candidates_v100.json), [A6000](results/verify_candidates_a6000.json) |
| [`verify_scaling.py`](analysis/verify_scaling.py) | V6: 8 and 16 samples (Sections 21, 23) | [test3, V100](results/verify_scaling_v100.json), [release, A6000](results/verify_scaling_a6000.json), [test, V100](results/verify_scaling_test_v100.json) |
| [`verify_pw.py`](analysis/verify_pw.py) | ProofWriter P1 (Section 22) | [verify_pw_v100.json](results/verify_pw_v100.json) |
| [`diagnose_pw_n4.py`](analysis/diagnose_pw_n4.py) | Why N4 loses on ProofWriter (REPORT 11.3) | [diagnose_pw_n4.json](results/diagnose_pw_n4.json) |
| [`verify_seeds.py`](analysis/verify_seeds.py) | S: translator seeds 2 and 3 (Section 24) | [verify_seeds_v100.json](results/verify_seeds_v100.json) |
| [`check_samples.py`](analysis/check_samples.py) | The dev check: should samples be added? (Section 25) | [check_samples_v100.json](results/check_samples_v100.json) |
| [`verify_cross.py`](analysis/verify_cross.py) | VX: cross-scoring and a ProofWriter verifier, dev (Section 26) | [verify_cross_v100.json](results/verify_cross_v100.json) |
| [`report_numbers.py`](analysis/report_numbers.py) | Rules, best pipelines and the hybrid on test3 and ProofWriter (Section 26.1) | [report_numbers.json](results/report_numbers.json) |
| [`verify_hybrid.py`](analysis/verify_hybrid.py) | HY: rules first on test4 (Section 27) | [verify_hybrid_test4.json](results/verify_hybrid_test4.json) |
| [`verify_cross_test.py`](analysis/verify_cross_test.py) | VT: cross-scoring on test4 (Section 28) | [verify_cross_test4.json](results/verify_cross_test4.json) |
| [`verify_long.py`](analysis/verify_long.py) | L4, PWL, PWS: longer training and more seeds (Sections 29, 30, 34) | [L4](results/verify_long_l4.json), [PWL](results/verify_long_pw.json), [PWS](results/verify_long_pws.json) |
| [`verify_pw2.py`](analysis/verify_pw2.py) | PW2: the ProofWriter pipeline with the longer-trained 4B (Section 33) | [verify_pw2_a6000.json](results/verify_pw2_a6000.json) |
| [`r0_ledger.py`](analysis/r0_ledger.py) | R0/VXE: what each signal is worth, risk–coverage (Sections 32.3, 35) | [r0_ledger.json](results/r0_ledger.json), [r0_ledger_cross.json](results/r0_ledger_cross.json) |
| [`check_derivation.py`](analysis/check_derivation.py) | R1 exploratory: pointing at the wrong sentence on test3 (Section 32.4) | [check_derivation_test3.json](results/check_derivation_test3.json) |
| [`diagnose_translator_errors.py`](analysis/diagnose_translator_errors.py) | Where the 0.8B translator fails (REPORT 11.7) | [diagnose_translator_errors.json](results/diagnose_translator_errors.json) |
| [`verify_f5.py`](analysis/verify_f5.py) | F5: the full-schedule 4B on unseen test5, three seeds (Sections 36, 36.1) | [seed 17](results/verify_f5_test5.json), [seed 2](results/verify_f5_test5_seed2.json), [seed 3](results/verify_f5_test5_seed3.json) |
| [`verify_r12.py`](analysis/verify_r12.py) | R1/R2: checked derivations and the cascade on unseen test6 (Section 37); also run on test3 and test5 before freezing | [test6](results/verify_r12_test6.json), [test5](results/verify_r12_test5.json), [test3](results/verify_r12_test3.json) |
| [`verify_ma.py`](analysis/verify_ma.py) | MA: MedCalc reliability, pool and abstention (Section 38) | [verify_ma_test.json](results/verify_ma_test.json) |

## Runs

Each run is a spec file in `specs/`; see [pipeline/README.md](../../pipeline/README.md) to run one. **Ran on** says where the run's outputs live after fetching: `runs/a6000/<run>` (NVIDIA RTX A6000, bfloat16, usually the `kernels` image) or `runs/v100/<run>` (NVIDIA V100, float32, `SLM_DTYPE=float32`, no flash-linear-attention). Outputs differ slightly between the two, so every comparison in the plan runs all its conditions on one GPU type; never compare numbers across them. `runs/` is not in Git.

| Run | Stage | Plan section | Ran on | What it does |
|---|---|---|---|---|
| [`f5-dev-g1-1`](specs/f5-dev-g1.json) | F5 | 36 | V100 | CLUTRR dev: generation, the new 4B (Section 29, update 660), greedy, sample2, sample4, sample6, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-dev-g2-1`](specs/f5-dev-g2.json) | F5 | 36 | V100 | CLUTRR dev: generation, the new 4B (Section 29, update 660), sample1, sample3, sample5, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-dev-score-1`](specs/f5-dev-score.json) | F5 | 36 | V100 | CLUTRR dev: scoring the pair 0.8B + the new 4B: units with cross-scoring, V0, and every candidate's log-probability under both translators (sharded) |
| [`f5-s2-test5-08-1`](specs/f5-s2-test5-08.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's 0.8B, greedy, sample1, sample2, sample3, sample4, sample5, sample6, sample7, sample8 (T=0.7, top-p 0.95 for samp |
| [`f5-s2-test5-new-g1-1`](specs/f5-s2-test5-new-g1.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's new 4B (Section 29), greedy, sample3, sample6 (T=0.7, top-p 0.95 for samples) |
| [`f5-s2-test5-new-g2-1`](specs/f5-s2-test5-new-g2.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's new 4B (Section 29), sample1, sample4, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-s2-test5-new-g3-1`](specs/f5-s2-test5-new-g3.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's new 4B (Section 29), sample2, sample5, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-s2-test5-old-g1-1`](specs/f5-s2-test5-old-g1.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's earlier 4B (update 250), greedy, sample3, sample6 (T=0.7, top-p 0.95 for samples) |
| [`f5-s2-test5-old-g2-1`](specs/f5-s2-test5-old-g2.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's earlier 4B (update 250), sample1, sample4, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-s2-test5-old-g3-1`](specs/f5-s2-test5-old-g3.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's earlier 4B (update 250), sample2, sample5, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-s2-test5-score-new-1`](specs/f5-s2-test5-score-new.json) | F5 | 36.1 | V100 | CLUTRR test5: scoring the pair 0.8B + this seed's new 4B: units with cross-scoring, V0, and every candidate's log-probability under both translators ( |
| [`f5-s2-test5-score-old-1`](specs/f5-s2-test5-score-old.json) | F5 | 36.1 | V100 | CLUTRR test5: scoring the pair 0.8B + this seed's earlier 4B: units with cross-scoring, V0, and every candidate's log-probability under both translato |
| [`f5-s3-test5-08-1`](specs/f5-s3-test5-08.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's 0.8B, greedy, sample1, sample2, sample3, sample4, sample5, sample6, sample7, sample8 (T=0.7, top-p 0.95 for samp |
| [`f5-s3-test5-new-g1-1`](specs/f5-s3-test5-new-g1.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's new 4B (Section 29), greedy, sample3, sample6 (T=0.7, top-p 0.95 for samples) |
| [`f5-s3-test5-new-g2-1`](specs/f5-s3-test5-new-g2.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's new 4B (Section 29), sample1, sample4, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-s3-test5-new-g3-1`](specs/f5-s3-test5-new-g3.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's new 4B (Section 29), sample2, sample5, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-s3-test5-old-g1-1`](specs/f5-s3-test5-old-g1.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's earlier 4B (update 250), greedy, sample3, sample6 (T=0.7, top-p 0.95 for samples) |
| [`f5-s3-test5-old-g2-1`](specs/f5-s3-test5-old-g2.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's earlier 4B (update 250), sample1, sample4, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-s3-test5-old-g3-1`](specs/f5-s3-test5-old-g3.json) | F5 | 36.1 | V100 | CLUTRR test5: generation, this seed's earlier 4B (update 250), sample2, sample5, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-s3-test5-score-new-1`](specs/f5-s3-test5-score-new.json) | F5 | 36.1 | V100 | CLUTRR test5: scoring the pair 0.8B + this seed's new 4B: units with cross-scoring, V0, and every candidate's log-probability under both translators ( |
| [`f5-s3-test5-score-old-1`](specs/f5-s3-test5-score-old.json) | F5 | 36.1 | V100 | CLUTRR test5: scoring the pair 0.8B + this seed's earlier 4B: units with cross-scoring, V0, and every candidate's log-probability under both translato |
| [`f5-test5-08-1`](specs/f5-test5-08.json) | F5 | 36 | V100 | CLUTRR test5: generation, the X2-2 0.8B, greedy, sample1, sample2, sample3, sample4, sample5, sample6, sample7, sample8 (T=0.7, top-p 0.95 for samples |
| [`f5-test5-new-g1-1`](specs/f5-test5-new-g1.json) | F5 | 36 | V100 | CLUTRR test5: generation, the new 4B (Section 29, update 660), greedy, sample3, sample6 (T=0.7, top-p 0.95 for samples) |
| [`f5-test5-new-g2-1`](specs/f5-test5-new-g2.json) | F5 | 36 | V100 | CLUTRR test5: generation, the new 4B (Section 29, update 660), sample1, sample4, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-test5-new-g3-1`](specs/f5-test5-new-g3.json) | F5 | 36 | V100 | CLUTRR test5: generation, the new 4B (Section 29, update 660), sample2, sample5, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-test5-old-g1-1`](specs/f5-test5-old-g1.json) | F5 | 36 | V100 | CLUTRR test5: generation, the earlier 4B (X2-2, update 100), greedy, sample3, sample6 (T=0.7, top-p 0.95 for samples) |
| [`f5-test5-old-g2-1`](specs/f5-test5-old-g2.json) | F5 | 36 | V100 | CLUTRR test5: generation, the earlier 4B (X2-2, update 100), sample1, sample4, sample7 (T=0.7, top-p 0.95 for samples) |
| [`f5-test5-old-g3-1`](specs/f5-test5-old-g3.json) | F5 | 36 | V100 | CLUTRR test5: generation, the earlier 4B (X2-2, update 100), sample2, sample5, sample8 (T=0.7, top-p 0.95 for samples) |
| [`f5-test5-score-new-1`](specs/f5-test5-score-new.json) | F5 | 36 | V100 | CLUTRR test5: scoring the pair 0.8B + the new 4B: units with cross-scoring, V0, and every candidate's log-probability under both translators (sharded) |
| [`f5-test5-score-old-1`](specs/f5-test5-score-old.json) | F5 | 36 | V100 | CLUTRR test5: scoring the pair 0.8B + the earlier 4B: units with cross-scoring, V0, and every candidate's log-probability under both translators (shar |
| [`l4-seed17-1`](specs/l4-seed17.json) | L4 | 29 | V100 | the CLUTRR 4B translator with training seed 17 on its full planned schedule (660 updates; checkpoints 100/250/400/500), stop chosen on dev by the k>=1 |
| [`l4-seed2-1`](specs/l4-seed2.json) | L4 | 29 | V100 | the CLUTRR 4B translator with training seed 2 on its full planned schedule (660 updates; checkpoints 100/250/400/500), stop chosen on dev by the k>=10 |
| [`l4-seed3-1`](specs/l4-seed3.json) | L4 | 29 | V100 | the CLUTRR 4B translator with training seed 3 on its full planned schedule (660 updates; checkpoints 100/250/400/500), stop chosen on dev by the k>=10 |
| [`ma-dev-1`](specs/ma-dev.json) | MA | 38 | A6000 | MedCalc dev: seeded samples 1-8 of the X2-2 MedCalc translators (0.8B final, 4B update 250) on top of their greedy outputs, then scoring all 18 candid |
| [`ma-test-1`](specs/ma-test.json) | MA | 38 | A6000 | MedCalc test: seeded samples 1-8 of the X2-2 MedCalc translators (0.8B final, 4B update 250) on top of their greedy outputs, then scoring all 18 candi |
| [`p1-baseline-1`](specs/p1-baseline.json) | P1 | 22 | V100 | the frozen 4B direct and chain-of-thought baselines on every ProofWriter NatLang test question (CoT in 4 shards) |
| [`p1-score-1`](specs/p1-score.json) | P1 | 22 | V100 | scoring units, V0 and translator log-probabilities for the ProofWriter candidates of run p1-translate-1 (greedy + 4 samples per translator, dev and te |
| [`p1-translate-1`](specs/p1-translate.json) | P1 | 22 | V100 | ProofWriter NatLang translators (0.8B stopped at 1,000 updates, 4B at 250, checkpoints on the way), each size's checkpoint chosen on dev answer accura |
| [`pw2-dev-1`](specs/pw2-dev.json) | PW2 | 33 | A6000 | ProofWriter NatLang dev with the 0.8B translator (update 1,000) and the longer-trained 4B (update 1,000, Section 30): greedy and seeded samples 1-4 of |
| [`pw2-test-1`](specs/pw2-test.json) | PW2 | 33 | A6000 | ProofWriter NatLang test with the 0.8B translator (update 1,000) and the longer-trained 4B (update 1,000, Section 30): greedy and seeded samples 1-4 o |
| [`pwl-1`](specs/pwl.json) | PWL | 30 | V100 | both ProofWriter NatLang translators on their full planned schedule (2,078 updates; checkpoints 0.8B 1000/1500, 4B 250/500/1000/1500), each size's che |
| [`pws-seed2-1`](specs/pws-seed2.json) | PWS | 34 | A6000 | user request): ProofWriter NatLang translators (0.8B and 4B) trained with seed 2 on the public train split, stopped at update 1,000 of the 2,078-updat |
| [`pws-seed3-1`](specs/pws-seed3.json) | PWS | 34 | A6000 | user request): ProofWriter NatLang translators (0.8B and 4B) trained with seed 3 on the public train split, stopped at update 1,000 of the 2,078-updat |
| [`r12-dev-g1-1`](specs/r12-dev-g1.json) | R12 | 37 | V100 | CLUTRR dev: generation, the new 4B (Section 29, update 660), sample9, sample11, sample13, sample15 (T=0.7, top-p 0.95 for samples) |
| [`r12-dev-g2-1`](specs/r12-dev-g2.json) | R12 | 37 | V100 | CLUTRR dev: generation, the new 4B (Section 29, update 660), sample10, sample12, sample14, sample16 (T=0.7, top-p 0.95 for samples) |
| [`r12-dev-score-1`](specs/r12-dev-score.json) | R12 | 37 | V100 | CLUTRR dev: scoring the pair 0.8B + the new 4B over greedy and samples 1-16 of both: units with cross-scoring, V0, and every candidate's log-probabili |
| [`r12-test6-08-g1-1`](specs/r12-test6-08-g1.json) | R12 | 37 | V100 | CLUTRR test6: generation, the X2-2 0.8B, greedy, sample2, sample4, sample6, sample8, sample10, sample12, sample14, sample16 (T=0.7, top-p 0.95 for sam |
| [`r12-test6-08-g2-1`](specs/r12-test6-08-g2.json) | R12 | 37 | V100 | CLUTRR test6: generation, the X2-2 0.8B, sample1, sample3, sample5, sample7, sample9, sample11, sample13, sample15 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-4b-g1-1`](specs/r12-test6-4b-g1.json) | R12 | 37 | V100 | CLUTRR test6: generation, the new 4B (Section 29, update 660), greedy, sample6, sample12 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-4b-g2-1`](specs/r12-test6-4b-g2.json) | R12 | 37 | V100 | CLUTRR test6: generation, the new 4B (Section 29, update 660), sample1, sample7, sample13 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-4b-g3-1`](specs/r12-test6-4b-g3.json) | R12 | 37 | V100 | CLUTRR test6: generation, the new 4B (Section 29, update 660), sample2, sample8, sample14 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-4b-g4-1`](specs/r12-test6-4b-g4.json) | R12 | 37 | V100 | CLUTRR test6: generation, the new 4B (Section 29, update 660), sample3, sample9, sample15 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-4b-g5-1`](specs/r12-test6-4b-g5.json) | R12 | 37 | V100 | CLUTRR test6: generation, the new 4B (Section 29, update 660), sample4, sample10, sample16 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-4b-g6-1`](specs/r12-test6-4b-g6.json) | R12 | 37 | V100 | CLUTRR test6: generation, the new 4B (Section 29, update 660), sample5, sample11 (T=0.7, top-p 0.95 for samples) |
| [`r12-test6-score-1`](specs/r12-test6-score.json) | R12 | 37 | V100 | CLUTRR test6: scoring the pair 0.8B + the new 4B over greedy and samples 1-16 of both: units with cross-scoring, V0, and every candidate's log-probabi |
| [`s-seed2-1`](specs/s-seed2.json) | S | 24 | V100 | the X2-2 CLUTRR translator recipe with training seed 2 (0.8B full schedule; 4B stopped at 250 updates, stop chosen on dev k>=10 from 25/50/100/250), t |
| [`s-seed3-1`](specs/s-seed3.json) | S | 24 | V100 | the X2-2 CLUTRR translator recipe with training seed 3 (0.8B full schedule; 4B stopped at 250 updates, stop chosen on dev k>=10 from 25/50/100/250), t |
| [`v-verifier-1`](specs/v-verifier.json) | V | 15 | A6000 | step verifiers trained only on public data |
| [`v3-release-1`](specs/v3-release.json) | V3-release | 17 | A6000 | the X2-2 CLUTRR translators (0.8B final, 4B at 100 updates) on CLUTRR's own released test sets (v1: two generalisation and four robustness sets, 3,977 |
| [`v3-test2-1`](specs/v3-test2.json) | V3 | 16 | A6000 | the X2-2 CLUTRR translators (0.8B final, 4B at 100 updates) on 1,800 fresh CLUTRR-style test stories (test2); scoring units; V0 (public DeBERTa-v3-lar |
| [`v4-dev-1`](specs/v4-dev.json) | V4-V5 | 18-19 | V100 | CLUTRR dev: the X2-2 CLUTRR translators' greedy translations, 4 seeded samples each (T=0.7, top-p 0.95), and one feedback re-translation of open steps |
| [`v4-release-1`](specs/v4-release.json) | V4-V5 | 18-19 | A6000 | CLUTRR dev and the release's generalisation sets: the X2-2 CLUTRR translators' greedy translations, 4 seeded samples each (T=0.7, top-p 0.95), and one |
| [`v4-test-1`](specs/v4-test.json) | V4-V5 | 18-19 | V100 | CLUTRR test: the X2-2 CLUTRR translators' greedy translations, 4 seeded samples each (T=0.7, top-p 0.95), and one feedback re-translation of open step |
| [`v4-test2-1`](specs/v4-test2.json) | V4-V5 | 18-19 | V100 | CLUTRR test2: the X2-2 CLUTRR translators' greedy translations, 4 seeded samples each (T=0.7, top-p 0.95), and one feedback re-translation of open ste |
| [`v6-dev-g1-1`](specs/v6-dev-g1.json) | V6 | 21 | V100 | CLUTRR dev: generation job 1 of 2 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-dev-g2-1`](specs/v6-dev-g2.json) | V6 | 21 | V100 | CLUTRR dev: generation job 2 of 2 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-dev-score-1`](specs/v6-dev-score.json) | V6 | 21 | V100 | CLUTRR dev: scoring units, V0 and translator log-probabilities (sharded) for greedy + 16 samples of each translator, read from runs v6-dev-g1..g2 (and |
| [`v6-release-1`](specs/v6-release.json) | V6 | 21 | A6000 | CLUTRR dev and the release's generalisation sets: seeded samples 5-16 of the X2-2 translators on top of run v4-release-1's greedy and samples 1-4; sco |
| [`v6-test-g1-1`](specs/v6-test-g1.json) | V6 | 21 | V100 | CLUTRR test: generation job 1 of 3 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test-g2-1`](specs/v6-test-g2.json) | V6 | 21 | V100 | CLUTRR test: generation job 2 of 3 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test-g3-1`](specs/v6-test-g3.json) | V6 | 21 | V100 | CLUTRR test: generation job 3 of 3 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test-score-1`](specs/v6-test-score.json) | V6 | 21 | V100 | CLUTRR test: scoring units, V0 and translator log-probabilities (sharded) for greedy + 16 samples of each translator, read from runs v6-test-g1..g3 (a |
| [`v6-test3-g1-1`](specs/v6-test3-g1.json) | V6 | 21 | V100 | CLUTRR test3: generation job 1 of 6 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test3-g2-1`](specs/v6-test3-g2.json) | V6 | 21 | V100 | CLUTRR test3: generation job 2 of 6 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test3-g3-1`](specs/v6-test3-g3.json) | V6 | 21 | V100 | CLUTRR test3: generation job 3 of 6 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test3-g4-1`](specs/v6-test3-g4.json) | V6 | 21 | V100 | CLUTRR test3: generation job 4 of 6 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test3-g5-1`](specs/v6-test3-g5.json) | V6 | 21 | V100 | CLUTRR test3: generation job 5 of 6 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test3-g6-1`](specs/v6-test3-g6.json) | V6 | 21 | V100 | CLUTRR test3: generation job 6 of 6 (greedy and seeded samples, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v6-test3-score-1`](specs/v6-test3-score.json) | V6 | 21 | V100 | CLUTRR test3: scoring units, V0 and translator log-probabilities (sharded) for greedy + 16 samples of each translator, read from runs v6-test3-g1..g6  |
| [`v8-test4-g1-1`](specs/v8-test4-g1.json) | HY | 27 | V100 | CLUTRR test4: generation job 1 of 3 (greedy and seeded samples 1-8, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v8-test4-g2-1`](specs/v8-test4-g2.json) | HY | 27 | V100 | CLUTRR test4: generation job 2 of 3 (greedy and seeded samples 1-8, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v8-test4-g3-1`](specs/v8-test4-g3.json) | HY | 27 | V100 | CLUTRR test4: generation job 3 of 3 (greedy and seeded samples 1-8, T=0.7, top-p 0.95, of the X2-2 translators) |
| [`v8-test4-score-1`](specs/v8-test4-score.json) | HY | 27 | V100 | CLUTRR test4: scoring units, V0 and translator log-probabilities (sharded) for greedy + 8 samples of each translator, read from runs v8-test4-g1..g3 |
| [`vx-dev-1`](specs/vx-dev.json) | VX | 26 | V100 | (a) every dev candidate translation of CLUTRR and ProofWriter scored by both translators (cross-scoring); (b) a 0.8B verifier trained on 23,500 pairs  |
| [`vx-test4-1`](specs/vx-test4.json) | VT | 28 | V100 | CLUTRR test4: every candidate translation (greedy + samples 1-8 of both X2-2 translators, from runs v8-test4-g1..g3-1) scored by both translators (cro |
| [`vxe-dev-1`](specs/vxe-dev.json) | VXE | 35 | V100 | CLUTRR dev: greedy + samples 1-8 of both X2-2 translators (uploaded from earlier V100-cluster runs) scored by both translators (cross-scoring), for th |
| [`vxe-test-1`](specs/vxe-test.json) | VXE | 35 | V100 | CLUTRR test: greedy + samples 1-8 of both X2-2 translators (uploaded from earlier V100-cluster runs) scored by both translators (cross-scoring), for t |
| [`vxe-test3-1`](specs/vxe-test3.json) | VXE | 35 | V100 | CLUTRR test3: greedy + samples 1-8 of both X2-2 translators (uploaded from earlier V100-cluster runs) scored by both translators (cross-scoring), for  |
| [`x1-direct-baseline-1`](specs/x1-direct-baseline.json) | X1 | 14 | A6000 | frozen Qwen3.5 0.8B, 2B and 4B with no adapter answer the development sets directly and with step-by-step reasoning (cap 1,024 tokens), to confirm the |
| [`x2-test-1`](specs/x2-test.json) | X2-test | 14 | A6000 | Test-set evaluation (plan Section 14) of the X2-2 translators chosen on dev (CLUTRR 0.8B final and 4B at 100 updates; MedCalc 0.8B final and 4B at 250 |
| [`x2-translate-2`](specs/x2-translate-2.json) | X2 | 14 | A6000 | X2 rerun with the fixes from x2-translate-1 (plan Section 14): CLUTRR stories with every chunk ending in a full stop, gold relations written in both d |
