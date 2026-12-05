# E10 / U3 pre-registration draft

Prepared December 3, 2026; endpoints 3 and 5 and the E7 panel revised December 4 after a teammate review. **Draft, pending E1 and E2 decisions.** Finalize the settings and sign the hash receipt as soon as the E1 development comparison and the E2 MathGAP decision are complete. E8 can run independently. The locked evaluation is a single run on the V100 setup. Development results can set thresholds and determine which planned tests are eligible, before any held-out inference.

## Decisions required for the freeze

| Field | Evidence or value to record |
|---|---|
| MuSiQue pipeline | E1 fit-selected reader and translator, peer checkpoints, retrieval count, candidate budget and trigger, and routing policy. Record the frozen 4B and U1 assessment results and the E1 decision from `e1-cross-dev-2`. |
| Formal pipeline | E2-d paired development decision, or the E2-c adapter decision if needed. Record the translation checkpoints, shared or per-task dispatch, compatible peer checkpoints, solver, and the formal-only baselines. |
| Scoring and operating points | Exact score formula, handling of censored and missing scores, coverage/risk definitions, and thresholds per task and risk target. Fit on the locked development calibration groups. Record achieved coverage, the E3 self-consistency settings, and any E5 procedure used for a finite-sample guarantee. |
| Runtime | Cluster, GPU type, image and dependency revisions, dtype and backend, seeds, batch sizes, decoding caps, and how generation, scoring, retries and execution are timed. |
| Evaluation methods | Commit or exact code snapshot, baseline arm configs, statistical script and seeds, versions, and the full multiplicity family. |

## Reserved panels and reporting units

- **MathGAP:** fresh F1/F2 panels, grouped by canonical problem ID. Record render-generation seeds and source-group exclusion checks.
- **CLUTRR and ProofWriter:** unseen stories and theories. Group paired outcomes by story or theory.
- **MedCalc:** the official test rows. Group by original source note where multiple questions share it.
- **MuSiQue primary:** 641 rows outside the 500 development prompts, sharing neither a hop ID nor a supporting paragraph with them. Bootstrap over the 322 connected groups built from shared hop IDs or supporting paragraphs. Keep the stricter 548-row no-shared-answer sensitivity and the 1,917-row composition analysis secondary. Record the exact ID-to-group mappings for all three panels. Derive attainable precision from grouped development paired differences before fixing the test margin or claiming adequate power.
- **E7 (2WikiMultiHopQA), proposed December 4:** a draft 1,000-question panel, drawn from question metadata only before any model read it (`experiments/10-unified/analysis/make_e7_heldout.py` → `runs/local/future-e7/heldout-draft/`, primary SHA-256 `e6be1171…`).
  - **Eligibility:** unused rows of the pinned dev Parquet that share no supporting article with the 500-question E7 development panel or with any question in the E7 training subset (18,101 questions). 5,901 rows qualify.
  - **Composition:** all 116 eligible bridge-comparison questions, then 295 compositional, 295 inference and 294 comparison questions in SHA-256 order.
  - **Grouping:** bootstrap over the 944 groups connected by shared supporting articles (the largest has 4 questions). Even with 1,000 nearly independent questions, the interval is about ±3 points, against about ±4.3 for MuSiQue's 641.
  - **Sensitivity:** a strict set of 2,635 questions (2,483 groups) that share no article with any training question at all. It has no bridge-comparison questions and few inference ones, so it is not the primary panel.
  - **The training subset must not change before the freeze.** Adding training questions changes eligibility.
  - **Same platform.** E7's frozen controls, pipeline and held-out run must all run on one platform. The local controls ran on Apple silicon, so either the held-out E7 run uses that platform throughout, or the controls are repeated on the V100 before freeze.
  - The 500-question E7 development panel stays development only.

## Confirmatory endpoints

1. MuSiQue exact-match difference against frozen 4B reasoning-first, conditional on the E1 development gate. Freeze the effect direction, analysis, and attainable margin before running.
2. Formal-task paired noninferiority against the task-specific systems, with a two-point accuracy margin on each predeclared task.
3. **Ranking the same answers (revised December 4, before freeze).** Full-denominator AURC of the pipeline's score against 8-sample self-consistency under a predeclared non-inferiority margin, and against the producing model's own weakest-element probability.
   - Score ProofWriter `Unknown` answers with the all-theory rule. Report score coverage and charge both cross-scoring passes.
   - On the four code-executed tasks, **last-line probability is a labelled reference only, never a primary comparator.** Code makes those answers, so the last translated line is not an answer confidence. Under the all-theory rule, on ProofWriter it becomes an arbitrary last theory sentence (AURC 0.0212 on development data), a strawman.
   - On MuSiQue the final-step probability remains a valid comparator.
   - Record the self-consistency margin and the total end-to-end timing contrast in the freeze receipt.
3b. **Ranking against the matched whole-question model (B3).** B3's answer probability ranks *different answers* (its own), so it cannot enter the same-answer AURC test of endpoint 3, where accuracy and ranking would be confounded.
   - Compare the systems instead by the AUROC of each system's score for separating its own right and wrong answers, and by risk at matched coverage (20%, 50%, 80%).
   - Report full-coverage accuracy and per-item end-to-end time next to them, so the pipeline's extra cost is shown against what it buys.
   - On development data (REPORT.md 11.27), AUROC is 0.86, 0.96 and 0.88 for the pipeline's cross-score against 0.63, 0.70 and 0.50 for B3 on MathGAP, CLUTRR and MedCalc.
4. Error pointing at least 25 percentage points above the predeclared chance comparator. Freeze the denominator, eligible boundaries, and the handling of ties and unscored examples.
5. Observed accepted-answer risk at the declared threshold and corresponding coverage. If E5 is adopted, record its calibration procedure, risk level, confidence level, and minimum meaningful coverage. Fix the target and eligibility before looking at held-out outcomes.
   - **Rerun E5 on development data before the freeze, after the E2 decision and the ProofWriter all-theory fix.** The December 3 run used U2's outputs, with MathGAP's held-out wording broken and ProofWriter's `Unknown` answers unscored.
   - **The number of calibration groups limits what can be certified.** With Holm over all 153 tests at α = 0.1, the first rejection needs at least 143 accepted calibration groups with zero errors for a 5% target, 70 for 10% and 33 for 20%. MathGAP has 96 calibration groups and ProofWriter 72, so they can never certify 5% under the current procedure.
   - **Proposed change, development only:** fixed-sequence testing over cutoffs within each task × target (the standard Learn-then-Test ordering), with Bonferroni over the 15 task × target pairs. This needs 98, 48 and 23 zero-error groups respectively.
6. Early-stop wall time against full execution followed by the same gate, conditional on E6 supporting the comparison. Report decision agreement and paired losses and repairs.

List every eligible primary test in the receipt and apply Holm correction across that family. Publish grouped confidence intervals and report all frozen tests, including failures, along with acceptance counts, score coverage, cap failures, and per-arm input/output tokens and wall time.

## Freeze receipt checklist

Record the timestamp, E1/E2 decision artifacts, hypothesis family, complete thresholds, and actual SHA-256 values for every selected model/adapter, prompt or policy file, config, executor/analysis snapshot, evaluation panel, reference file, group mapping, and dependency lock. Include immutable Slurm run specs and the pinned base-model revisions. Verify file hashes at staging and again before scoring. Keep held-out scoring keys separate from inference inputs. The receipt becomes final only when all selected fields are complete and the files match their recorded hashes.
