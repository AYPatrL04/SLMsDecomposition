# Component Ladder: Overview

*Status on November 29, 2026, 7:56 pm PST. The ladder sections below are as of November 25; since then the project moved to the translation phase (the model only translates each sentence; code solves). Its results are in [REPORT.md, Section 11](../../docs/REPORT.md), and what is running now is in Section 11.12.*

## The question

Can a small model (Qwen3.5-4B, one LoRA adapter, trained only on short chains) solve much deeper reasoning chains when the work is split into short, checked calls? And which learned component limits reliability as depth grows: routing, carry verification, merging or final evaluation?

The task is MathGAP's two-chain signed comparisons. Each question asks for the difference between two people's amounts, and each amount is reached through a chain of 8 to 32 comparison statements. Inputs stay short (about 450–1,200 tokens), so the test is about depth, not about long context.

## The method: a ladder

The pipeline starts with every component programmed or given (oracle routes, a deterministic carry check, an executed merge). One component at a time is then replaced by a learned version:

| Step | What becomes learned | Condition |
|---|---|---|
| Reference | Nothing; chunks are checked deterministically | L1 |
| Routing | Which statements to follow | L2 |
| Verification | Whether each carried value is right | L3 (L3o with oracle routes) |
| Evaluation | Whether to accept the final answer | L4 (L4o) |

The baselines are whole-question answering (Direct, Review, a vote of three), one call per operand (Flat), a whole-question program (PAL) and a symbolic solver as the ceiling. A program axis replaces text chunks or the merge with executed code.

## Phases

| Phase | Purpose | Status | Outcome |
|---|---|---|---|
| P0, P0b | Code, panels, tests, programs | Done | All checks pass |
| P1 | Reproduce the original study on the server | Done | Passed: Compact 1,003 against 1,012 archived |
| P2 | Learned routing | Done | **Gate A failed** after one revision; continued with oracle routes |
| P3 | Learned verifier and evaluator | Done | **Gate B passed**; the learned evaluator fails its operating point |
| P4 | Depth and branching; freeze | Done | Settings and analysis frozen on Nov 23 |
| P5 | Confirmation (3 seeds, 5 panels) | **Done** (Nov 25) | H1–H6 tested on three seeds (below). Exploratory re-runs with the trace fixes: done and reported (Nov 25) |
| Phase 2 (T0–T5) | Verified translation on fuzzy text: the model translates each sentence into canonical form; code decomposes, checks (including direction anchors) and corrects | Planned (Nov 25) | Gate 0 in T1 decides whether a 4B model can translate reliably. See the [plan, Section 13](../../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md#13-phase-2-verified-translation-on-fuzzy-text-added-november-25-2026) and [REPORT.md, Section 10.3](../../docs/REPORT.md) |
| Translation phase (Nov 26–28) | Small trained translators (Qwen3.5 0.8B and 4B) turn each sentence into fixed-form facts; code solves; a combined score chooses among sampled translations. CLUTRR and ProofWriter | **Running** | Combined score and samples confirmed on four CLUTRR test sets and three seeds; rules-first hybrid, cross-scoring and longer training under test. See [REPORT.md, Section 11](../../docs/REPORT.md) |

## Main findings so far (development panels, plus the P5 confirmation where noted)

- **Depth breaks whole-question methods, but not pipelines that split each chain into short chunks.** At depth 32, L1 gets 63/64 in development and 96.9% of 256 in confirmation; Direct gets 1/64 and 2.7%. On the larger confirmation panel the carry check matters too: L0 (no carry check) gets 93.4%.
- **The 4B model cannot learn the routing.** Complete routes: 66% at D8, 14% at D16. In confirmation, learned routing is 17–41 points below oracle routing on all three seeds.
- **The learned carry verifier is safe but adds little.** It wrongly flags 1–6% of correct carries, and the chunk calls rarely make errors for it to catch.
- **The learned final evaluator does not work;** deterministic certification does.
- **Negative answers are the weak spot** when the merger gets no checker feedback. Every training answer was positive.
- **Training seeds vary by about 11 points,** so every claim needs three seeds.
- **Two trace-reading bugs misled the feedback merger** (found and fixed Nov 25). Chunk models copy the prompt's original-ID note: text lines labelled `S1=R6:` were dropped, and program comments citing `# R14` were marked invalid. The source check then flagged correct amounts, and the merger re-solved whole chains, often wrongly. How often depends on the seed. It explains 80 of seed 3's 102 wrong L1 answers at D8, and most of seeds 2 and 3's program-chunk gap at D16. H6 was mostly the bug and H5's size is unreliable. See [REPORT.md, Section 7.7](../../docs/REPORT.md).
- **With the fixes (exploratory re-runs),** L1 at D8 rises to 95.3%, 94.7% and 92.0% for seeds 17, 2 and 3 (from 90.8%, 94.5% and 80.1%), and L1p at D16 to 91.6%, 89.8% and 94.7% (from 90.4%, 59.4% and 54.9%). L1m does not change; Flat at D16 improves only for seed 17 (56.4% → 68.8%). Re-tested: the executed merge's lead (H6) shrinks to 1–3 points, the learned verifier (H3b) fails on all three seeds, chunking still beats Flat by 27–67 points, and the gap between text and program chunks (H5) shrinks to a few points with a seed-dependent direction (−4.5, −5.1, +2.5). L1 at D16 rises to 96.1%, 94.9% and 92.2%.
- **Program and text chunks are close at D16 once the bug is fixed:** text chunks lead by 4.5 and 5.1 points for seeds 17 and 2, program chunks by 2.5 for seed 3. As frozen, seeds 2 and 3 trailed by 33–35 points because of the bug. Which format wins depends on the seed's chunk failure: seeds 17 and 2 write programs that drop the carry line, while seed 3's first text chunks skip to the last statements, which the carry check cannot repair (exploratory diagnosis). For seed 17 the cause is carried-in chunk programs that leave out the line setting the carried amount (exploratory diagnosis).
- **Executed merges beat the neural merger in direction on every seed** (+5.9, +1.4 and +14.6 points at D8 as frozen), but only by 1–3 points once the bug is fixed.

## Confirmation results (P5, three seeds)

Hypotheses are tested on D8 and D16 with Holm correction, separately for seeds 17, 2 and 3; a result counts as confirmed only if all three point the same way. D32, U16a and U16b are descriptive (seed 17 only). Differences are in points; "S" marks Holm p < 0.05. Figures "with the fix" are exploratory re-tests against L1 re-run with the trace fix, not part of the frozen analysis (REPORT.md, Section 7.7).

| Test | Panel | Seed 17 | Seed 2 | Seed 3 | Verdict |
|---|---|---|---|---|---|
| H1: learned routing noninferior to oracle routing | D8 | −17.2 | −41.0 | −34.2 | **Not supported on any seed** |
| H2a–d: chunked L1 beats Direct, vote of 3, Flat, whole program | D16 | +92, +94, +39, +95 S | +93, +94, +39, +95 S | +86, +86, +63, +87 S | **Confirmed** (with the fixes, H2c is +27.3, +38.3, +67.2 S) |
| H3a: learned verifier beats no check | D8 | +3.3 S | +1.8 S | +4.9 S | **Confirmed**, small |
| H3b: learned verifier noninferior to deterministic check | D8 | −1.8 | −1.0 | +11.3 S | **Not confirmed** (seed 3 passes because of the bug; with the fix −6.2, −1.2, −0.6, failing on every seed) |
| H4: learned final gate | D8 | keeps 64.8% | keeps 60.5% | keeps 74.0% | **Not supported on any seed** |
| H5: program chunks vs text chunks | D16 | −4.9 S | −35.2 S | −32.6 S | **Text chunks better on every seed;** seeds 2 and 3's size is mostly the bug (with the fixes: −4.5 S, −5.1 S, +2.5 S, so no consistent direction) |
| H6: executed merge beats neural merger | D8 | +5.9 S | +1.4 | +14.6 S | **Same direction, not reliably confirmed;** with the fixes +1.2, +1.2, +2.7 S |

Accuracy on the descriptive panels (seed 17, 256 questions each):

| Condition | D32 | U16a | U16b |
|---|---:|---:|---:|
| L1 | 96.9% | 92.2% | 96.5% |
| L1m (executed merge) | 96.5% | 96.9% | 96.9% |
| L1p (program chunks) | 91.4% | 91.4% | 94.1% |
| L3o (learned verifier) | 88.3% | 91.0% | 91.0% |
| B4 Flat | 27.7% | 69.1% | 61.7% |
| B1 Direct | 2.7% | 29.7% | 30.5% |

L1m scores 96.5–96.9% on all five panels, and the learned verifier passes Gate B on all five. See [REPORT.md](../../docs/REPORT.md), Section 7.

## Files

| File | Contents |
|---|---|
| [REPORT.md](../../docs/REPORT.md) | Full results of P1–P5, with tables, interpretation and limitations |
| [collect_results.py](analysis/collect_results.py) | Prints every scored run from `runs/a6000/` |
| [diagnose_program_chunks.py](analysis/diagnose_program_chunks.py) | Where text and program chunks fail on one panel (REPORT.md, Section 7.6) |
| [diagnose_merge_feedback.py](analysis/diagnose_merge_feedback.py) | Dropped chunk lines and misleading source-check notes for one condition and panel (REPORT.md, Section 7.7) |
| [diagnose_text_vs_program.py](analysis/diagnose_text_vs_program.py) | Where text and program chunks fail on one panel, and how wrong first text chunks went wrong (REPORT.md, Section 7.7) |
| [verify_scaling.py](../3-translation/analysis/verify_scaling.py) | V6: V3 choosing among 4, 8 or 16 samples per translator on CLUTRR test3, the released test and the release's generalisation stories (REPORT.md, Section 11.1) → `verify_scaling_v100.json`, `verify_scaling_test_v100.json`, `verify_scaling_a6000.json` |
| [verify_pw.py](../3-translation/analysis/verify_pw.py) | ProofWriter NatLang: V3 and V4 on a second task, with the frozen 4B baselines (REPORT.md, Section 11.2) |
| [verify_pw2.py](../3-translation/analysis/verify_pw2.py) | Plan Section 33 (PW2, exploratory): the ProofWriter pipeline with the longer-trained 4B, plus both-translator probability (C4b, N4u-Lb, V3b) → `verify_pw2_a6000.json` (REPORT.md, Section 11.2) |
| [diagnose_pw_n4.py](../3-translation/analysis/diagnose_pw_n4.py) | Why N4 loses to C10 on ProofWriter (exploratory; REPORT.md, Section 11.3) |
| [diagnose_translator_errors.py](../3-translation/analysis/diagnose_translator_errors.py) | Where the 0.8B translator's greedy translations fail on CLUTRR test3 (3 seeds) and ProofWriter test: by sentence features and error kind (exploratory; REPORT.md, Section 11.7) → `diagnose_translator_errors.json` |
| [check_derivation.py](../3-translation/analysis/check_derivation.py) | Plan Section 32.4 (R1, exploratory): whether the least confident sentence points at the error, and one-fix repair, on CLUTRR test3 (REPORT.md, Section 11.7) → `check_derivation_test3.json` |
| [r0_ledger.py](../3-translation/analysis/r0_ledger.py) | Plan Section 32.3 (R0, exploratory): the risk–coverage ledger, i.e. accuracy, coverage at dev thresholds and AURC with each signal of V3 removed and with General signals only, on test3, test, release-gen and ProofWriter test → `r0_ledger.json`; with `--cross` (plan Section 35), the both-translator arms on test3, test and test4 → `r0_ledger_cross.json` (REPORT.md, Section 11.8) |
| [report_numbers.py](../3-translation/analysis/report_numbers.py) | Rules, neural-symbolic, trained-parts-only and hybrid numbers on CLUTRR test3 and ProofWriter test (exploratory; REPORT.md, Section 11.4) |
| [verify_hybrid.py](../3-translation/analysis/verify_hybrid.py) | Plan Section 27: rules first, N8u fallback, on fresh stories (test4) → `verify_hybrid_test4.json`; refuses to run if the frozen rule or solver code changed (REPORT.md, Section 11.9) |
| [verify_cross.py](../3-translation/analysis/verify_cross.py) | Plan Section 26: cross-scoring and the ProofWriter verifier, dev only (REPORT.md, Section 11.5) → `verify_cross_v100.json` |
| [check_samples.py](../3-translation/analysis/check_samples.py) | Dev check of V3's score against translator probability, before adding samples (exploratory; REPORT.md, Section 11.10) |
| [verify_cross_test.py](../3-translation/analysis/verify_cross_test.py) | Plan Section 28 (pre-registered): cross-scoring on fresh set 4 → `verify_cross_test4.json` (REPORT.md, Section 11.9) |
| [verify_f5.py](../3-translation/analysis/verify_f5.py) | Plan Sections 36 and 36.1 (F5, pre-registered): the full-schedule CLUTRR 4B against the earlier 4B on fresh set 5, N8u, the hybrid, Lb and risk–coverage → `verify_f5_test5.json` (seed 17; REPORT.md, Section 11.10), `verify_f5_test5_seed2.json` and `verify_f5_test5_seed3.json` (seeds 2 and 3); refuses to run if the frozen rule or solver code changed |
| [verify_r12.py](../3-translation/analysis/verify_r12.py) | Plan Section 37 (R1 and R2, pre-registered): answers with a checked derivation (pointing at the wrong sentence, one-fix repair, faithfulness, explanation correctness, calibration, path coverage) and the escalation cascade against full sampling, with and without rules first → `verify_r12_test6.json` (pending); exploratory runs on used sets before freezing: `verify_r12_test5.json`, `verify_r12_test3.json`. The answer's path comes from `src/slm_decomposition/derivation.py` |
| [verify_long.py](../3-translation/analysis/verify_long.py) | Plan Sections 29–30 (exploratory): translators on their full training schedule → `verify_long_l4.json` (REPORT.md, Section 11.6), `verify_long_pw.json` (Section 11.2); with `--seeds` (plan Section 34), ProofWriter translators with training seeds 17, 2 and 3 → `verify_long_pws.json` (Section 11.2) |
| [verify_seeds.py](../3-translation/analysis/verify_seeds.py) | Whether V3's and V4's gains hold for translators trained with other seeds (plan Section 24; REPORT.md, Section 11.6) → `verify_seeds_v100.json` |
| [retest_with_fixes.py](analysis/retest_with_fixes.py) | Every hypothesis re-tested with the conditions re-run with the trace fixes (exploratory; REPORT.md, Section 7.7) |
| [../LEARNED_PIPELINE_EXPERIMENT_PLAN.md](../../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md) | Design, phases, gates and dated running notes; Phase 2 in Section 13 |
| [../LADDER_ANALYSIS_SPEC.md](LADDER_ANALYSIS_SPEC.md) | Frozen confirmatory hypotheses and amendments |
| [../p1/P1_ARCHIVED_COMPARISON.md](results/P1_ARCHIVED_COMPARISON.md) | P1 against the archived study |
| [../realworld/REAL_WORLD_APPLICATIONS.md](../../docs/REAL_WORLD_APPLICATIONS.md) | Where this method could apply, the doubts, and follow-up experiments |
