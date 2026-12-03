# Future experiments to maximize the paper's chances

**Date:** December 2, 2026. **Companion to:** [PAPER_OUTLINE.md](PAPER_OUTLINE.md) (the paper these experiments serve), [NEXT_STEP_FEEDBACK_DRAFT.md](NEXT_STEP_FEEDBACK_DRAFT.md) (the merged plan), [REPORT.md](REPORT.md) (every result so far).

This file lists every experiment still needed before submission. Each one has a definition, steps, a goal and a decision rule. The order is set by what a reviewer would reject first: the non-formal result (E1), the MathGAP transfer loss (E2), and the missing standard baselines (E3, E4). The held-out confirmation (E10) runs last, once the method is fixed on development data.

## Conventions for every experiment

- **Development before confirmation.** E1–E9 use development data and choose settings. Nothing is claimed from them alone. E10 is pre-registered: settings, thresholds, code and data hashes are frozen before any held-out output exists.
- **One GPU type per comparison.** Every arm of one table runs on the same accelerator, dtype and inference settings.
- **Units and intervals.** Bootstrap over whole problems: MathGAP renderings of one problem, ProofWriter questions of one theory and paired worlds of one generator seed are resampled together. Intervals are paired 95% where arms share items.
- **Honest denominators.** Failed graphs (`no_chain`, `bad_reference`), unparsable outputs, caps and early stops count as unanswered or wrong at full coverage.
- **Training data.** Gold or code-made data only (option (b)). No adapter is trained on our own model outputs, except where an experiment names a mined-error arm explicitly.
- **Repair accounting.** Any step that changes an earlier output reports how many items it repaired and how many it damaged. A policy that damages more than it repairs is not adopted.
- **Cost.** Report input and output tokens, calls, scoring passes (both adapters of two-seed cross-scoring count) and wall time per item.
- **Seeds.** Headline arms are trained with three seeds before E10. Development screens may use one, as long as they say so.

## Priority and dependencies

| Order | Experiment | Closes | Depends on | Rough cost |
|---|---|---|---|---|
| 1 | E1 MuSiQue past the frozen 4B | Gate 2 | – | 2–3 GPU-days |
| 2 | E2 MathGAP transfer loss | Gate 1 | – | 2–3 GPU-days |
| 3 | E3 Standard uncertainty baselines | reviewer baseline gap | E1/E2 models for the final table; can start on U1 outputs | 1 GPU-day |
| 4 | E4 Comparative system baselines | Table A | E1/E2 | 2–3 GPU-days |
| 5 | E5 Coverage guarantee (conformal risk control) | "risk control" wording | E3 scores | CPU |
| 6 | E6 Faithfulness, pointing, early-stopping compute | explanation claims | E1/E2 models | 0.5 GPU-day + CPU |
| 7 | E7 Second non-formal dataset | external validity | E1 | 1–2 GPU-days |
| 8 | E8 Second model family and seeds | robustness | E1/E2 recipes fixed | 3–4 GPU-days |
| 9 | E9 Representation × scope micro-panel | appendix analysis | – | 0.5–1 GPU-day |
| 10 | E10 Pre-registered held-out test (U3) | Gate 4 | E1–E8 fixed | 1–2 GPU-days |

E1 and E2 can run in parallel on different machines, as long as each comparison stays on one GPU type.

---

## E1. MuSiQue: a 0.8B pipeline past the frozen 4B (Gate 2)

**Question.** Can the 0.8B pipeline beat the frozen 4B reasoning first (46.0% exact match on the 500-question dev sample) on a task where code cannot execute the steps, while abstaining usefully?

**Why it matters.** This is the paper's central non-formal result. Today the unified pipeline answers 34.6% (selected checkpoints) or 38.8% (full-epoch pair). The development controls locate the loss:
- the gold decomposition adds 5.6 points (to 44.4%);
- gold answers to earlier hops add another 11.8 (to 56.2%);
- a guaranteed supporting paragraph adds 1.0 (to 57.2%);
- giving each hop all paragraphs instead of the top ten adds 1.4, which is not significant (−1.0 to +4.0), for 86% more input tokens.

The bottlenecks are decomposition and errors carried from hop to hop. Single-hop reading is right only 67.1% of the time.

**Arms** (same 500 dev questions, one GPU type, top-10 code-filtered paragraphs):

| Arm | What changes |
|---|---|
| E1-0 | Current unified pair (reference): 34.6% / 38.8% |
| E1-a Reader capacity | MuSiQue hop solver trained on all answerable training hops (no 8,000 cap; about 45k reads); LoRA on attention and MLP projections; 2 epochs; two seeds |
| E1-b Decomposer capacity | The same for question → hop lines (all about 20k answerable questions), two seeds |
| E1-c Cross-scored hop selection | At each hop, candidates from both seeds (plus K = 4 samples when the two seeds' cross-score is below a dev threshold); keep the candidate with the highest two-seed cross-score before passing the bridge on |
| E1-d Whole-question 0.8B fine-tune (control, also B3 in E4) | The same MuSiQue training data as one question → answer model, matched update budget |
| E1-ref Frozen 4B reasoning first | Rerun on the same GPU type |

**Steps.**
1. Build the uncapped MuSiQue hop and decomposition mixtures (gold only), and a matched whole-question set.
2. Train E1-a and E1-b with two seeds each. Choose checkpoints by MuSiQue dev exact match on a 250-question fit half, then read out on the other 250.
3. Run E1-c with the selected adapters. Fix the threshold and K on the fit half.
4. Run E1-d and E1-ref on the same panels.
5. Read out on the assessment half:
   - exact match and F1;
   - per-hop F1;
   - support recall;
   - repairs and damages from E1-c;
   - risk–coverage (AURC; coverage and error at 10% and 20% target error);
   - cost.
6. If E1-a+b+c clears the goal, check that the other four tasks have not regressed when the larger MuSiQue data joins the unified mixture (one unified retrain or the per-task adapters of E2).

**Goal and decision rule.**
- **Success:** exact match above 46.0% on the assessment half, with the paired 95% interval against the frozen 4B above zero. Also non-zero coverage at 20% target error, and AURC better than the final-step-only score.
- **Partial:** 42–46%, then frame as matching a 4B at a fraction of the compute, with calibrated abstention.
- **Failure:** below 42%. The non-formal claim becomes "a constructive graph helps a 0.8B by 14–18 points over its frozen self" and the paper leans on reliability.

E1-c is adopted only if it repairs at least twice as many hops as it damages.

## E2. MathGAP's transfer loss (Gate 1)

**Question.** Can one unified pipeline keep MathGAP's held-out loose wordings without losing the other tasks? The unified translator scores 54.8% against 84.3% for the task-specific one. On "X would need N more to match Y" it flips direction 797 times against 129, and adding the 814 capped examples changed nothing.

**Arms** (MathGAP 960 dev passages plus the other four tasks' dev panels, one GPU type):

| Arm | What changes |
|---|---|
| E2-0 | Unified translator as is (reference) |
| E2-a Action-field IR | MathGAP sentences translated into literal fields (`subject`, `other`, `relation phrase`, `amount`, `unit`); a code table maps the phrase to a signed relation. The translator no longer inverts "to match" itself. Fidelity reported at both levels: literal fields and the resulting signed relation |
| E2-b Higher-capacity unified LoRA | rank 32 or 64, attention + MLP projections, 2 epochs, task-balanced batches |
| E2-c Shared base + per-task adapters | One frozen 0.8B base, five small task adapters, the same IR, graph builder and checks |
| E2-ref | Task-specific translators (existing) |

E2-a can be combined with E2-b or E2-c if it helps on its own.

**Steps.**
1. Implement E2-a as a new line kind in `unified.py`, with a code mapping from relation phrases to signs. Build training targets from the gold facts. The held-out wordings stay held out of training, as before.
2. Train E2-a, E2-b and E2-c (one seed for screening; three for the arm that is kept).
3. Evaluate every arm on all five tasks' dev panels, using the hybrid execution, the selected solver and the same checkpoint rule.
4. Read out:
   - per-task accuracy and the paired difference against the task-specific translator;
   - MathGAP by wording (F0/F1/F2) and the "to match" error count;
   - retraining variance (CLUTRR moved +7.3 points between two unified retrains).

**Goal and decision rule.**
- **Success:** MathGAP at 82% or more, and every other task within 1 point of its task-specific translator.
- If only E2-c succeeds, the paper's architecture is "one shared base, per-task adapters, one IR and graph". The single-adapter result is then reported as a capacity–interference finding.
- If nothing reaches 82%, the transfer loss is reported, with the held-out wording as the cause.

## E3. Standard uncertainty baselines

**Question.** Does our check (code plus two-seed cross-scoring) beat the uncertainty methods reviewers know, on the same outputs?

**Arms.** Every signal scores the same final answers of the selected pipeline (and, where defined, of the frozen 4B):

| Signal | Definition |
|---|---|
| MSP / final-token probability | Probability of the final answer under the model that produced it |
| Self-consistency | K = 8 sampled whole runs; confidence = agreement of the modal answer |
| Semantic entropy | MuSiQue only: cluster sampled answers by bidirectional entailment, entropy over clusters |
| P(True) | The same 0.8B, asked whether the proposed answer is correct (a self-review variant, included because reviewers expect it) |
| Verbalized confidence | Frozen 4B states a 0–100 confidence (the 0.8B cannot do this reliably; report if attempted) |
| Ours: code checks + two-seed cross-scoring | As in U2 |
| Ours: + own probability | As in U1 |

**Steps.**
1. Generate the samples K = 8 once per task, and cache them.
2. Compute every signal, then compare risk–coverage (AURC; coverage and error at 5%, 10% and 20% target error, calibrated on 60% of dev groups and read out on the rest), AUROC, calibration (ECE) and cost per item.

**Goal.**
- Our check has lower AURC than every standard baseline on at least four of five tasks, at lower or comparable cost.
- Where a standard baseline wins (most likely self-consistency on MuSiQue), report it and say why.

## E4. Comparative system baselines (Table A)

**Question.** Does the constructive hybrid graph beat the closest alternative pipelines, at matched model size and data?

| Arm | Definition |
|---|---|
| B1 | Frozen 0.8B, direct and reasoning first (exists for MuSiQue; extend to all five tasks) |
| B2 | Frozen 4B reasoning first (primary size bar) |
| B3 | Whole-question 0.8B fine-tune on the same gold data (E1-d for MuSiQue; per task elsewhere) |
| B4 | CGRiC-style post-hoc gate: a claim graph extracted from B2/B3 outputs, scored by the same small signals, with abstention. If CGRiC's information-lift procedure can be reproduced faithfully, include it; otherwise call the arm "post-hoc claim-graph gate" |
| B5 | Formal-only pipeline in the style of Logic-LM++ / VFR-LLM: 0.8B or 4B translator, a solver, syntax checks and self-refinement (not applicable to MuSiQue) |
| Literature | Published fine-tuned MuSiQue results (reported, not rerun), clearly labelled as different setups |

**Steps.**
1. Implement B3–B5 with the same prompts, data and budget limits as ours.
2. Run every arm on every applicable dev panel on one GPU type, then on the E10 held-out panels.
3. Read out accuracy at full coverage, risk–coverage, and cost.

**Goal.** Our hybrid pipeline beats B1, B3 and B5 everywhere they apply. It beats B4 on risk–coverage at matched base accuracy, and B2 on at least the formal tasks plus MuSiQue (E1).

## E5. A coverage guarantee: conformal risk control on the gate

**Question.** Can the gate carry a finite-sample guarantee that error stays at or below the target δ, instead of empirical thresholds only?

**Definition.**
- Split conformal risk control (or Learn-then-Test) over problem groups.
- The calibration set is the dev fit split; the score is the gate's confidence (weakest translation × weakest step, or the method chosen in E3).
- Targets δ ∈ {0.05, 0.10, 0.20} at 1 − α = 0.9.

**Steps.**
1. Implement the calibration as code (CPU).
2. Compare its coverage with the empirical thresholds at the same δ.
3. In E10, check the observed error on held-out data against δ.

**Goal.**
- If the guarantee holds with usable coverage (above 30% at δ = 0.20 on the formal tasks), the paper may say "risk control".
- Otherwise it says "selective prediction" and reports the empirical error.

The product of per-step scores is used only for ranking; it is never presented as a probability, because step errors are correlated.

## E6. Faithfulness, pointing and early-stopping compute

**Question.** Are the graph's explanations faithful, and does stopping at a failing prefix save compute?

**Readouts** (on the E1/E2 pipeline, dev, then E10):
- **Faithfulness by intervention.** Replace one on-path line with its gold version, or with a corrupted one, and record whether the answer changes. Do the same for off-path lines. On-path changes should move the answer; off-path changes should not (CLUTRR R1: 0 of 23 off-path changes moved the answer).
- **Pointing at the error.** Among wrong answers with a labelled wrong element, how often the weakest element is a wrong one, against chance.
- **One-step oracle repair.** Correct only the weakest element and report the share of wrong answers that become right (CLUTRR fresh set 6: 55%).
- **Early stopping.** Run online prefix stopping against full execution with the same cutoff. Report steps, tokens and seconds saved, and the change in coverage and error.

**Goal.** The off-path flip rate is near 0. Pointing is at least 3 times chance on every task with labels. Early stopping saves measurable compute at no loss of coverage at the same error.

## E7. A second non-formal dataset

**Question.** Is the non-formal result specific to MuSiQue?

**Definition.** 2WikiMultiHopQA (preferred: its evidence triples give gold hops), or HotpotQA. Check the licence before download; keep the data in its own folder and read it with isolated Python, as for MuSiQue.

**Steps.**
1. Convert to the hop IR and confirm, as in U0, that the gold IR reproduces the gold answers with gold hop answers supplied.
2. Run the E1 pipeline zero-shot (trained on MuSiQue only). Then fine-tune on the new dataset's training split with the same recipe.
3. Run B1, B2 and the E3 signals.

**Goal.** The trained 0.8B pipeline beats the frozen 0.8B by at least 10 points, and the check ranks answers better than final-token probability. Matching the frozen 4B is a bonus.

## E8. A second model family and three seeds

**Question.** Do the findings depend on Qwen3.5 or on one training seed?

**Definition.**
- One sub-1B open model from another family, chosen for licence, tokenizer support and size near 0.8B.
- Retrain the translator and step solver on the final mixture.
- Three seeds for every headline arm of E1 and E2.

**Steps.**
1. Choose and pin the model and revision, and check its licence.
2. Run the final pipeline's training and dev evaluation.
3. Report seed means and ranges for every headline number.

**Goal.**
- The direction of every headline comparison holds for the second family.
- Seed ranges are smaller than the effects claimed. Any finding that flips across seeds is reported as unstable.

## E9. Representation × scope micro-panel (appendix)

**Question.** Does the representation choice (signed equation against literal action fields) interact with context scope (target sentence only against a window), at a power where the 4B is not at ceiling?

**Definition.**
- The teammate's paired-world generator, enlarged to at least 128 paired worlds.
- Harder depths and loose wordings, so that the frozen 4B is below ceiling.
- The 2 × 2 factorial of representation and scope.
- Two-seed cross-scoring, added next to the existing discrete judges.

**Goal.** A clear interaction, with intervals, supporting E2-a's design. Cross-scoring separates errors where the discrete 0.8B judges accepted every claim (207 of 207, 7 of them wrong). This is appendix material, not a main contribution.

## E10. Pre-registered held-out test (U3, Gate 4)

**Question.** Do the development results hold on unseen data under a frozen protocol?

**Definition.**
- **Fresh held-out panels for every task**, reserved before any of them is opened:
  - MathGAP new cases in F1/F2;
  - CLUTRR and ProofWriter unseen stories and theories;
  - MedCalc test;
  - a held-out part of MuSiQue dev that E1 did not use;
  - E7's dataset if available.
- **Frozen beforehand, with SHA-256 hashes:** the pipeline, checkpoints, signals, thresholds, analysis script and data.

**Pre-registered tests** (Holm across the family):
1. Ours beats the frozen 4B on MuSiQue exact match (if E1 succeeded on dev).
2. Ours is non-inferior to the task-specific pipelines on each formal task (margin 2 points).
3. Our check has lower AURC than final-token probability and than self-consistency.
4. Pointing is at least 25 points above chance.
5. Observed error at the gate is at most δ (with E5's guarantee, if adopted).
6. Online early stopping saves compute against full execution at the same cutoff.

**Steps.**
1. Write the freeze receipt.
2. Run once, on one GPU type.
3. Score with the frozen script.
4. Report every test, including failures.

**Goal.** Tests 2–4 hold (they held on dev in comparable forms). Test 1 holds if E1 succeeded. Tests 5–6 hold if E5 and E6 support them.
