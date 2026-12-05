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

**Question.** Can the 0.8B pipeline beat the frozen 4B reasoning first on a task where code cannot execute the steps, while abstaining usefully? The frozen 4B scores 46.0% exact match on the 500-question dev sample, but **48.8% on the 250-question assessment half** that E1 reports on (43.2% on the fit half; V100 run `u1-baselines-c-1`). The assessment half is easier for every system (U1's full-epoch pair: 42.0% against 35.6% on the fit half), so the bar is the 4B on the same half, never the 500-question 46.0%.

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
| E1-e Cross-scored decomposition selection (backup lever) | Run only if E1-a + E1-c lands in the partial zone. For each question, candidate decompositions from the decomposers already trained (U1, E1-b seeds 17 and 2), plus K = 4 samples if those disagree. Keep the one with the highest two-seed cross-score. About 1–2 extra calls per question; aims at the 5.6-point gold-decomposition gap. Its threshold and K are fixed on the fit half |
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
All thresholds are relative to the frozen 4B (E1-ref) on the same 250 assessment questions and the same GPU type: 48.8% in the existing V100 run.
- **Success:** exact match above the frozen 4B on the assessment half (above 48.8% today), with the paired 95% interval of the difference above zero. Also non-zero coverage at 20% target error, and AURC better than the final-step-only score.
- **Partial:** up to 4 points below the frozen 4B on the assessment half (44.8–48.8% today). Report the paired 4B accuracy gap, abstention results and measured compute. A parity claim requires a prespecified non-inferiority margin and a paired interval that clears it.
- **Failure:** more than 4 points below the frozen 4B (under 44.8% today). The non-formal claim becomes "a constructive graph helps a 0.8B by 14–18 points over its frozen self" and the paper leans on reliability.

First result (December 3): the uncapped decomposer with U1's reader scores 39.2% (seed 17) and 44.0% (seed 2) on the assessment half, against 42.0% for U1 and 48.8% for the frozen 4B on the same questions (REPORT Section 11.25).

**Result (December 5; REPORT.md 11.34): failure.** Fit-half choices: seed 17's midpoint reader, U1's decomposer, greedy selection (two-candidate selection failed the 2:1 rule on the fit half, 6 repairs against 8 damages; the sampled arm therefore did not run). Assessment half: 41.6% (U1 42.0%; frozen 4B 48.8% at 512 tokens, −7.2, −14.4 to −0.8; 55.2% at 2,048). By the rule above, E1 fails; the paper takes Fallback A (MuSiQue reported as an accuracy gap, with localization and abstention shown on it). E1-d (the whole-question control) still runs and is reported when done.

**E1 verification on CPU (December 5, about 11 am; REPORT.md 11.34).** Recomputed from the saved outputs: no answer score beats the final hop's own probability in this run (final 0.349; hops-only own 0.357, combined 0.372, hops-only cross 0.378; every interval includes zero). Pointing with the pre-defined metric is 68.0% against 63.3% by chance (+4.7, −9.3 to +19.3, n = 25); restricted to reading hops, cross points at 93.3% against 77.2% (+16.1, +6.1 to +26.1, n = 30) here but below chance on U2's MuSiQue half. Criterion 1 is therefore not shown on MuSiQue in development data. **Next:** E7's pipeline arms (2WikiMultiHopQA) are the other non-formal chance before E10; a root-cause pointing metric (earliest wrong hop) should be fixed in E10's freeze receipt before any data are read, if it is to be used.

**Output budget of the bar (December 4; REPORT.md 11.31).** The 48.8% above is the frozen 4B with 512 output tokens, which ran out of room on 140 of the 500 questions. With 2,048 tokens the same model scores 55.2% on the assessment half (+6.4, +3.6 to +9.6; 16 questions gained, none lost) and 53.2% on all 500. Both are reported, each labelled with its budget. The thresholds above stay tied to the 512-token run until it is decided whether to move them; at 2,048 tokens success would need more than 55.2%, and seed 2's 44.0% is 11.2 points short.

E1-c (and E1-e) are adopted only if they repair at least twice as many hops (or decompositions) as they damage.

**Revised E1 evaluation (December 3, afternoon; before any reader or E1-c result).** The queued `e1-cross-dev-1` job still fixes the seed-17 decomposer and reader as primary and seed 2 as peer, which contradicts "Choosing the decomposer" above. It is replaced by an evaluation run in this order, all on the fit half, on the V100 cluster:
1. **Choose the reader.** Each reader seed's midpoint and final weights are scored with U1's decomposer (the existing selection jobs); the best of the two seeds' winners on the fit half is the reader.
2. **Choose the decomposer.** With that reader, score four decomposers on the fit half: U1, E1-b seed 17, E1-b seed 2 and E2-b (its A6000 weights, regenerated on the V100). Keep the best. Its peer for cross-scoring is the other seed of the same kind where one exists (E1-b), otherwise the second-best decomposer, fixed before any assessment read.
3. **Measure candidate recall before tuning any scorer.** For every gold-aligned hop on the fit half, record whether any proposed bridge answer is correct (token F1 ≥ 0.8): the greedy answer, the peer's answer, and each of the K = 4 samples. This bounds what selection can reach. The gold-bridge control is worth 11.8 points, and candidate recall says how much of that a scorer could recover.
4. **Compare three arms with the same chosen pair:** greedy, two-candidate cross-scored selection (threshold 0, no samples), and the sampled fallback (threshold and K fixed on the fit half, with the 2:1 repair rule). Then read all three, U1 and the frozen 4B on the assessment half once.

*Submitted December 3, 1:02 pm PST:* `e1-cross-dev-2` (V100 cluster, two GPUs, 8-hour limit). It starts only after both reader selections succeed, and `e1-cross-dev-1` was cancelled. Script: `experiments/10-unified/analysis/evaluate_e1.py` (`choose`, `frozen`, `arms`, `report`); spec: `experiments/10-unified/specs/e1-cross-dev-2.json`. Before submission, the read prompts that candidate recall rebuilds from the outputs were checked against an earlier run's generation ledger: 635 of 635 matched exactly. The primary arm is the best fit accuracy among the arms that meet the 2:1 repair rule on the fit half.

Note on the halves: 137 of the 250 assessment questions share a single-hop question with the fit half (checked December 3). Fit and assessment are therefore not independent at the single-hop level, which is acceptable for development but is one more reason the confirmation is E10.

**Choosing the decomposer (December 3).** E1-b's two seeds differ by 4.8 points on the same 250 questions (39.2% and 44.0%), and neither beats U1's decomposer (42.0%). E1-b does not replace U1's decomposer by default. The three decomposers (U1, E1-b seed 17, E1-b seed 2) are compared again on the fit half with the selected E1-a reader, and the best one on the fit half is carried forward.

**E2-b as a fourth decomposer candidate (December 3, noon).** E2-b's unified translator also writes MuSiQue's hop lines. With U1's reader on the A6000, it scores 34.4% on the fit half and 44.0% on the assessment half, against 30.4% and 38.8% for U1 on the same GPU. That is the same assessment-half score as E1-b seed 2, and still 4.8 points under the frozen 4B's 48.8% (V100, so across GPU types). It joins the fit-half comparison above with the selected E1-a reader. Because the comparison must stay on one GPU type, E2-b's decompositions are regenerated on the V100 cluster for it.

**Power.** A 250-question paired comparison has a 95% interval of about ±5 points: the per-question standard deviation of the difference was 0.55 in E1-b against the frozen 4B. Even a true 3-point win over the 4B can have an interval that touches zero. E1 on dev is therefore a screen; the confirmation is E10, sized as described there.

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
- If nothing reaches 82%, report the transfer loss and how much the held-out wordings contribute to it.

**Decision after E2-b (December 3).** The single shared adapter will not be tuned further for MathGAP. Both levers on it are ruled out:
- **More data:** restoring the 814 capped MathGAP examples changed nothing (46.8% against 46.8%, `u1-mathgap-uncapped-1`).
- **More capacity and training:** rank 32 on attention and MLP, two epochs, scored 47.2% at checkpoint 5,000, 7.8 points below U1 on the same GPU type (−9.9 to −5.9).

More training on the shared mixture goes with worse held-out wordings:
- U1 checkpoint 3,000: 54.8% (V100), 55.0% (A6000);
- U1 final weights: 46.7% (V100);
- E2-b checkpoints 2,500 and 5,000: 46.7% and 47.2% (A6000).

The template wording stays at 100% throughout; the loss is all in F1 and F2. An early hypothesis was that heavier multi-task adaptation overwrites the base model's pretrained reading of held-out phrasing. The wording audit below argues against it: the untuned 0.8B reads "to match" correctly only 31% of the time with 8 worked examples (T1a probe), so there was little prior to overwrite.

**Revision after E2-b's final results and the wording audit (December 3, noon; REPORT.md Section 11.25).** Written before any of the runs below.

*What the same-GPU results show* (E2-b final weights, one seed, selected by macro accuracy on the same dev panels):
- Against U1: CLUTRR +15.7 points, MedCalc +9.5, ProofWriter +1.7, MuSiQue +4.6, MathGAP −8.8.
- Against the task-specific translators: CLUTRR +16.3, MedCalc +7.3, ProofWriter −0.8 (tied), MathGAP −37.3. MuSiQue has no task-specific translator to compare with.

So E2-b beats the task-specific translators on two tasks, ties on one, and loses badly on MathGAP. That weakens, but does not remove, the case that unification costs accuracy.

*Where the MathGAP loss comes from:* one held-out wording, "X would need N more to match Y" (X has fewer).
- E2-b reads it correctly 7% of the time, against 32% for U1 and 89% for the task-specific translator.
- 220 of E2-b's 250 wrong F1 passages have no other error on the path.
- Wordings seen in training are 100% correct, as are the held-out "surplus" and "total".
- In the translator mixture, none of the 1,613 training clauses containing "more" translates to "fewer". That is checked; that this is why the wording fails is the hypothesis.

*Revised order:*
1. **E2-b becomes the candidate recipe for the unified translator** (rank 32, attention + MLP, two epochs, task-balanced). It is not adopted until a second seed confirms the CLUTRR and MedCalc gains: two U1 retrains already differed by 7.3 points on CLUTRR.
2. **E2-b seed 2** (same recipe and mixture, same A6000 type, same evaluation). It measures seed variance on all five tasks and on "to match", and gives E2-b the second seed that two-seed cross-scoring needs.
3. **E2-d, polarity counterexamples (new arm; replaces E2-a as the main MathGAP test).**
   - *The concern:* a training wording chosen after seeing "to match" fail is itself a dev-informed fix. And a counterexample that paraphrases "would need N more to match" ("needs N more to catch up with") is close to leaking the held-out wording.
   - *The design is therefore leave-frame-out:*
     - Six new comparison frames in which a deficit word ("more", "extra", "another") goes with the subject having *fewer*, each in a different syntactic frame (for example "It would take N more for X to reach Y", "With N more, X would have as many as Y", "X still needs N more before X equals Y"). The six frames are written into `fuzzy.py` before any training.
     - Three frames, fixed by a hash of their names, are added to training. The other three, plus "to match", stay held out.
     - Training replaces about 5% of MathGAP's training sentences (about 400) with the three training frames. The mixture size, recipe, seed 17 and GPU type match E2-b.
     - The "short of" question edit (one trained question frame, "How many … behind Y is X?") is a **separate arm, E2-d-q**, so the polarity counterexamples are tested on their own. It runs only if E2-d's readout calls for it, with the same budget.
   - *Read-out on dev:* the **primary readout is sentence accuracy on the three held-out new frames** (unseen syntactic frames), then "to match", every other wording, MathGAP F0/F1/F2, and the other four tasks against E2-b with paired intervals. The budget matches E2-b exactly: the same mixture size (400 sentences replaced, not added), recipe, seed, updates and GPU type.
   - *Success, set now:* "to match" and the held-out new frames each at 80% or more, and no other task more than 2 points below E2-b. A recovery limited to "to match" while the held-out new frames stay low counts as a near-paraphrase effect, not generalisation.
   - *A confirmed claim needs fresh panels:* "to match" passages generated with new seeds and names, scored once.
   - *As fixed before training (December 3, about 12:40 pm):*
     - The frames live in `src/slm_decomposition/polarity.py`, not `fuzzy.py`, so every existing rendering stays byte-identical.
     - The hash split (salt `e2d-polarity-v1`) trains "needs another N to equal" (`another_to_equal`), "With N more, X would have as many as Y" (`with_more`) and "If X were given N more, X and Y would be even" (`if_given`).
     - It holds out "It would take N more for X to reach Y" (`take_for`), "X must collect N more before catching up with Y" (`collect_before`) and "Only with N extra would X tie with Y" (`only_with_extra`).
     - The split put the frame closest to "to match" into training. A recovery on "to match" alone is therefore weak evidence; the three held-out frames carry the generalisation test, as the rule above already says.
     - Training rewords 400 single-comparison "fewer" sentences (134/133/133 across the three frames; later prompts of the same passage see the new sentence in their context) Targets are unchanged. (The first launch also reworded 47 questions; it was stopped about 9 minutes into training and relaunched at 12:51 pm without them, so E2-d tests one change.) The build checks that no held-out phrase reaches any MathGAP prompt.
     - The held-out-frame panels are copies of the six F1/F2 dev panels with all 1,220 "to match" clauses reworded into the held-out frames (rotating by hash), gold unchanged (`runs/local/future-e2d/panels`). The selected E2-d weights, E2-b seed 17, U1 and the task-specific translator are all scored on them on the same GPU.
   - *Runs* (A6000, GPU 0, one after the other):
     - `e2-polarity-s17-1` first, then `e2-capacity-s2-1`;
     - specs from `experiments/10-unified/specs/make_e2_followup_specs.py`;
     - the same-GPU controls in `e2-capacity-eval-1` stay on the server until both finish.
4. **E2-a becomes a diagnostic ablation only.** Its code table maps the held-out phrase "to match" to a sign. A gain there shows what moving the sign into code buys, but it is a hand-written rule for a known wording, not generalisation, and is never presented as the MathGAP fix.
5. **E2-c (per-task adapters) is the fallback** if E2-d fails its rule.

The scientific claim, if E2-d succeeds, would be: more capacity in one multi-task adapter brings large in-distribution transfer and also strengthens a word-level shortcut on a wording whose surface word contradicts its meaning. A few polarity counterexamples, not a hand-coded rule, remove it on frames never trained on. Until then, this is a hypothesis.

**Second seed depends on E2-d (decided December 4, 1:38 am, after review).** `e2-capacity-s2-1` was taken off the A6000 queue before it started; it stays uploaded. When E2-d finishes:
- **If E2-d meets its bar** ("to match" and each held-out frame at 80% or more, and no other task more than 2 points below E2-b), run `e2-polarity-s2-1`, E2-d's recipe with seed 2. That is the peer E10's two-seed cross-scoring needs. The spec differs from seed 17 only in name and seed.
- **Otherwise** run `e2-capacity-s2-1` to check E2-b's CLUTRR and MedCalc gains and give it a peer, and move to E2-c (per-task adapters).
- One GPU (A6000 GPU 0), as approved.

**E2-d result (December 4, 3:26 am; REPORT 11.28; one seed, dev).**
- **Held-out frames:** 99.5% / 98.2% / 97.5% (`take_for` / `collect_before` / `only_with_extra`; E2-b 1.2% / 5.8% / 2.3%). "To match": 99.8% (E2-b 7.2%).
- **MathGAP:** 94.6% (E2-b 46.3%, task-specific 83.5%).
- **Against E2-b:** CLUTRR +1.3, ProofWriter −0.4, MedCalc −0.4, MuSiQue **−2.2** (−4.8 to +0.4).
- **The bar:** met on "to match" and every held-out frame, but **missed on MuSiQue by one question** (the limit was 2 points). By the rule as written, that is a fail.
- **Decision (user, 8:35 am):** run both second seeds on GPU 0. `e2-polarity-s2-1` first (started about 8:35 am, about 14.5 h), then `e2-capacity-s2-1` (queued, about 13 h). The deviation is recorded.
  - If seed 2 of E2-d repeats the MuSiQue drop beyond 2 points, E2-d's recipe needs a MuSiQue-preserving change (for example, keep the 400 replacements but rebalance hops) or falls back to E2-c.
  - If it does not, E2-d is the candidate recipe for E10, with seed 2 as its peer.
- **Fresh "to match" and held-out-frame panels** are still needed before any claim.

**E2-d seed 2 result (December 4, 10:26 pm; REPORT 11.32; dev).**
- **The wording fix repeats:** "to match" 99.8%; held-out frames 98.4% / 98.7% / 95.0%.
- **The MuSiQue drop repeats too:** −2.8 against E2-b seed 17 (−5.8 to 0.0); averaged over both seeds −2.5 (−5.0 to −0.3). Past the 2-point limit again, so the branch above applies: E2-d's recipe needs a MuSiQue-preserving change, or the plan falls back to E2-c. **Decision (user, 11:30 pm December 4): wait for E2-b's seed 2 before choosing; nothing is launched until then.**
- **MathGAP 88.8%** (seed 17 94.6%). The 5.8-point gap is not polarity: "lacks" 91.6%, pronouns 93.7% and more F2 graph errors (42 against 31). Seed 2's checkpoint 5,000 read F1 at 99.4%; the final weights won selection by 0.08 macro points.
- **Before deciding:** E2-b's seed 2 (`e2-capacity-s2-1`, running, about 11:30 am December 5) shows whether E2-b's own MuSiQue score moves by a similar amount between seeds. If E2-b seed 2 is also near 36–37%, the "drop" is seed variation in the baseline, not a cost of the counterexamples.
- **Candidate MuSiQue-preserving change, if needed:** E2-d only rewords 400 MathGAP sentences, so the number of MuSiQue examples is unchanged and the drop is not a smaller hop share. The change named above, keeping the 400 rewordings and giving hops more weight, is a guess at a remedy, not a fix for a known cause; it would need the same bar and two seeds. E2-c (per-task adapters) avoids the interaction altogether.

**E2-b seed 2 (December 5, about 9:30 am; REPORT 11.33; dev).** MuSiQue 36.0% (seed 17: 39.2%). Seed for seed, E2-d is +0.4 on MuSiQue (−2.2 to +2.8) and −3.5 on MedCalc (−6.0 to −1.1); averaged over two seeds each, every other task is within 2 points (MuSiQue −0.9, −2.7 to +0.8; MedCalc −1.9, −3.6 to −0.3; CLUTRR +0.5; ProofWriter +0.4). Each E2-d seed misses the one-seed rule against its matching E2-b seed on one task, a different task each time, within E2-b's own seed-to-seed spread (MuSiQue 3.2 points). E2-b seed 2 still reads "to match" only 37.5% right. **Decision (user, December 5, about 9:55 am): the two-seed reading applies.** E2-d passes its rule (every other task within 2 points over two seeds each) and is the translator recipe for E10, with seeds 17 and 2 as peers; E2-c is not run. This reading was chosen after seeing both seeds, which the paper states. The cost to carry forward is MedCalc, −1.9 points against E2-b over two seeds (−3.6 to −0.3).

## E3. Standard uncertainty baselines

**Question.** Does our check (code plus two-seed cross-scoring) beat the uncertainty methods reviewers know, on the same outputs?

**Arms.** Every signal scores the same final answers of the selected pipeline (and, where defined, of the frozen 4B):

| Signal | Definition |
|---|---|
| MSP / final-token probability | Probability of the final answer under the model that produced it |
| Self-consistency | K = 8 sampled whole runs. For fixed-answer comparisons, confidence is the fraction supporting the original answer. A modal-answer system has its own base accuracy. |
| Semantic entropy | MuSiQue only: cluster sampled answers by bidirectional entailment, entropy over clusters |
| P(True) | The same 0.8B, asked whether the proposed answer is correct (a self-review variant, included because reviewers expect it) |
| Verbalized confidence | Frozen 4B states a 0–100 confidence (the 0.8B cannot do this reliably; report if attempted) |
| Ours: code checks + two-seed cross-scoring | As in U2 |
| Ours: + own probability | As in U1 |

**Steps.**
1. Generate the samples K = 8 once per task, and cache them.
2. Compute every signal, then compare risk–coverage (AURC; coverage and error at 5%, 10% and 20% target error, calibrated on 60% of dev groups and read out on the rest), AUROC, calibration (ECE) and cost per item.

**Goal** (as written before the pilot).
- Our check has lower AURC than every standard baseline on at least four of five tasks, at lower or comparable cost.
- Where a standard baseline wins (most likely self-consistency on MuSiQue), report it and say why.

**Pilot result and revised claim (December 3; REPORT Section 11.25).** The pre-set goal is not met. Cross-scoring wins on MathGAP (−0.057, −0.080 to −0.032). On the other four tasks the intervals include zero, so those comparisons are **inconclusive**, not ties. The claim the paper makes instead:
1. **A MathGAP win and inconclusive comparisons elsewhere, at a fraction of the added compute.** Two-seed cross-scoring needs 5–15 times less added batch time than 8-sample self-consistency. That counts both of its teacher-forced scoring passes (producing model and peer) and is time for the check, not end-to-end. It also scores each sentence and step, so it can point at the error; whole-run self-consistency cannot. "Parity" is claimed only if E10's pre-specified non-inferiority test supports it.
2. **A third independent result that 0.8B self-review fails.** P(True) has the worst AURC on every task, and its answer-level AUROC is below 0.5 on three tasks (MathGAP 0.36, CLUTRR 0.38, MedCalc 0.45; ProofWriter 0.52, MuSiQue 0.64). This lines up with the step self-review R (near random, SBD2) and with the teammate's trained 3-way judge, which accepted all 207 valid claims, including all 7 wrong ones.
3. **Own, cross and combined are always reported side by side.** No signal wins everywhere:
   - MathGAP: own 0.198 beats cross 0.219 (+0.021, +0.012 to +0.031). One reading, still a hypothesis: two seeds of the same weak unified adapter share their held-out-wording errors. Re-check once MathGAP uses E2-a or E2-c.
   - MuSiQue: cross 0.456 and combined 0.437 beat own 0.499 (combined − own −0.061, −0.098 to −0.021). Combined's lead over the final step (0.454) is not significant (−0.017, −0.079 to +0.049).
   - Elsewhere, cross and combined are the same score and within noise of own.

The full E3 still adds semantic entropy (MuSiQue), verbalized confidence for the frozen 4B, and the same signals on the selected E1/E2 pipelines. The paired intervals come from `experiments/10-unified/analysis/e3_intervals.py`.

**Two measurement issues found on December 3 (fix before the full E3 and E10).**
- **"Final step" is not a final-step score on four tasks.** In the hybrid pipeline code produces the answer, so `ranked_score(…, "final")` in `unified_eval.py` falls back to the last translated line's probability. In U2 that is what it reads on every MathGAP, CLUTRR and MedCalc item and every scored ProofWriter item. Only MuSiQue (498 of 500) uses a real final step.
  - So CLUTRR's tie (0.084 against cross 0.089) is a tie with the last translated line, usually the query, not with an answer probability.
  - The baseline is relabelled "last-line probability" for those four tasks. "Final-step probability" is kept for MuSiQue and for the frozen and whole-question arms, where it is the answer's own probability.
  - The paper does not claim that the pipeline's signals beat final-step probability on every task. They beat it clearly only on MathGAP and MedCalc.
- **Half of ProofWriter carries no pipeline signal** (corrected the same afternoon).
  - What they are: all 1,998 unscored items are a code-produced "Unknown" with only a code step on the path (no translated line or learned step), and they hold 107 of the 137 errors. The pipeline's signals rank them last as one block. Self-consistency and P(True) do score all of them; an earlier version of this note said no method did.
  - On the assessment half: cross-scoring's AURC is 0.0017 against self-consistency's 0.0057 on the 844 scored items. On the 768 "Unknown" answers self-consistency gets 0.0125, against 0.0378 for random order. So self-consistency's overall lead (0.0090 against 0.0125) comes from the "Unknown" answers.
  - Fix before the full E3: give code-only "Unknown" answers a defined score (note: ProofWriter `case["units"]` has only theory sentences, no translated query unit). Dev check on U2 + E3 pilot (`experiments/10-unified/analysis/e3_proofwriter_unknown_fix.py`, results in `experiments/10-unified/results/e3_proofwriter_unknown_fix.json`; no `PROTOCOL_FILES` edited while wave 1 runs):
    - **All theory sentences** (exact dependency set of an open-world fixpoint with no proof; 1-line change in `unified_eval.py`: if `task == "rules"` and `not used`, set `used = set(range(len(case["units"])))`): assessment AURC drops from 0.0125 to **0.0050** (vs self-consistency 0.0090, diff −0.0040, CI −0.0113 to +0.0018; significantly beats `own` 0.0136 and `final` 0.0212); on the 768 previously unscored "Unknown" items, cross-scoring gets **0.0119** vs self-consistency 0.0125; pointing rises from 16/45 to **45/45** eligible (**84.4%** hit vs 13.4% chance); coverage at 5% target risk rises from 44.1% to **90.9%** (1.64% empirical error).
    - **Queried-entity + rule sentences** is similar (assessment AURC **0.0048**, pointing 84.4%), while all-theory needs no source-text regex. Both beat rules-only (0.0084, pointing 64.4%).
    - **Caveats from review (reproduced exactly, December 3):**
      - *Coverage:* self-consistency still answers more at every target. At 1%, 2% and 5% target error it covers 93.5%, 96.0% and 100% (errors 0.86%, 1.03%, 2.79%). All-theory cross-scoring covers 58.7%, 83.1% and 90.9% (errors 0.21%, 0.82%, 1.64%). So the fix gives lower ranking error, but fit-half cutoffs for cross-scoring are conservative, and "lifts coverage" is only true against the old pipeline score.
      - *"Final":* under the fallback, "final" becomes the last theory sentence's probability for "Unknown" answers, an arbitrary line, which is why it gets worse (0.0129 to 0.0212). The "beats final" interval compares against that degraded score. Compare with the baseline's final-line score, or drop "final" for ProofWriter.
      - *Choice of rule:* all-theory was recommended after the assessment half was seen. On the fit half, queried-entity + rules is slightly better (0.0100 against 0.0104). All-theory is preferred on a priori grounds (no source-text heuristics), and this is recorded as a choice made on development data. The rule is fixed now, before the full E3 and E10, which test it.
      - *Side effects of the patch:* marking every theory line as on the path for "Unknown" answers also changes the online gate (any weak line can now stop such an answer) and E6's off-path counts (these answers have no off-path lines). Both are reported with the patch.
    - Apply the chosen rule in `unified_eval.py` (and `unified_metrics.py` if rescoring old outputs) before launching the full E3 and E10. Wait until the wave-1 jobs that hash `PROTOCOL_FILES` have finished.
  - Always report ProofWriter over the full denominator, with a separate breakdown for scored and "Unknown" answers.
- **MuSiQue's combined-against-final comparison** is re-run on E10's larger split, after E1 and E2 settle the pipeline. On 200 assessment items its −0.017 lead is not significant.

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

**B3 result (December 4, dev; REPORT.md 11.27).** The whole-question 0.8B fine-tunes with U1's update budget score MathGAP 26.0%, CLUTRR 63.3%, ProofWriter 89.2% and MedCalc 15.7%. The pipeline beats them on MathGAP (+28.8 points), ProofWriter (+7.3) and MedCalc (+55.7). On CLUTRR the lead is +4.0, with an interval from 0.0 to 8.1, so it is not clearly met. The B3 MathGAP model mostly answers "0". The pipeline ranks its answers far better (answer AUROC 0.86–0.96 against 0.50–0.70 on MathGAP, CLUTRR and MedCalc) at 7–28 times the batch time per item. One seed; a reasoning-first tuned arm would be a stronger CLUTRR bar.

**Same GPU (A6000, December 4).** B3 scored on the A6000 reproduces its V100 accuracy to within 1.1 points. Against B3 on that GPU, E2-b leads by +19.2 (MathGAP), +20.2 (CLUTRR, 16.3 to 24.0), +8.7 (ProofWriter) and +64.6 (MedCalc) points, against +27.9, +4.6, +7.0 and +55.1 for U1. E2-b is one seed selected on these panels, so this awaits E2's second seed.

**B5 result (December 4, dev; REPORT.md 11.29).** B5 is U1's own translator and code solvers with one parse retry and no learned fallback; all four tasks ran on the V100 cluster, as U1's comparison run did. B5 scores MathGAP 54.8%, CLUTRR 65.2%, ProofWriter 93.6% and MedCalc 70.6%. U1 leads by 0.0, +2.1 (1.2 to 3.1), +3.0 (1.2 to 5.1) and +0.7 (0.2 to 1.5) points, and B5 is never right where U1 is wrong. The goal "beats B5 everywhere it applies" is met on three tasks and tied on MathGAP, where the answers are identical. Two limits on the comparison: B5 shares U1's translator rather than training its own, and it retries once instead of refining repeatedly. A Logic-LM++-style arm with a 4B translator and multi-round refinement is not run.

**B5 reread (December 4, 8 pm; REPORT.md 11.31).** B5 does not isolate the learned fallback. It also rejects a whole translation when any line still fails the parser, while U1 answers whenever the lines on its answer path parse. Only 5 of the 144 items U1 alone gets right have a learned step on U1's answer path (4 MedCalc, 1 CLUTRR). The rest U1 answered by code: all 121 on ProofWriter, where the malformed line lies off U1's answer path, and 18 on CLUTRR. To isolate the fallback, a B5 variant should drop only malformed lines that are off the answer path. B5's abstention is also a selective rule: at matched coverage on the assessment half, U2's scores beat it clearly only on CLUTRR (5.6% against 9.9% error at 70% coverage, because U2 answers fewer questions) and on ProofWriter up to the 44% coverage they reach. On MathGAP the cross-score is worse than the weakest-line own score (17.7% against 15.6% at 50%), and on MedCalc all are within 1 point. **Next test:** own scoring, cross-scoring and formal abstention compared at matched coverage on the final 0.8B pipeline, with paired intervals.

**B1 at 2,048 tokens and B4 over B3 (December 4, dev; REPORT.md 11.30).** With 2,048 output tokens, the frozen 0.8B scores 0.2% (direct) and 0.6% (reasoning first) on MathGAP, still cut off on 736 and 796 of 960 passages. On ProofWriter it scores 53.9% and 48.6%, 9.3 and 15.2 points above its 512-token runs. Table A's frozen 0.8B rows use these on MathGAP and ProofWriter, and the 512-token runs elsewhere. B4's first run was over B3's formal answers. B3 answers directly, so every claim graph is the answer alone, and the gate ranks those answers worse than B3's own probability on every task (AUROC 0.51, 0.58, 0.64 and 0.41, against 0.63, 0.70, 0.84 and 0.50). The planned B4 comparison, over the frozen 4B's reasoning and B3's MuSiQue answers, is still queued.

**B4 over B2 (December 5, 1:34 am; REPORT.md 11.34).** The post-hoc claim gate over the frozen 4B's 2,048-token reasoning ranks answers near chance (AUROC 0.48–0.58) and below the 4B's own answer probability on every task (0.55–0.65); the pipeline's own scores reach 0.62–0.92 on its answers. B4 over the 8,192-token texts would be the cleaner test, once that rerun is merged.

**B2 at 8,192 tokens (rerun of the 1,337 cut-off questions).** Resplit on December 5 at about 12:50 am into 14 one-GPU jobs (`e4-frozen-4b-8k-1..14`, about 98 questions each, 2-hour limits, saved every 16 questions) on the pre-emptible partition, because the per-user limit on the regular partition was reached and the two 8-hour halves had not been placed by the scheduler. A pre-empted or timed-out job resumes from its saved chunks. By 1 pm on December 5 only 224 of the 1,367 questions were saved (frequent pre-emption; a chunk of 16 takes about 25–55 minutes, and an interrupted chunk is lost), so the jobs were resubmitted at about 1:20 pm saving every 8 questions. Saved answers carry over unchanged; chunk size only changes which questions share a batch (padding), which the 30 finished controls check at the splice.

**B2, the frozen 4B at 2,048 tokens (December 4, dev; REPORT.md 11.31).** Reasoning first on all five V100 panels: MathGAP 25.9%, CLUTRR 30.8%, ProofWriter 70.9%, MedCalc 60.6%, MuSiQue 53.2%. U1 leads on the four formal tasks by 28.9, 36.6, 25.7 and 10.8 points (every interval excludes zero) and trails on MuSiQue by 18.6. The 4B is still cut off on 67% of MathGAP and 42% of CLUTRR items, so those two rows are lower bounds; Table A should say so. B4 over these reasoning texts is running.

**B3-CoT: the same 0.8B fine-tuned to reason in text before answering (approved by the user and launched December 4, about 11:40 pm; launch notes at the end of this entry).**

*Why.* B3 was trained to answer directly ("Answer: X"). A reviewer can fairly say the pipeline's lead over B3 compares structure plus code against a model that was never shown how to reason. B3-CoT trains the same 0.8B on gold step-by-step reasoning written as plain text, with B3's source problems and update budget. It answers the question the paper has to answer: does the translate-then-execute structure beat a 0.8B *trained to reason*, or only one trained to guess?

*Arms.* One LoRA adapter per formal task, seed 17, with B3's configuration (rank 16, attention projections, learning rate 6e-5, accumulation 8) and B3's source parents and planned updates: MathGAP 1,966, CLUTRR 1,285, ProofWriter 1,985, MedCalc 654. The only change from B3 is the target. A second seed (2) runs only for tasks where the first seed lands within 5 points of U1. MuSiQue is not in the first launch (E1-d is its whole-question control); a MuSiQue arm would use the gold decomposition with hop answers and is decided after this result.

*Targets (all from gold data; nothing from model outputs).* Each target is the reasoning followed by `Answer: <gold>`:
- **MathGAP:** for each person in the question, the chain in `reference.children` from the root holder, one sentence per step: the step's normalized gold statement (`reference.sentences[i].gold`), then "so X has V" with the gold value; then the final comparison ("Isabella has 16 and Joshua has 12, so Isabella has 4 more"). Distractor sentences are not mentioned.
- **CLUTRR:** the edges on the path from the query's first person to the second (`reference.chunks[].edges`), each stated as "B is A's W", and after each one the composed relation so far, using the same composition table the code solver uses (`clutrr.compose`); then the answer word.
- **ProofWriter:** the normalized theory (`reference.gold`) is closed with `proofwriter.closure`, recording which rule and facts derived each new fact. For a True or False answer, the target lists the minimal derivation of the queried fact (facts used, each rule applied, the fact it yields); for Unknown, it states that no fact or rule yields the queried fact. One example per question, as in B3.
- **MedCalc:** the dataset's own gold explanation (`reference.explanation`, from MedCalc-Bench), which already walks through the formula with the patient's values.

The build refuses to write a task's data unless the answer parsed from every target equals the gold answer, and reports target token lengths. If any target exceeds the sequence limit (4,096; MedCalc 8,192), the build stops rather than truncating.

*Evaluation.* The same V100 development panels as U1 and B3 (`u1-v100-eval-1/out/panels`), greedy, the reasoning-first prompt of the frozen runs. Output limit: 2,048 tokens, raised to 1.5 times the longest training target if that is larger, so that a trained model is not cut off where its own training targets would fit. Cut-off answers count as wrong and are reported separately.

*Readout, fixed before the run.* Per task: accuracy with group-bootstrap 95% intervals; U1 − B3-CoT and B3-CoT − B3, paired; cut-offs; output tokens and batch time per item; and answer AUROC and AURC of the final-answer probability, against U1's own and cross scores on the assessment half.
- Where U1 − B3-CoT has a lower bound above 0, the paper may say the structure beats reasoning-trained fine-tuning on that task.
- Where the interval includes 0, the paper says training to reason closes the gap there, and the structure's claim on that task rests on localization and ranking, not accuracy.
- Where B3-CoT is ahead, that goes in the paper as a result.
- Development data, one seed. The adapter after the planned updates is used, with no checkpoint selection.

*Cost and placement.* V100 cluster, like U1 and B3. B3 trained in 0.85–1.46 h per task; reasoning targets are about 2–4 times longer, so training is estimated at 2–5 h per task. Evaluation of a model that has learned to stop should take less than the frozen 0.8B at 2,048 tokens (about 5 h for the longest third of MathGAP and ProofWriter). Estimated total: 25–40 GPU-hours, as four runs (train, then evaluation in three shards). Time limits are set from the build's measured target lengths plus about 20% when the specs are written.

*Code.* Extend `experiments/10-unified/analysis/e4_whole_sft.py` with a `--targets cot` build (the four renderers above) and a reasoning-first `eval`, plus tests that every rendered target re-derives its gold answer.

*Launch notes (December 4–5).*
- **Built** with `e4_whole_sft.py build --targets cot --tokenizer` into `runs/local/future-e4-cot`; every rendered answer equals the gold answer on all four tasks, and the direct build still reproduces B3's data byte for byte. Target lengths (tokens, max / mean): MathGAP 331 / 200, CLUTRR 67 / 47, ProofWriter 202 / 50, MedCalc 2,430 / 421. Tests: `tests/test_b3_cot.py`. MedCalc-Bench's own explanations contain occasional typos (for example a BUN value written where glucose belongs, with the right result); they are used as published.
- **Output limits:** CLUTRR and ProofWriter 2,048; MedCalc 3,645 (1.5 times its longest target); MathGAP 4,096 instead of 2,048, because development passages run to 32 steps while training chains are at most 331 tokens long.
- **V100 cluster (the matched comparison):** training runs (`e4-b3cot-{task}-s17-1`, checkpoint saved at the midpoint; limits 1:35 to 2:10 h, scaled from B3's training times by example length; MathGAP as two segments, `e4-b3cot-quantity-s17-seg1` and `-seg2`, of about 2 h each, because the scheduler placed one 4-hour job a day later), each followed by three evaluation shards (`e4-b3cot-{task}-eval-{1,2,3}`, every third question, 40 to 90 min limits) that start when their training job succeeds. Shards are merged locally with `e4_whole_sft.py merge`; each shard alone is a representative third of the panel, so the first one to finish is an early estimate.
- **A6000 GPU 1 (early read, until about 7 am December 5, approved by the user):** `e4-b3cot-a6000-1` trains and scores each task in turn (CLUTRR, MedCalc, ProofWriter, MathGAP) on the A6000 panels, compared with the A6000 U1, B3 and E2-d results. It is stopped automatically at 6:55 am if still running. Its adapters are A6000-trained, so it is a replicate, not the matched V100 result.
- **Changes after launch (December 5, 12:20–1:00 am).** MathGAP's single 4-hour training job was replaced by two 2-hour segments, because the scheduler had not placed it. The ProofWriter and MathGAP evaluation shards were resubmitted with 1:10 and 2:15 h limits (from 1:00 and 1:30), after the A6000 took 41 minutes to score CLUTRR's 900 questions; at the V100's measured 2.2 times slower speed, the old limits would have been too short. CLUTRR's V100 training finished in 60 minutes (11:41 pm to 12:41 am).
- **Result, matched V100 (December 5, all four tasks; REPORT 11.33):** MathGAP 4.3%, CLUTRR 56.3%, ProofWriter 86.7%, MedCalc 21.9%. U1 − B3-CoT: +50.5, +11.0, +9.8, +49.5, every interval above zero, so by the pre-set reading the paper may say the structure beats reasoning-trained fine-tuning on all four formal tasks (dev, one seed). Against B3 (direct): −21.8, −7.0, −2.5, +6.2. No second seed is needed: no task is within 5 points of U1. On MathGAP 166 of 268 cut-off answers are repeating loops.
- **A6000 replica, three tasks (December 5; REPORT 11.33):** CLUTRR 56.2%, MedCalc 22.3%, ProofWriter 86.5%; U1 leads by 11.3, 48.5 and 9.6 points; against B3 (direct) −6.8, +6.6 and −2.6. MedCalc had 111 answers at the 3,645-token limit. Stopped at 9:39 am during MathGAP scoring (640 of 960), past the 7 am window, because the Mac slept and paused the scheduled stop; resumable.
- **First interim result (A6000 replica, CLUTRR, dev):** B3-CoT 56.2%, below B3 (63.0%; B3 − B3-CoT +6.8, +3.1 to +10.7), U1 (67.6%; +11.3, +7.2 to +15.4) and E2-d (84.6%). 32 of 900 answers ran to the 2,048-token limit. B3-CoT's training stories have 2–3 relations while the development panel goes further, which is the likely reason; the matched V100 result decides.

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

**Result (December 4, dev; REPORT.md 11.27).** Learn-then-Test on U2's outputs (combined score, one question per independent group, Holm over 153 tests at α = 0.1) certifies thresholds only on CLUTRR (δ = 0.10: 54.2% coverage at 4.1% observed error; δ = 0.20: 69.4% at 5.6%) and MedCalc (δ = 0.20: 45.1% at 0%). It certifies nothing on MathGAP, ProofWriter (only 72 independent theories for calibration) or MuSiQue. **Decision:** the paper says "selective prediction with development-calibrated thresholds" in general. It claims a guarantee only for CLUTRR and MedCalc at the δ values above, and only if E10 confirms them.

**Rerun before the E10 freeze (December 4, after review).** Rerun on CPU after the E2 decision and the ProofWriter all-theory fix, since MathGAP's broken wording and the unscored "Unknown" answers both depress the current result. The number of calibration groups is the binding limit: under Holm over all 153 tests, the first rejection needs at least 143, 70 and 33 accepted groups with zero errors for δ = 0.05, 0.10 and 0.20. MathGAP (96) and ProofWriter (72) therefore cannot certify 5% whatever the translator does. Fixed-sequence testing over cutoffs within each task × target, with Bonferroni over the 15 pairs, lowers this to 98, 48 and 23. Adopt it on development data before the freeze.

## E6. Faithfulness, pointing and early-stopping compute

**Question.** Are the graph's explanations faithful, and does stopping at a failing prefix save compute?

**Readouts** (on the E1/E2 pipeline, dev, then E10):
- **Faithfulness by intervention.** Replace one on-path line with its gold version, or with a corrupted one, and record whether the answer changes. Do the same for off-path lines. On-path changes should move the answer; off-path changes should not (CLUTRR R1: 0 of 23 off-path changes moved the answer).
- **Pointing at the error.** Among wrong answers with a labelled wrong element, how often the weakest element is a wrong one, against chance.
- **One-step oracle repair.** Correct only the weakest element and report the share of wrong answers that become right (CLUTRR fresh set 6: 55%).
- **Early stopping.** Run online prefix stopping against full execution with the same cutoff. Report steps, tokens and seconds saved, and the change in coverage and error. The current pipeline translates and scores every line before it executes the graph (`unified_eval.py`, online gate), so stopping can only save execution. Report measured end-to-end time per item, not only steps avoided, and the agreement on accepted cases (the share of answers accepted by both runs that are identical).

**Goal.** The off-path flip rate is near 0. Pointing is at least 3 times chance on every task with labels. Early stopping saves measurable compute at no loss of coverage at the same error.

**Earliest-error pointing, Stage 1 (December 5, CPU; REPORT.md 11.35).** Pointing at the first element whose score (or the running product of scores) falls below a fit-half threshold finds root errors no better than pointing at the weakest element, on all five tasks; on MuSiQue neither beats chance. Stage 2 (online repair at the first flagged node, which would also give E6 its early-stopping measurement) is not started on pointing grounds; it would need to stand on accuracy, under the 2:1 repair rule. **Early stopping, offline (REPORT.md 11.35):** stopping at the first line or hop below a fit-half cutoff withholds about 90% of wrong answers for about a quarter of right ones on MathGAP and MedCalc (error among kept 4–11%, 37–42% of translations skipped), but on MuSiQue keeps 35–37% error at a balanced cutoff and reaches ~20% only at 11–14% coverage. E6 should measure the time saved on MathGAP and MedCalc with these cutoffs fixed in advance.

## E7. A second non-formal dataset

**Question.** Is the non-formal result specific to MuSiQue?

**Definition.** 2WikiMultiHopQA (preferred: its evidence triples give gold hops), or HotpotQA. Check the licence before download; keep the data in its own folder and read it with isolated Python, as for MuSiQue.

**Steps.**
1. Convert to the hop IR and confirm, as in U0, that the gold IR reproduces the gold answers with gold hop answers supplied.
2. Run the E1 pipeline zero-shot (trained on MuSiQue only). Then fine-tune on the new dataset's training split with the same recipe.
3. Run B1, B2 and the E3 signals.

**Goal.** The trained 0.8B pipeline beats the frozen 0.8B by at least 10 points, and the check ranks answers better than final-token probability. Matching the frozen 4B is a bonus.

**Frozen controls (December 4, dev, local Apple-silicon GPU; REPORT.md 11.27).** On the 500 prepared questions: frozen 0.8B 21.6% exact match directly and 46.4% reasoning first; frozen 4B 67.6% reasoning first. The goal above therefore needs the pipeline at 56.4% or more, and matching the 4B needs 67.6%. The 4B is at 92–93% on comparison questions but only 38–47% on compositional and inference chains, so the pipeline's room is in the chains. Comparisons should be executed in code. The pipeline arms must run on the same platform as these controls, or the controls must be repeated on the V100 (`e7-frozen-dev-1` is queued).

**V100 copy (December 4, 2:54 am; REPORT.md 11.30).** The same three arms on the V100: 21.2%, 44.6% and 66.8%, within 1.8 points of the local GPU (no interval excludes zero). The pipeline arms run on the V100 against these controls, so the goal there is at least 54.6% (44.6% + 10).

**Launch and readout fixed before the run (December 5, about 12:30 pm; user approved launching in small runs).**
- **Comparison hops run in code.** `unified.compare_values` (new) executes the last hop of comparison questions ("same ...?" gives yes/no; earlier/later/older/younger/first/last compares two dates and names the subject), recognised by the trained line format "... The two relevant values in order are #a and #b." With gold decompositions and gold hop answers, it reproduces the gold answer on all 469 dev questions whose gold decomposition passed preparation (`tests/test_e7_compare.py`). MuSiQue graphs are unchanged.
- **Training (U1's MuSiQue budget):** 8,000 decomposition examples (half comparisons) and 8,000 hop reads, hash-chosen from the prepared training split (one read over the 4,096-token limit skipped), U1's configs (rank-16 LoRA, one epoch, 1,000 updates), seeds 17 and 2 (`make_e7_train.py`; runs `e7-{dec,read}-s{17,2}-1`).
- **Evaluation:** the 500 dev questions in two halves by evidence group (254 and 246). Arm *zs*: U1's selected translator and solver, zero-shot, with U2's seed-2 peers. Arm *tr*: the seed-17 E7 decomposer and reader, with the seed-2 ones as peers. Runs `e7-{zs,tr}-{a,b}-1`, V100, the same GPU type as the frozen controls.
- **Readout (fixed now).** Exact match on all 500, by question type, paired with the frozen 0.8B (reasoning first, 44.6%) and 4B (66.8%) from `e7-frozen-dev-1`. *Accuracy goal:* arm *tr* at least 10 points above the frozen 0.8B (54.6%), with the paired interval of the difference above zero. *Ranking:* on U2's group-disjoint 60/40 split, AURC of "combined" (primary), "own", "cross" and hops-only cross against "final", with paired intervals; the goal is "combined" below "final". *Pointing (criterion 1):* the pre-defined metric (weakest path element under "cross", any labelled element, chance as before); criterion 1 holds on E7 in development only if the 95% interval of pointing minus chance lies above zero. Secondary, labelled as such: the early-stop trade-off of REPORT 11.35.
- **Cost:** decomposer about 1 h and reader about 2 h per seed (scaled from B3-CoT's measured time per token); each evaluation half about 15 minutes plus loading. Limits 1:05, 2:15 and 0:40 (no earlier E7 run to measure; generous margin on evaluation).
- **A6000 replica (user, December 5, 11:30 am), while the V100 queue is blocked:** `e7-a6000-1` on GPU 0 runs, in order, the zero-shot arm on all 500 questions, the four trainings, the trained arm, and the three frozen controls (0.8B direct and reasoning first, 4B reasoning first, 512 tokens), so its comparisons stay on one GPU type. Its adapters are A6000-trained; the matched result is the V100 runs. Estimated about 4–5 hours.
- **A6000 result (December 5, 2:30 pm; REPORT 11.36; development).** Accuracy: trained 78.2% (zero-shot 23.2%; frozen 0.8B 22.2% direct, 45.2% reasoning first; frozen 4B 66.6%). *Goal met:* +33.0 over the frozen 0.8B (+28.1 to +37.7); also +11.6 over the 4B (+7.6 to +15.8), from compositional (+16.8) and inference (+24.0) chains; comparisons level (code executes them). Without the 50 questions whose first hop appears in training: 77.6% against 66.4%. *Ranking: goal not met;* combined 0.139 against final 0.080 (+0.059, +0.011 to +0.112); hops-only scores come within the interval of final but do not beat it. *Pointing: criterion 1 holds* in development (cross, assessment half: 63.3% against 45.1%, +18.2, +1.1 to +35.6, n = 30; all 500: +14.7 to +37.8). One code-comparison bug (an operator word inside a subject's name) fixed after the run; rescoring changes one answer (78.4%); the V100 runs use the launched code and get the same rescoring beside them. **Second answering seed (A6000, 3:30 pm; user):** seed 2 answering, seed 17 scoring: 78.2% again (seed 2 − seed 17: 0.0, −2.0 to +2.0); two-seed mean +11.6 over the 4B (+7.7 to +15.6); pointing 62.5% against 45.4% (+1.0 to +34.2), so criterion 1 holds for both seeds; combined again worse than final (+0.050, +0.006 to +0.100). **Next:** the matched V100 runs (queued); E10's 2WikiMultiHopQA held-out panel (Section 11.26 draft) is where criterion 1 would be confirmed.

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

**Dispatch update, December 3.** E9 now includes an independent panel of 128 paired worlds with depths 8, 12, 16, and 24. Each pair changes one signed relation. Gold action and equation executions agree on all 256 questions. The run crosses equation/action and target/preceding-sentence window within each frozen model size. It scores the same parseable claims with two-seed likelihood and a frozen 0.8B three-way judge. The historical 207-claim result is context. Its generator and trained judge are unavailable, and J0–J7 are proposed ablations. [E9 implementation](../experiments/10-unified/analysis/e9_factorial.py)

**Pilot (December 4, 8 items, local GPU; REPORT.md 11.27).** Only the 4B with literal action fields answers (8/8 target, 6/8 window); every equation cell and every 0.8B cell is 0/8. The action prompt has a worked serialization example and the equation prompt has none. **Match the prompts before the full 128-pair run**, or the factorial will measure prompt quality, not representation.

**Prompt matched (December 4, after review).** The pilot's equation failures were format, not sign: the 4B wrote 82 unparseable lines of 136 and 8 wrong ones (stray "None" lines, earlier sentences re-translated). `e9_factorial.py` now gives the equation cells the same worked sentence as the action cells ("Mia would need 12 more mugs to match Charlotte" → "Mia has 12 mugs fewer than Charlotte."), the same "only the line after 'Sentence:'" scope rule and a one-line output instruction. A second pass mirrored the action prompt's scope wording and added "copy a canonical sentence unchanged", because the 4B was answering "None" for sentences already in canonical form. On the pilot, the 4B's equation-target cells went from 0/8 to 6/8 worlds (134 of 136 lines right); the window cells' remaining errors are scope effects, not format. The V100 run was cancelled before it started, and the full run began on A6000 GPU 1 at 1:53 am December 4 (`e9-paired-worlds-a6000-1`). Report it with and without the 4 pilot worlds, on which the prompt was adjusted.

**Result (December 4, 1:53–3:08 am, A6000 GPU 1; REPORT 11.28).** 256 questions, 128 worlds; answer accuracy for the frozen 4B (equation-target / equation-window / action-target / action-window):

| | Equation, target | Equation, window | Action, target | Action, window |
|---|---|---|---|---|
| Frozen 4B | 54.7% | 40.2% | 84.8% | 76.6% |

- **Effects:**
  - action − equation: **+33.2** (+24.8 to +41.8);
  - window − target: −11.3 (−18.2 to −4.5);
  - interaction: +6.3 (−5.9 to +18.4).
- **Without the pilot worlds:** +32.7, −10.1 and +4.8 (−7.7 to +16.9).
- **The goal ("a clear interaction") is not met.** Representation is the large effect, and it grows with depth (depth 24: 90.6% against 37.5%).
- **Frozen 0.8B:** at most 9.8% in any cell.
- **Scorers:**
  - cross-scoring AUROC is 0.977–0.999 on the 4B's claims;
  - the frozen three-way judge rejects about 27% of correct claims, so it is not usable as an all-claims gate.
- **Code:** `experiments/10-unified/analysis/e9_readout.py`, `results/e9_readout.json`.


## E10. Pre-registered held-out test (U3, Gate 4)

**Question.** Do the development results hold on unseen data under a frozen protocol?

**Definition.**
- **Fresh held-out panels for every task**, reserved before any of them is opened:
  - MathGAP new cases in F1/F2;
  - CLUTRR and ProofWriter unseen stories and theories;
  - MedCalc test;
  - MuSiQue groups reserved outside every previously used panel, including both halves of E1's 500 development items (sizing below);
  - E7's dataset if available.
- **MuSiQue size and overlap (checked December 3).** MuSiQue-Ans dev has 2,417 questions, all answerable. 1,917 are outside the 500 used so far. But MuSiQue builds multi-hop questions from shared single-hop questions, and 1,242 of those 1,917 share at least one single-hop question with the 500. Only **675** share none. The training split is fully used by E1, and the test split has no public answers. With the E1-b spread (standard deviation 0.55 per question), the 95% interval on a paired difference is about:
  - ±4.2 points with the 675 clean questions;
  - ±2.5 points with all 1,917.

  **Revised December 3, afternoon (before any of these questions is opened).** The claim is about unseen reasoning components, so the primary split must share none with development. Group structure was checked with the release's single-hop question IDs and supporting paragraphs:
  - Of the 675 questions sharing no single-hop question with the 500, 641 also share no supporting paragraph with them, and 548 also share no answer (MuSiQue's own overlap rule checks answers and supporting paragraphs as well).
  - Questions are not independent within the test either: the 675 form 341 connected groups through shared single-hop questions; the 641 form 322 through shared single-hop questions or paragraphs; all 1,917 form only 490.

  The plan becomes:
  1. **Primary MuSiQue test:** the 641 questions sharing no single-hop question and no supporting paragraph with any development question. Bootstrap by connected group (322 groups).
  2. **Sensitivity:** the 548 that also share no answer.
  3. **Secondary test of new compositions of seen components:** all 1,917, by connected group (475 groups), reported with the overlap.
  4. All 1,917 stay reserved; nothing opens them before the freeze.
  5. **Power is recomputed before any margin is fixed.** Use the within-group correlation of paired differences on development data, resampled the same way. As bounds, ±0.55 × 1.96 / √n gives about ±4.3 points with 641 independent questions and ±6.0 if every group behaved as one question. A 3-point win over the 4B is therefore not detectable with useful power on the primary split. Test 1 is either stated with a larger margin or pooled with E7 as a pre-stated secondary analysis.

  Script: `experiments/10-unified/analysis/e10_musique_overlap.py`, a read-only pass over the release (`musique_ans_v1.0_dev.jsonl`). The split file with its hash is written into the freeze receipt.
- **Frozen beforehand, with SHA-256 hashes:** the pipeline, checkpoints, signals, thresholds, analysis script and data.

**Pre-registered tests** (Holm across the family):
1. Ours beats the frozen 4B on MuSiQue exact match (if E1 succeeded on dev).
2. Ours is non-inferior to the task-specific pipelines on each formal task (margin 2 points).
3. Our check has lower AURC than the answer's own probability (the final step where one exists, the last translated line on code-executed tasks), and is non-inferior to 8-sample self-consistency (margin fixed in the freeze receipt) at lower measured end-to-end compute. Every task is scored over all items, ProofWriter's code-produced "Unknown" answers included. Revised December 3 after the E3 pilot; see E3.
4. Pointing is at least 25 points above chance.
5. Observed error at the gate is at most δ (with E5's guarantee, if adopted).
6. Online early stopping saves compute against full execution at the same cutoff.

**Steps.**
1. Finalize the [freeze receipt](E10_PREREGISTRATION.md) as soon as E1 and E2 establish the selected settings. E8 is independent of the receipt.
2. Run once, on one GPU type.
3. Score with the frozen script.
4. Report every test, including failures.

**Goal.** Tests 2–4 are confirmation targets. The current MathGAP transfer result misses test 2 (E2-d or E2-c must fix it first; E2-a is a diagnostic only). On dev, test 3 holds against the final step on MathGAP and MedCalc, and against self-consistency only in its non-inferiority form (E3 pilot). Test 1 holds if E1 succeeded. Tests 5–6 hold if E5 and E6 support them.

## First development wave

The existing controls support putting E1 and E2 first. The E1 corpus contains 46,613 gold reads and 19,938 answerable questions. Both readers and both decomposers train for two epochs. The whole-question control has 16,640 optimizer updates, matching one reader and one decomposer together. The 250 fit and 250 assessment IDs are fixed by a group hash. Checkpoint, cross-scoring threshold and repair choices use the fit half. The assessment reports the repair-to-damage guardrail independently.

The E2-a screen changes 7,065 MathGAP statement prompts and targets in the original capped mixture. Its conversion table explicitly maps literal phrases including “to match” to signs. This is a test of a hand-specified conversion with learned literal extraction. The E2-b screen combines higher rank, additional MLP projections, two epochs and task-balanced updates. Its effect is measured as a training recipe. Each screen uses its own platform-matched U1 and task-specific controls. E2-c can reuse the four existing single-task translators and needs the selected MuSiQue decomposer for the five-task comparison.

E4 protocol fix (December 3). The first frozen 0.8B direct run allowed 32 output tokens and cut off 5,462 of 6,912 answers, so it is not used. Both 0.8B arms were rerun with 512 tokens, three shards each and saving every 128 questions (`e4-frozen-08b-direct-2`, `e4-frozen-08b-cot-2`). The frozen 4B arm on the old script (`e4-frozen-4b-dev-1`, 9-hour limit) has a checkpointed rerun (`e4-frozen-4b-cot-2`) queued behind it. That rerun starts only if the old job fails or times out. The old script also used 512 tokens for the reasoning-first arm, so either 4B result is comparable with the 0.8B reruns. **Update (December 3, 9:50 pm):** the old 4B job timed out without saving, and the 0.8B reruns at 512 tokens were cut off mid-reasoning on 915–943 of 960 MathGAP passages and 919–1,821 of 4,004 ProofWriter items. The 512-token 4B rerun was therefore cancelled before it started and resubmitted with 2,048 output tokens (`e4-frozen-4b-cot-3a`/`-3b`, three shards each, six in all). For B1 to match, both 0.8B arms were resubmitted at 2,048 tokens on MathGAP and ProofWriter (`e4-frozen-08b-direct-3`, `e4-frozen-08b-cot-3`); the other three tasks keep their 512-token results, where few answers were cut off (MuSiQue 0 and 113 of 500; CLUTRR 7 and 144 of 900; MedCalc 55 and 244 of 548, the last worth re-checking).

The E3 pilot scores eight-sample agreement and whole-answer P(True) on fixed U2 predictions. It carries over U2's group-disjoint calibration and reports the direct cost of the extra samples and scoring passes. The E4 frozen B1/B2 controls can run before the final E1 and E2 models are selected.

The V100 queue now uses shorter limits for the five E3 pilots, the two E1 decomposer training jobs and the E2 action-field screen. E4 runs as independent one-GPU jobs for the two 0.8B arms and the 4B arm, respectively. The comparison runs locally after both sets of outputs are fetched and verified. [E4 split specification](../experiments/10-unified/specs/make_e4_split.py)

E5 will need a risk definition and a calibration procedure that account for complete problem groups and the search over thresholds. Its guarantees apply under the assumptions of that procedure. E6–E8 depend on the prior model or signal choices. The original E9 reproduction requires the teammate’s generator and trained judge. An independent paired-world run can proceed from the documented design. E10 needs a fresh reservation and a frozen evaluation protocol before inference.
