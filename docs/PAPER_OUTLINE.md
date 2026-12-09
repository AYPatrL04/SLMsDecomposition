# Paper outline (ICML, trustworthy ML)

**Names (December 6):** *first version* (formerly U1: shared 0.8B translator, rank 16 on attention), *rank-32 version* (formerly E2-b: rank 32 on attention and MLP), *final version* (formerly E2-d: the rank-32 version trained with 400 reworded MathGAP sentences; the E10 recipe) and *action-field version* (formerly E2-a, a diagnostic). Run folders keep the old codes; see [REPORT.md](REPORT.md#how-this-report-is-organised).

**Date:** December 2, 2026. **Companions:** [FUTURE_EXPERIMENTS.md](FUTURE_EXPERIMENTS.md) (what is still to run), [REPORT.md](REPORT.md) (every result so far), [NEXT_STEP_FEEDBACK_DRAFT.md](NEXT_STEP_FEEDBACK_DRAFT.md) (the merged plan this outline focuses).

Numbers below are from REPORT.md. Each is marked **dev** (development data, used to choose settings) or **pre-reg** (pre-registered test on unseen data).

---

## 1. What each version of the paper must show

**Central question.** When can a reasoning system built from 0.8B models identify the input line or step that caused an error, and when does that signal improve selective answering?

| Evidence | What it supports |
|---|---|
| U0, with gold typed lines and gold MuSiQue hop answers | One intermediate representation and executor reproduce all 6,912 development answers across five joint training tasks. This is a check of format and execution coverage. |
| Final version, two seeds on A6000 development panels | One 0.8B translator trained jointly on the five task families improves on the task-specific translators for MathGAP, CLUTRR, and MedCalc. ProofWriter scores 97.5% and 99.0% versus 98.7%, with a seed-dependent result. The 400 counterexample rewordings generalize across three controlled frames excluded from training. |
| E4 with matched 0.8B controls | First version improves accuracy on all four tasks against B3-CoT. Against the better of direct and CoT SFT on each task, it has paired evidence for MathGAP, ProofWriter, and MedCalc. CLUTRR gains 4.0 points over direct SFT, with a confidence interval reaching zero. |
| E7, scored whole-question traces | Training a 0.8B to write the gold hops yields comparable accuracy and risk–coverage to the pipeline with fewer input tokens. Both methods localize labelled errors above chance on their respective eligible misses. |
| Fresh CLUTRR R1 and MathGAP B1 | Prior pre-registered evidence for localization and selective answering in mixed-size systems. R1 pools 0.8B and 4B translators. B1 uses a 0.8B solver and 2B/4B sentence scorers for HB3 and HB4. |

**What determines the submission claim.** E10 must test localization and selective answering with 0.8B in every learned role. On fresh MathGAP and CLUTRR, report pointing against chance with the full error denominator and paired risk at matched coverage against the strongest 0.8B controls. Test whether score-based selection adds to structural refusal using matching eligibility and retry rules. E10's non-formal endpoints determine whether the scope can extend to reading tasks. Both 4B comparisons and mixed-size routing are secondary. A formal-task paper remains an option if the held-out formal evidence supports the claim.

**Follow-up.** Freeze E10 after the final version uncertainty and calibration readout. Use the specified noninferiority margin to interpret 8-sample self-consistency comparisons and measure end-to-end cost. The historical E3 speedups measure added batch time. E8 tests transfer to a second model family independently.

---

## 2. Topic

**Working title:** *Small Models That Know Where They Are Wrong: Translate-Then-Execute Graphs and Weakest-Element Scoring for Sub-1B Reasoning* (changed December 4 after review: the second seed does not carry the answer-ranking result, so it is not in the title)

**Problem.** Language models under 1B parameters fail at long multi-step reasoning when asked to answer whole questions:
- frozen 0.8B on 16-update MathGAP chains: 1.6%;
- frozen 0.8B on MuSiQue: 16–20% exact match;
- frozen 4B reasoning step by step on CLUTRR: 40.8%.

They also cannot check themselves: a 0.8B reviewing its own step is near random. Yet small models are what runs on local hardware, privately, and cheaply. A trustworthy small system must therefore be accurate, and also say when it is likely wrong and where.

**Thesis.** A 0.8B translator can expose the inputs to a computation as typed lines. Deterministic execution can then use those lines for formal tasks. Token probabilities can flag a likely wrong element in an explicit derivation. The experiments test where that flag provides useful localization or lowers the error among accepted answers.

---

## 3. Contributions

1. **A constructive hybrid graph for sub-1B reasoning.**
   - A trained 0.8B translator writes typed lines in one format for five task families. Code builds the dependency graph before any step is solved and executes the formal steps. A trained 0.8B step solver handles only the steps code cannot express (reading hops).
   - We show where code is required: learned kinship composition costs 30.7 points against code (dev). We also show where a 0.8B solver is enough: it adds at most 0.8% errors of its own on translated MathGAP graphs over three training seeds (dev), and it beats the frozen 2B by 7.9 points (pre-reg).
2. **A small model's check is its token probabilities on typed lines, not a judge.** The producing adapter's own probability, alone or with a second-seed adapter's (cross-scoring), is the check a sub-1B system can rely on:
   - two-seed cross-scoring has higher AUROC than both tested Yes/No verifiers at each evaluated boundary with matched positive and negative labels (MuSiQue reads: cross 0.845, own 0.810, verifiers 0.699 and 0.703, development). Both verifiers have better answer-level AURC on MathGAP, so report boundary discrimination and answer ranking independently;
   - ranking answers by the weakest element beats 8-sample self-consistency on MathGAP (own 0.198, cross 0.219, against 0.275) and is inconclusive on the other four tasks (non-inferiority to be tested in E10), at 5–15 times less added batch time;
   - P(True) is the worst signal on every task.
   - **The second seed is a tested variant, not the contribution** (E3 pilot intervals, `experiments/10-unified/results/e3_pilot_intervals.json`). Cross minus own AURC: MathGAP +0.021 (+0.012 to +0.031, cross worse); CLUTRR, ProofWriter and MedCalc within 0.002 (intervals include zero); MuSiQue −0.043 (−0.083 to −0.002), combined −0.061. At the line level own is higher on MathGAP and ProofWriter, cross on the other three, by at most 0.05. The case for cross-scoring (catching lines the producer is confidently wrong about) is re-tested on the final translator (E3 rerun, after the E2 decision). An earlier pre-registered CLUTRR test found that a second translator's probability improves candidate selection (HX2, +5.6 points), but that second translator was a 4B, not a second 0.8B seed.

   This comes with a controlled set of failures:
   - self-review near random, three times over: step self-review (R), whole-answer P(True) (answer AUROC 0.36–0.45 on three tasks) and the teammate's trained 3-way judge (accepted all 7 wrong claims among 207);
   - learned Yes/No verifiers that lose on real errors, one with AUROC 0.001 on failed rule steps;
   - repair by weaker reviewers damaging 122–183 correct graphs;
   - re-translation gaining at most 1.1 points.
3. **Selective answering with localization.**
   - The gate ranks answers by the weakest translated sentence and the weakest executed step, abstains below a dev-calibrated threshold, and returns the graph with the weakest element highlighted.
   - Historical pre-registered, mixed-size arms: pointing 60% against 14% by chance (CLUTRR) and 40.5% against 3.4% (MathGAP). MathGAP AURC is 0.141 against 0.251 for the final step. All-0.8B confirmation is an E10 endpoint.
   - To add before submission: a coverage guarantee (E5) and faithfulness by intervention. Early stopping is not part of the method: `unified_eval.py` translates and scores every line before executing the graph. Claim compute saved only if E6 implements stopping at a failing prefix and measures it; otherwise leave it out.

The representation × scope factorial (equation against literal action fields, target-only against windowed context) supports the design of Contribution 1. It goes in the analysis section or appendix, not as a fourth contribution, because its panel has 32 items and the 4B is at ceiling (E9 powers it up). **E9 result (Dec 4, dev; REPORT 11.28):** with 128 worlds, frozen 4B action fields beat signed equations by 33.2 points (+24.8 to +41.8), and the window costs 11.3. The interaction is not clear (+6.3, −5.9 to +18.4). Report two main effects, not an interaction, and say it is a frozen producer with prompts.

---

## 4. Novelty against the closest work

| | Logic-LM++ (2024) | VFR-LLM (2026) | GoV (AAAI 2026) | CGRiC (ICML 2026) | Ours |
|---|---|---|---|---|---|
| Model regime | Frontier LLM, prompted | Local 4B, prompted | Large LLM | Large LLM, post hoc | 0.8B, trained with LoRA |
| When the graph is built | Symbolic form before solving | Constraints before solving | Over reasoning blocks | Claim graph over generated outputs | From the translated input, before solving; it decides which steps run |
| Non-formal steps | No | No | Verified only | Verified only | Executed by the 0.8B solver; formal steps by code |
| Check | Self-refinement | Symbolic diagnostics | LLM checks | External verifier, information lift | Code + token probabilities on typed lines (own; second-seed cross-scoring tested); judges and self-review shown to fail |
| Output when unsure | Refined answer | Repair | Feedback | Abstain or local repair | Abstain; the graph with the weakest element |

**What is new, in one sentence each:**
- **Graph built before answering.** B4 measures how the same 0.8B adapters score claims extracted from existing answers. The completed B4 arm used frozen 4B traces and the small adapters as scorers. Published CGRiC uses claim-risk calibration and risk composition.
- **Hybrid execution in one typed format** across formal and reading steps.
- **Per-line confidence under a sub-1B budget.** Compare the producing adapter, a separately trained peer, and the tested 0.8B verifiers on the same labelled events.
- **Explanations measured, not just displayed:** localization, one-step repair and faithfulness by intervention.

Related work beyond the table (to cite): PAL, LINC, SatLM, Faithful CoT, least-to-most and decomposed prompting, self-consistency, process reward models, "LLMs cannot self-correct reasoning yet", "When small models are right for wrong reasons", "All roads lead to Rome" (graph-based confidence), ARCHER, recursive models, and the teammate's 116-paper map in REVISED_PROPOSAL_METHODOLOGY_RESULTS.md.

---

## 5. Methodology summary

| Part | Done by | What it does |
|---|---|---|
| Translate | Trained 0.8B (LoRA) | Each sentence (with up to 3 earlier ones), or each question, becomes typed lines tied to their source sentence: quantity, kinship, property, rule, hop, parameter or none |
| Build the graph | Code | One builder for every task turns the lines into a dependency graph of steps; structural checks (parse, grounding, reachability, shape) |
| Execute | Code for formal steps; trained 0.8B for reading hops | Arithmetic, kinship composition, rule chaining and calculators run in code. A reading hop gets its question (earlier answers substituted) and the ten code-filtered paragraphs |
| Check | Code + token probabilities | Tier 0: code recomputes or validates every formal step. Tiers 1–2: each translated line and each reading hop is scored by the producing adapter's probability, or its geometric mean with a second-seed adapter's (cross-scoring) |
| Gate and explain | Code | Rank by weakest sentence × weakest step; abstain below a dev-calibrated threshold (with a conformal guarantee if E5 supports it); return the partial graph with the weakest element |
| Train | Gold data only | Translator and step solver trained on gold lines and gold child problems from each task's training split; nothing trained on our own outputs |

**Short explanations, by contribution:**

**Contribution 1: why build the graph first.** Whole-question generation is where small models fail; a 16-update MathGAP chain answered directly scores 1.6% at 0.8B. Translation, one sentence at a time, is a short and local task a 0.8B can learn. With the structure supplied, a trained 0.8B solver gets 100% of 16-update chains one update per call (dev). The graph then fixes which steps run and in what order, and each step has a single source. That is what makes stopping early and pointing possible. One shared format lets one builder and one executor serve five task families: the gold format reproduces all 6,912 dev answers (dev).

**Contribution 2: why a second model and not a judge.**
- **What we found.** A small model's errors are confident: its own samples rarely disagree with its greedy answer. Judges and self-review share the same blind spots:
  - self-review is near random at 0.8B;
  - a trained Yes/No verifier reached 0.998 AUROC on synthetic corruptions but 0.823 on real errors;
  - another verifier was confidently wrong on failed rule steps (AUROC 0.001).
- **What cross-scoring is.** A second adapter trained with a different seed on the same gold data. Its token probabilities are continuous, cheap (one forward pass), and fail differently from the first adapter's. They separate wrong translations (AUROC 0.82–0.93 across tasks) and wrong reading hops (0.845) (dev), but the producing adapter's own probabilities do about as well (0.81–0.94), and at the answer level cross beats own only on MuSiQue.
- **The rule.** The check flags; it does not rewrite. Every repair policy we tried damaged more than it fixed when the reviewer was weaker than the author.

**Contribution 3: why the weakest element.**
- An answer is only as reliable as its weakest translated sentence and its weakest executed step, so the gate ranks by both.
- Because the graph links each step to its source sentence, the weakest element is also the explanation. It points at the real error far above chance, and correcting it alone repairs about half the wrong answers (CLUTRR, pre-reg).
- Early stopping at a failing prefix is not implemented (every line is translated and scored before the graph runs). It belongs in the paper only if E6 builds and measures it.
- The threshold comes from dev data. E5 adds a finite-sample guarantee before the paper says "risk control".

---

## 6. Paper structure

1. **Introduction:** the problem, the thesis, three contributions, and one figure (the pipeline on a real MuSiQue question with the weakest hop highlighted).
2. **Related work:** Section 4's table and the wider map.
3. **Method:** Section 5, with the typed format, the graph builder, the execution rule (code where formal), cross-scoring and the gate.
4. **Experimental setup:** five task families, development against held-out data, pre-registration, one GPU type per table, whole-problem resampling, and cost accounting.
5. **Results 1, accuracy:** Table A (ours against B1–B5 and the literature; E4), MuSiQue (E1), and the formal tasks with code against learned execution.
6. **Results 2, which check to trust:** Table B (code, own probability, self-review, verifiers, standard uncertainty baselines, cross-scoring; E3), with AUROC by boundary and risk–coverage curves.
7. **Results 3, explanation and stopping:** pointing, one-step repair, faithfulness by intervention, and compute saved (E6), plus the guarantee or empirical error at δ (E5).
8. **Analysis:**
   - where code is required (kinship);
   - interference between tasks (MathGAP; E2);
   - representation × scope (E9, appendix);
   - errors carried from hop to hop on MuSiQue (oracle controls).
9. **Held-out confirmation (E10), limitations, conclusion.**

Appendices: pre-registration receipts, every arm's cost, the negative-results ledger, the second dataset (E7), and the second model family and seeds (E8).

---

## 7. Scope after held-out evaluation

- **Formal tasks.** If the fresh formal localization and selective-risk comparisons support the method, lead with formal reasoning, the controlled MathGAP wording intervention, and the clinical benchmark. State separately which risk targets the calibration supports.
- **Reading tasks.** Treat 2Wiki as a test of scored lines under short, templated hop supervision. Use the MuSiQue E1-d control and fresh results to determine how far the finding extends to harder reading. **E1-d-CoT done (December 6, REPORT 11.44):** the 0.8B trained on E1-d's questions and budget to write the gold hops scores 48.4% on E1's assessment half, 6.8 points above E1's pipeline (+0.8 to +12.8); its least probable hop line is at chance as a pointer, while the pipeline's weakest read is above chance on questions with the gold hop count (85–88% against 71%, post hoc). The paper therefore makes no MuSiQue accuracy claim for the structure against a same-size control (Table 1's CoT cell, MuSiQue paragraph, limitations and conclusion updated; abstract unchanged). E1-d (direct) still separates traces from data. **Fourth review (December 6, 11:05 pm, REPORT 11.45):** the abstract now frames the boundary: the accuracy advantage is limited to formal execution (2WikiMultiHopQA level, MuSiQue 6.8 points below the hop-trained 0.8B); token probability, even the producing adapter's own, is credited for local-error detection, with the second seed a variant. Routing from E1-d-CoT under the same rule does not beat the 4B alone, but cannot be separated from the pipeline's cascade, so routing is described as a property of the final-hop score, not of the structure.
- **Size benchmarks.** Report frozen 2B and 4B comparisons with their token limits and cap counts. Report the exploratory MuSiQue router separately as a mixed-size system.

---

## 8. Wording rules for the paper

- **Do not credit the second seed for what one adapter does.** Say "token probabilities" or "weakest-element scoring" for results the own score matches (line AUROC against judges and verifiers; the MathGAP win over self-consistency, where own is better than cross). Say "cross-scoring" only for the variant, and always report own next to it with the cross minus own interval.
- **Two-seed cross-scoring AUROC:**
  - say 0.82–0.93 at translation and 0.845 on MuSiQue reads (dev);
  - 0.95–0.99 comes from G1, where translators of other sizes scored MathGAP direction flips;
  - keep the two apart.
- **Oracle numbers are not system results.** "With gold bridge answers, 56.2%" measures headroom from errors carried between hops. Never place it next to the 4B as if the system scored it.
- **B4 is the post-hoc claim gate tested here.** Report the 0.48–0.58 AUROC for extracted frozen-4B claims scored by the 0.8B adapters, alongside the frozen model’s whole-output score (unchanged with 8,192-token reasoning: gate 0.48–0.58 against 0.60–0.68). Published CGRiC uses its own verifier and calibrated composition.
- **The teammate's judge result is supporting evidence, not a replication.** It covers 207 valid claims, 7 of them wrong, on a 32-question panel where the 4B is at ceiling.
- **Ranking scores are not probabilities.** The product of per-step scores ranks answers. Do not call it a probability of correctness, because step errors are correlated.
- **Cross-scoring against self-consistency:** say "better on MathGAP; inconclusive on the other four tasks (dev), at 5–15 times less added batch time, plus pointing". Reserve "parity" for a pre-specified non-inferiority test (E10). The ratio counts both teacher-forced scoring passes of cross-scoring (the producing model and its peer) against self-consistency's eight generations; it is added time for the check, not end-to-end time.
- **ProofWriter's "Unknown" answers:** in U2, 1,998 of 4,004 answers are a code-produced "Unknown" with no translated line or learned step on the path, so the pipeline's signals give them no score, while self-consistency and P(True) do. Report ProofWriter over all items, and separately for scored items and "Unknown" answers. On the assessment half, cross-scoring's AURC is 0.0017 against self-consistency's 0.0057 on scored items. Self-consistency's overall lead (0.009 against 0.0125) comes from the "Unknown" answers, where the pipeline has no signal.
- **Own, cross and combined:** report all three, and define them exactly. Own is the weakest element's probability under the model that produced it. Cross is, per element, the geometric mean of the producing model's and its peer's per-token probability, and the answer takes the weakest element. Combined multiplies the weakest translation score by the weakest execution score, using cross where it exists, otherwise the verifier's or own. Own beats cross on MathGAP (0.198 against 0.219), and cross or combined beat own on MuSiQue. Combined's 0.437 on MuSiQue is not significantly better than the final step's 0.454.
- **P(True):** its answer-level AUROC is below 0.5 on three tasks (MathGAP, CLUTRR, MedCalc), not four or five.
- **The teammate's judge:** it accepted all 207 valid claims, including all 7 wrong ones. That is a false acceptance of 7 of 7, not 207 of 207.
- **MathGAP and multi-task training:** "more data and more capacity in one shared adapter do not recover the held-out wording" is a finding. "Adaptation overwrites the base model's out-of-distribution reading" is no longer the working explanation: the untuned 0.8B reads "to match" correctly only 31% of the time.
- **Rank-32 version against the task-specific translators:** it wins on two tasks (CLUTRR +16.3, MedCalc +7.3), ties on ProofWriter, and loses on MathGAP (−37.3). MuSiQue has no task-specific translator to compare with.
  - Do not say "beats them on four of five tasks".
  - Do not say "unification no longer costs accuracy" while MathGAP is 37 points down.
  - It is one seed, selected on the same dev panels, until seed 2 runs.
- **MedCalc numbers from different sets are not compared.** The rank-32 version's 80.3% is the 548-item dev panel, greedy. The 79.8% of the MA pool (Lb) is the 1,100-item test set, with 18 candidates from a 0.8B and a 4B.
- **The “to match” shortcut:** The final version translates it at 99.8% in both seeds (rank-32 version: 7.2% and 37.5%) and gets 95.0–99.5% across three controlled frames withheld from training. Report it as development evidence. Against the rank-32 version, the two-seed mean is +40.4 points on MathGAP, −0.9 on MuSiQue, and −1.9 on MedCalc. The two-seed decision rule was chosen after observing both development seeds.
- **Action-field version is a diagnostic, never the MathGAP fix.** Its code table hand-codes a held-out wording.
- **"Final-step probability" on the hybrid tasks:** on MathGAP, CLUTRR, MedCalc and ProofWriter, U2's "final" signal is the last translated line's probability, because code makes the answer. Call it "last-line probability" there, and keep "final-step probability" for MuSiQue and the frozen and whole-question arms. Never say the pipeline's signals beat final-step probability on every task.
- **The matched whole-question model (B3) is cheaper; say what the cost buys (Table A).** Put B3's accuracy, its per-item end-to-end time and its error-detection AUROC in the same table as the pipeline's.
  - **B3's numbers:** 0.05–0.18 seconds of batch time per item against 1.04–2.90 for the pipeline. It writes "Answer: …" in about 4–8 output tokens, not a single token.
  - **Where B3 is cheap and fails:** MathGAP (26.0%, mostly the majority answer "0") and MedCalc (15.7%).
  - **Where B3 is close in accuracy:** CLUTRR (63.3% against 67.3%) and ProofWriter (89.2% against 96.6%). There the extra cost buys lower selective risk (CLUTRR AURC 0.089 against 0.254), mostly by refusing stories whose graph fails code checks (106 of 360), and sentence-level pointing, which B3 cannot give. Among answered CLUTRR items the cross-score's AUROC is 0.62 against B3's 0.70; the 0.96 counted refusals as score 0 (corrected December 5). Report AUROC both ways.
  - **2WikiMultiHopQA (E7-B3, A6000, December 5):** B3-CoT matches the pipeline in accuracy (79.2% against 78.2%), in ranking when scored on its whole output (AURC 0.073 against 0.080; REPORT 11.37), and in hop-level pointing when its own hop lines are scored (84.8% against 57.6% by chance, level with the pipeline's 83.3–90.0% against 60.8%; REPORT 11.38). Report similar observed results with uncertainty and the eligible misses for each arm. Score reasoning-first baselines on their whole output (E10 endpoint 3b).
  - **Rank-32 version against B3, same GPU (A6000, December 4):** CLUTRR +20.2 points (16.3 to 24.0), against +4.6 for the first version. Quote it only as one seed selected on these panels until E2's second seed confirms it, and never compare across GPU types.
- **Label development and pre-registered results.** For MedCalc, distinguish calculation accuracy on real clinical text from selective reliability. The earlier MA reliability tests failed and the final version change costs 1.9 points on average against the rank-32 version.

## Decisions after the December 5 reviews

- Lead with the all-0.8B formal pipeline, the two-seed MathGAP wording intervention, and the boundary observed on 2Wiki. Retain U0’s gold coverage and the final version transfer results as development evidence.
- In E10 retain cross-scoring as the primary pointing signal and report own alongside it. Use final-hop probability for answer ranking on learned reading tasks. Report AUROC both among answered items and with structural refusals scored lowest, and report risk at matched coverage.
- E3/E5 on the final version and the ProofWriter all-theory rule feed the E10 freeze. Fresh formal localization, a code-only control with the same parse policy, and an operating-point comparison carry the central reliability claim.
- Prioritize the matched 0.8B MuSiQue control over additional large-model benchmark sweeps. Treat the 0.8B-to-4B router as a separate deployment result. E8 can proceed after the E10 setup.
