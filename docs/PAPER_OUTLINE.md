# Paper outline (ICML, trustworthy ML)

**Date:** December 2, 2026. **Companions:** [FUTURE_EXPERIMENTS.md](FUTURE_EXPERIMENTS.md) (what is still to run), [REPORT.md](REPORT.md) (every result so far), [NEXT_STEP_FEEDBACK_DRAFT.md](NEXT_STEP_FEEDBACK_DRAFT.md) (the merged plan this outline focuses).

Numbers below are from REPORT.md. Each is marked **dev** (development data, used to choose settings) or **pre-reg** (pre-registered test on unseen data).

---

## 1. What each version of the paper must show

**Centre (revised December 3).** The paper is centred on **error localization and selective answering with small models**. The strongest evidence is pre-registered:
- CLUTRR fresh set 6: pointing at 60% against 14% by chance;
- MathGAP B1: pointing at 40.5% against 3.4%, and AURC 0.141 against 0.251.

Three broader claims stay secondary until decisive tests run: one adapter across tasks (E2), parity with the frozen 4B (E1, E10), and compute saved by early stopping (E6).

The earlier acceptance percentages are replaced by explicit criteria. A version is submitted only when every criterion in its row holds on pre-registered, unseen data. Development numbers choose settings; they do not satisfy a criterion.

| Version | Every one of these must hold | Status (December 3) |
|---|---|---|
| **Main:** small models that know where they are wrong | 1. The weakest element points at the error well above chance on MathGAP and CLUTRR, and on at least one non-formal task (MuSiQue on E10, or E7). 2. On E10, the pipeline's signal has lower AURC than the answer's own probability (final step where one exists, last translated line otherwise) on every task, measured over all items (ProofWriter's code-produced "Unknown" answers included). 3. On E10, it is non-inferior to 8-sample self-consistency at a margin fixed in the freeze receipt, at lower measured end-to-end compute. 4. The frozen and whole-question baselines of E4 are run with matched supervision and their token cost reported. | 1: MathGAP and CLUTRR met; non-formal task met in development on E7 (2WikiMultiHopQA, A6000 replica, December 5, both answering seeds): 63.3% and 62.5% against 45% by chance (lower bounds +1.1 and +1.0, so above chance but not by much); not on MuSiQue dev (E1: 68% against 63%); the matched V100 E7 runs and E10 confirm. 2–3: E3 pilot only (dev; four of five self-consistency comparisons inconclusive). Warning for 2: on both non-formal dev sets no weakest-element score beats the final hop's own probability (E7: combined 0.139 against final 0.080, interval excluding zero; MuSiQue E1: within the interval), so criterion 2 is unlikely on the non-formal task at E10 unless the score is restricted to reading hops or the rule is restated before the freeze. 4: B3 (matched whole-question fine-tune) done for the four formal tasks on December 4 (REPORT 11.27): the pipeline leads on MathGAP, ProofWriter and MedCalc, only +4.0 on CLUTRR (CI 0.0 to 8.1); B4, B5 and the 2,048-token frozen reruns queued. E5 (Dec 4, dev): a finite-sample guarantee holds only on CLUTRR and MedCalc |
| **Main plus accuracy** | Everything in Main, plus: 5. MuSiQue above the frozen 4B on E10's primary split (questions sharing no single-hop question with any development question, resampled by connected group). 6. One unified adapter within a fixed margin of the task-specific translators on every task, including MathGAP's held-out frames (E2-d or E2-c). | 5: dev gap 4.8 points (best 0.8B 44.0% against 48.8%). 6: E2-d (Dec 4, dev, one seed; REPORT 11.28) is above the task-specific translators on MathGAP (+11.0, held-out frames 97.5–99.5%), CLUTRR (+17.7) and MedCalc (+6.9), and 1.2 points below on ProofWriter (−2.3 to −0.1). Its MuSiQue is 2.2 points below E2-b. Seed 2 running |
| **Fallback A:** MuSiQue stays below the 4B | Everything in Main. MuSiQue is reported as an accuracy gap, with localization and selective answering shown on it anyway | E1 failed on December 5 (41.6% against 48.8%), so this is the current target; criterion 1 on a non-formal task is now shown in development on E7 (2WikiMultiHopQA), where the trained pipeline is also 11.6 points above the frozen 4B; MuSiQue stays an accuracy gap and does not show it |
| **Fallback B:** no non-formal task meets criterion 1 | Formal tasks only (MathGAP, CLUTRR, ProofWriter, MedCalc). Aimed at a workshop or TMLR, not the ICML main track | Available now, with the E3 and E4 fixes |

**Analysis.**
- **Strengths already in hand:**
  - **Rigour:** pre-registered tests on fresh data, frozen analysis scripts, Holm correction, whole-problem resampling, and honest denominators.
  - **Trustworthiness results that held on unseen data:**
    - CLUTRR fresh set 6: the least confident sentence is the wrong one in 60% of wrong answers against 14% by chance, and correcting it fixes 55%;
    - MathGAP B1: the trained 0.8B solver beats the frozen 2B (69.8% against 61.8%) and matches a trained 4B (69.7%); ranking by weakest step × weakest sentence beats the final step (AURC 0.141 against 0.251); pointing 40.5% against 3.4%.
  - **A useful set of negative results:** at 0.8B, self-review, Yes/No judges and draft-editing repair all fail.
- **What decides acceptance:**
  1. **A win on a task code cannot solve.** MuSiQue today: best 0.8B 44.0% against 48.8% for a frozen 4B on the 250-question assessment half (dev; U1 38.8–42.0% across GPU types). This is experiment E1 and the largest single factor.
  2. **One focused claim instead of four.** The merged plan's four contributions would read as diffuse; Section 3 narrows them to three that support one thesis.
  3. **The baselines reviewers expect:** self-consistency, semantic entropy, P(True), and a post-hoc claim-graph gate (E3, E4). The E3 pilot (dev) shows a win over 8-sample self-consistency on MathGAP and inconclusive comparisons on the other four tasks, at 5–15 times less added batch time. "Parity" needs a pre-specified non-inferiority test (E10). It does not support "better ranking".
  4. **Careful wording:** no "risk control" without a guarantee (E5), no oracle numbers presented as system results, and the exact AUROC ranges (Section 8).
- **Main risk.** Choosing between two seeds of the same 0.8B has limited upside, because its errors are confident and shared (TR1: its samples rarely differed from its greedy answer). Plan the partial-success framing (Section 7) before E1 finishes.

---

## 2. Topic

**Working title:** *Small Models That Know Where They Are Wrong: Translate-Then-Execute Graphs and Weakest-Element Scoring for Sub-1B Reasoning* (changed December 4 after review: the second seed does not carry the answer-ranking result, so it is not in the title)

**Problem.** Language models under 1B parameters fail at long multi-step reasoning when asked to answer whole questions:
- frozen 0.8B on 16-update MathGAP chains: 1.6%;
- frozen 0.8B on MuSiQue: 16–20% exact match;
- frozen 4B reasoning step by step on CLUTRR: 40.8%.

They also cannot check themselves: a 0.8B reviewing its own step is near random. Yet small models are what runs on local hardware, privately, and cheaply. A trustworthy small system must therefore be accurate, and also say when it is likely wrong and where.

**Thesis.** If a sub-1B model only translates text into a typed graph before anything is solved, if code executes every formal step, and if a second small model scores the first, then:
- the system is far more accurate than the same model answering directly;
- it can rank its answers and stop early with calibrated error;
- it can point at the sentence or step that caused a failure.

Small-model self-critique and learned judges cannot do any of this.

---

## 3. Contributions

1. **A constructive hybrid graph for sub-1B reasoning.**
   - A trained 0.8B translator writes typed lines in one format for five task families. Code builds the dependency graph before any step is solved and executes the formal steps. A trained 0.8B step solver handles only the steps code cannot express (reading hops).
   - We show where code is required: learned kinship composition costs 30.7 points against code (dev). We also show where a 0.8B solver is enough: it adds at most 0.8% errors of its own on translated MathGAP graphs over three training seeds (dev), and it beats the frozen 2B by 7.9 points (pre-reg).
2. **A small model's check is its token probabilities on typed lines, not a judge.** The producing adapter's own probability, alone or with a second-seed adapter's (cross-scoring), is the check a sub-1B system can rely on:
   - both have higher AUROC at every boundary than two trained 0.8B verifiers and self-review (MuSiQue reads: cross 0.845, own 0.810, verifiers 0.699 and 0.703; dev);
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
   - Pre-registered: pointing 60% against 14% by chance (CLUTRR) and 40.5% against 3.4% (MathGAP); ranking error 0.141 against 0.251 for the final step (MathGAP).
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
- **Constructive, not post hoc.** At 0.8B, generation collapses before a claim graph could be extracted, so the graph must come first.
- **Hybrid execution in one typed format** across formal and reading steps.
- **A measured answer to "who checks a small model?"** A second small model's probabilities, not a judge and not itself.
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

## 7. Fallback framings

*E1's bars are relative to the frozen 4B on the same 250-question assessment half (48.8%), not the 500-question 46.0%; see FUTURE_EXPERIMENTS.md, E1.*
- **If MuSiQue stays up to 4 points below the frozen 4B on the assessment half:** "A 0.8B pipeline approaches a frozen 4B on multi-hop reading at a fraction of the compute, and unlike the 4B it can abstain and point at its weak hop." Report cost per correct answer.
- **If MuSiQue stays more than 4 points below it:** move it to analysis. The paper becomes a reliability paper on formal and semi-formal tasks plus the negative results, and the venue may shift to a workshop or TMLR.
- **If only per-task adapters fix MathGAP:** the architecture is "one shared base, per-task adapters, one typed format and graph". The single-adapter loss becomes a reported capacity–interference finding.
- **If the conformal guarantee is too conservative:** say "selective prediction with dev-calibrated thresholds" and report observed error against δ on held-out data.

---

## 8. Wording rules for the paper

- **Do not credit the second seed for what one adapter does.** Say "token probabilities" or "weakest-element scoring" for results the own score matches (line AUROC against judges and verifiers; the MathGAP win over self-consistency, where own is better than cross). Say "cross-scoring" only for the variant, and always report own next to it with the cross minus own interval.
- **Two-seed cross-scoring AUROC:**
  - say 0.82–0.93 at translation and 0.845 on MuSiQue reads (dev);
  - 0.95–0.99 comes from G1, where translators of other sizes scored MathGAP direction flips;
  - keep the two apart.
- **Oracle numbers are not system results.** "With gold bridge answers, 56.2%" measures headroom from errors carried between hops. Never place it next to the 4B as if the system scored it.
- **"CGRiC fails at 0.8B" is a hypothesis until B4 has run (E4).**
- **The teammate's judge result is supporting evidence, not a replication.** It covers 207 valid claims, 7 of them wrong, on a 32-question panel where the 4B is at ceiling.
- **Ranking scores are not probabilities.** The product of per-step scores ranks answers. Do not call it a probability of correctness, because step errors are correlated.
- **Cross-scoring against self-consistency:** say "better on MathGAP; inconclusive on the other four tasks (dev), at 5–15 times less added batch time, plus pointing". Reserve "parity" for a pre-specified non-inferiority test (E10). The ratio counts both teacher-forced scoring passes of cross-scoring (the producing model and its peer) against self-consistency's eight generations; it is added time for the check, not end-to-end time.
- **ProofWriter's "Unknown" answers:** in U2, 1,998 of 4,004 answers are a code-produced "Unknown" with no translated line or learned step on the path, so the pipeline's signals give them no score, while self-consistency and P(True) do. Report ProofWriter over all items, and separately for scored items and "Unknown" answers. On the assessment half, cross-scoring's AURC is 0.0017 against self-consistency's 0.0057 on scored items. Self-consistency's overall lead (0.009 against 0.0125) comes from the "Unknown" answers, where the pipeline has no signal.
- **Own, cross and combined:** report all three, and define them exactly. Own is the weakest element's probability under the model that produced it. Cross is, per element, the geometric mean of the producing model's and its peer's per-token probability, and the answer takes the weakest element. Combined multiplies the weakest translation score by the weakest execution score, using cross where it exists, otherwise the verifier's or own. Own beats cross on MathGAP (0.198 against 0.219), and cross or combined beat own on MuSiQue. Combined's 0.437 on MuSiQue is not significantly better than the final step's 0.454.
- **P(True):** its answer-level AUROC is below 0.5 on three tasks (MathGAP, CLUTRR, MedCalc), not four or five.
- **The teammate's judge:** it accepted all 207 valid claims, including all 7 wrong ones. That is a false acceptance of 7 of 7, not 207 of 207.
- **MathGAP and multi-task training:** "more data and more capacity in one shared adapter do not recover the held-out wording" is a finding. "Adaptation overwrites the base model's out-of-distribution reading" is no longer the working explanation: the untuned 0.8B reads "to match" correctly only 31% of the time.
- **E2-b against the task-specific translators:** it wins on two tasks (CLUTRR +16.3, MedCalc +7.3), ties on ProofWriter, and loses on MathGAP (−37.3). MuSiQue has no task-specific translator to compare with.
  - Do not say "beats them on four of five tasks".
  - Do not say "unification no longer costs accuracy" while MathGAP is 37 points down.
  - It is one seed, selected on the same dev panels, until seed 2 runs.
- **MedCalc numbers from different sets are not compared.** E2-b's 80.3% is the 548-item dev panel, greedy. The 79.8% of the MA pool (Lb) is the 1,100-item test set, with 18 candidates from a 0.8B and a 4B.
- **The "to match" shortcut:** "no training clause with 'more' maps to 'fewer'" and "E2-b reads 'to match' right 7% of the time" are findings. "Harder fitting strengthens a word-level shortcut" is a hypothesis until E2-d's leave-frame-out test. **After E2-d (Dec 4, one seed, dev):** "400 counterexample sentences fix the wording on three frames never trained on (97.5–99.5%)" is a development finding. Claim it only after seed 2 and the fresh "to match" panels. Report the MuSiQue drop (−2.2 against E2-b, past the pre-set 2-point limit) next to it, never omit it.
- **E2-a is a diagnostic, never the MathGAP fix.** Its code table hand-codes a held-out wording.
- **"Final-step probability" on the hybrid tasks:** on MathGAP, CLUTRR, MedCalc and ProofWriter, U2's "final" signal is the last translated line's probability, because code makes the answer. Call it "last-line probability" there, and keep "final-step probability" for MuSiQue and the frozen and whole-question arms. Never say the pipeline's signals beat final-step probability on every task.
- **The matched whole-question model (B3) is cheaper; say what the cost buys (Table A).** Put B3's accuracy, its per-item end-to-end time and its error-detection AUROC in the same table as the pipeline's.
  - **B3's numbers:** 0.05–0.18 seconds of batch time per item against 1.04–2.90 for the pipeline. It writes "Answer: …" in about 4–8 output tokens, not a single token.
  - **Where B3 is cheap and fails:** MathGAP (26.0%, mostly the majority answer "0") and MedCalc (15.7%).
  - **Where B3 is close in accuracy:** CLUTRR (63.3% against 67.3%) and ProofWriter (89.2% against 96.6%). There the extra cost buys error detection (CLUTRR answer AUROC 0.96 against 0.70) and sentence-level pointing, which B3 cannot give.
  - **E2-b against B3, same GPU (A6000, December 4):** CLUTRR +20.2 points (16.3 to 24.0), against +4.6 for U1. Quote it only as one seed selected on these panels until E2's second seed confirms it, and never compare across GPU types.
- **Always label dev and pre-reg results.** Only pre-registered results on unseen data are claims; development results are reported as such.
