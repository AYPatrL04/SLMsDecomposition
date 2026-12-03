# Paper outline (ICML, trustworthy ML)

**Date:** December 2, 2026. **Companions:** [FUTURE_EXPERIMENTS.md](FUTURE_EXPERIMENTS.md) (what is still to run), [REPORT.md](REPORT.md) (every result so far), [NEXT_STEP_FEEDBACK_DRAFT.md](NEXT_STEP_FEEDBACK_DRAFT.md) (the merged plan this outline focuses).

Numbers below are from REPORT.md. Each is marked **dev** (development data, used to choose settings) or **pre-reg** (pre-registered test on unseen data).

---

## 1. Acceptance outlook

| Outcome | Estimated acceptance |
|---|---|
| The merged plan as written: four contributions, current wording, no fixes | 20–25% |
| Gates 1–2 pass narrowly (MathGAP fixed only with per-task adapters; MuSiQue just above 46%), with the wording fixes in Section 8 | about 30% |
| All gates pass cleanly: MuSiQue clearly above 46% with useful coverage; the held-out test confirms; standard uncertainty baselines beaten; one focused thesis; a second non-formal dataset | 35–45% |
| Gate 2 fails, with an honest negative and an efficiency story | 15–20% (better suited to a workshop or TMLR) |

These are judgements, not data. The base rate for an ICML submission is roughly a quarter, and reviewer variance is large.

**Analysis.**
- **Strengths already in hand:**
  - **Rigour:** pre-registered tests on fresh data, frozen analysis scripts, Holm correction, whole-problem resampling, and honest denominators.
  - **Trustworthiness results that held on unseen data:**
    - CLUTRR fresh set 6: the least confident sentence is the wrong one in 60% of wrong answers against 14% by chance, and correcting it fixes 55%;
    - MathGAP B1: the trained 0.8B solver beats the frozen 2B (69.8% against 61.8%) and matches a trained 4B (69.7%); ranking by weakest step × weakest sentence beats the final step (AURC 0.141 against 0.251); pointing 40.5% against 3.4%.
  - **A useful set of negative results:** at 0.8B, self-review, Yes/No judges and draft-editing repair all fail.
- **What decides acceptance:**
  1. **A win on a task code cannot solve.** MuSiQue today: 34.6–38.8%, against 46.0% for a frozen 4B (dev). This is experiment E1 and the largest single factor.
  2. **One focused claim instead of four.** The merged plan's four contributions would read as diffuse; Section 3 narrows them to three that support one thesis.
  3. **The baselines reviewers expect:** self-consistency, semantic entropy, P(True), and a post-hoc claim-graph gate (E3, E4).
  4. **Careful wording:** no "risk control" without a guarantee (E5), no oracle numbers presented as system results, and the exact AUROC ranges (Section 8).
- **Main risk.** Choosing between two seeds of the same 0.8B has limited upside, because its errors are confident and shared (TR1: its samples rarely differed from its greedy answer). Plan the partial-success framing (Section 7) before E1 finishes.

---

## 2. Topic

**Working title:** *Small Models That Know Where They Are Wrong: Constructive Hybrid Graphs and Cross-Scoring for Sub-1B Reasoning*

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
2. **A small model needs a second small model, not a judge.** Two-seed 0.8B cross-scoring, a second independently trained adapter scoring the first's outputs, is the check a sub-1B system can rely on:
   - it has the higher AUROC at every boundary against two trained 0.8B verifiers (MuSiQue reads 0.845 against 0.699 and 0.703; dev);
   - it ranks answers better on three of five tasks (CLUTRR, MedCalc, MuSiQue), ties on ProofWriter, and loses on MathGAP, where it still points at the error twice as often (42.9% against 21.1%).

   This comes with a controlled set of failures:
   - self-review near random;
   - learned Yes/No verifiers that lose on real errors, one with AUROC 0.001 on failed rule steps;
   - repair by weaker reviewers damaging 122–183 correct graphs;
   - re-translation gaining at most 1.1 points.
3. **Selective answering with localization and early stopping.**
   - The gate ranks answers by the weakest translated sentence and the weakest executed step, stops at a failing prefix, and returns the partial graph with the weakest element highlighted.
   - Pre-registered: pointing 60% against 14% by chance (CLUTRR) and 40.5% against 3.4% (MathGAP); ranking error 0.141 against 0.251 for the final step (MathGAP).
   - To add before submission: a coverage guarantee (E5), faithfulness by intervention, and compute saved by early stopping (E6).

The representation × scope factorial (equation against literal action fields, target-only against windowed context) supports the design of Contribution 1. It goes in the analysis section or appendix, not as a fourth contribution, because its panel has 32 items and the 4B is at ceiling (E9 powers it up).

---

## 4. Novelty against the closest work

| | Logic-LM++ (2024) | VFR-LLM (2026) | GoV (AAAI 2026) | CGRiC (ICML 2026) | Ours |
|---|---|---|---|---|---|
| Model regime | Frontier LLM, prompted | Local 4B, prompted | Large LLM | Large LLM, post hoc | 0.8B, trained with LoRA |
| When the graph is built | Symbolic form before solving | Constraints before solving | Over reasoning blocks | Claim graph over generated outputs | From the translated input, before solving; it decides which steps run |
| Non-formal steps | No | No | Verified only | Verified only | Executed by the 0.8B solver; formal steps by code |
| Check | Self-refinement | Symbolic diagnostics | LLM checks | External verifier, information lift | Code + two-seed 0.8B cross-scoring; judges and self-review shown to fail |
| Output when unsure | Refined answer | Repair | Feedback | Abstain or local repair | Stop at the failing prefix; partial graph with the weakest element |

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
| Check | Code + two-seed cross-scoring | Tier 0: code recomputes or validates every formal step. Tiers 1–2: a second independently trained 0.8B adapter scores each translated line and each reading hop |
| Gate and explain | Code | Rank by weakest sentence × weakest step; stop at a failing prefix at a dev-calibrated threshold (with a conformal guarantee if E5 supports it); return the partial graph with the weakest element |
| Train | Gold data only | Translator and step solver trained on gold lines and gold child problems from each task's training split; nothing trained on our own outputs |

**Short explanations, by contribution:**

**Contribution 1: why build the graph first.** Whole-question generation is where small models fail; a 16-update MathGAP chain answered directly scores 1.6% at 0.8B. Translation, one sentence at a time, is a short and local task a 0.8B can learn. With the structure supplied, a trained 0.8B solver gets 100% of 16-update chains one update per call (dev). The graph then fixes which steps run and in what order, and each step has a single source. That is what makes stopping early and pointing possible. One shared format lets one builder and one executor serve five task families: the gold format reproduces all 6,912 dev answers (dev).

**Contribution 2: why a second model and not a judge.**
- **What we found.** A small model's errors are confident: its own samples rarely disagree with its greedy answer. Judges and self-review share the same blind spots:
  - self-review is near random at 0.8B;
  - a trained Yes/No verifier reached 0.998 AUROC on synthetic corruptions but 0.823 on real errors;
  - another verifier was confidently wrong on failed rule steps (AUROC 0.001).
- **What cross-scoring is.** A second adapter trained with a different seed on the same gold data. Its token probabilities are continuous, cheap (one forward pass), and fail differently from the first adapter's. They separate wrong translations (AUROC 0.82–0.93 across tasks) and wrong reading hops (0.845) (dev).
- **The rule.** The check flags; it does not rewrite. Every repair policy we tried damaged more than it fixed when the reviewer was weaker than the author.

**Contribution 3: why the weakest element.**
- An answer is only as reliable as its weakest translated sentence and its weakest executed step, so the gate ranks by both.
- Because the graph links each step to its source sentence, the weakest element is also the explanation. It points at the real error far above chance, and correcting it alone repairs about half the wrong answers (CLUTRR, pre-reg).
- Stopping at the first failing prefix saves the remaining steps (E6 measures how much).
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

- **If MuSiQue stays below 46% but above 42%:** "A 0.8B pipeline approaches a frozen 4B on multi-hop reading at a fraction of the compute, and unlike the 4B it can abstain and point at its weak hop." Report cost per correct answer.
- **If MuSiQue stays below 42%:** move it to analysis. The paper becomes a reliability paper on formal and semi-formal tasks plus the negative results, and the venue may shift to a workshop or TMLR.
- **If only per-task adapters fix MathGAP:** the architecture is "one shared base, per-task adapters, one typed format and graph". The single-adapter loss becomes a reported capacity–interference finding.
- **If the conformal guarantee is too conservative:** say "selective prediction with dev-calibrated thresholds" and report observed error against δ on held-out data.

---

## 8. Wording rules for the paper

- **Two-seed cross-scoring AUROC:**
  - say 0.82–0.93 at translation and 0.845 on MuSiQue reads (dev);
  - 0.95–0.99 comes from G1, where translators of other sizes scored MathGAP direction flips;
  - keep the two apart.
- **Oracle numbers are not system results.** "With gold bridge answers, 56.2%" measures headroom from errors carried between hops. Never place it next to the 4B as if the system scored it.
- **"CGRiC fails at 0.8B" is a hypothesis until B4 has run (E4).**
- **The teammate's judge result is supporting evidence, not a replication.** It covers 207 valid claims, 7 of them wrong, on a 32-question panel where the 4B is at ceiling.
- **Ranking scores are not probabilities.** The product of per-step scores ranks answers. Do not call it a probability of correctness, because step errors are correlated.
- **Always label dev and pre-reg results.** Only pre-registered results on unseen data are claims; development results are reported as such.
