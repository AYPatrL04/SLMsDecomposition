# Next-Step Research & Experiment Plan (ICML Framing)

**Date:** December 1, 2026 (supersedes the November 22, 2026 draft)
**Status:** Research plan for teammate review. U1 training has completed. The U1 evaluation, U2 verifier comparisons and U3 policy replay are defined below. Their results are pending.

The next experiments test whether one 0.8B translator and one 0.8B child solver transfer across task families, and whether a separate 0.8B verifier improves selective answering. Sections 46–47 of the experiment plan record the implementation and evaluation protocol.

---

## 1. Where Things Stand (Key Empirical Findings from Parts 1–10)

Before designing `U2` and `U3`, six findings from Parts 1–10 should anchor every architectural decision:

1. **A trained 0.8B solver remains competitive on the tested formal chains.** At one update per call, C1S found 0.0–0.6 percentage points of additional benchmark misses against code over three seeds on the 0.8B translator’s F1/F2 inputs. On fresh B1 passages, the trained 0.8B scored 69.8%, the trained 4B 69.7%, and the frozen structure-matched 2B 61.8%. The B1 run used a neural merge and treated two renderings of each problem as passages in the frozen analysis.
2. **Translation is the main observed bottleneck on these formal tasks.** The exploratory MathGAP G0 checks flagged 98/98 structural errors and 10/715 value errors on its loose-wording panels. On C1-dev, near-equal benchmark accuracy hid disagreements between the neural solver and exact execution. Structural flags, value errors and final accuracy therefore need separate readouts.
3. **The tested self-review and revision methods gave little benefit at 0.8B.**
   - Self-review (`R`, Part 4 `SBD2/SBD3`) is near-random for 0.8B (worse than random in 4/7 rows) and 6–30× worse in AURC than Tier-0 code checks for 2B.
   - Learned final evaluators (`L4o`, Part 1) rejected ~33% of answers and *lowered* kept accuracy on 4/6 panels.
   - On TR1, the best chooser moved code accuracy from 75.5% to 76.6%. It fell short of B1’s adoption rule. Agreement-based repair in G1 improved the weaker 2B and 4B translators and reduced accuracy for the stronger 0.8B.
4. **Dedicated LM verifiers fail under synthetic-to-real shift unless carefully scoped.** `V1` (public NLI 0.8B) and `V2` lost to plain translator probability on CLUTRR and MedCalc; `Vpw` (0.8B trained on 23.5k synthetic ProofWriter edits) hit **0.998 AUROC** on synthetic edits but dropped to **0.823** on real translator errors, losing to cross-scoring `Lb` (**0.963**). Public NLI (`V0`) helped CLUTRR mainly through completeness `K` (catching omissions), but hurt ProofWriter and MedCalc.
5. **Cross-scoring helped rank translation errors.** Reported candidate AUROCs were 0.90–0.92 (CLUTRR), 0.963 (ProofWriter), 0.878 (MedCalc) and 0.95–0.99 (MathGAP flipped directions). On B1, weakest-step probability and cross-scoring together gave AURC 0.141 versus 0.251 for the final step. Pointing hit 40.5% among 200 eligible wrong answers, versus 3.4% by chance. On CLUTRR test6, pointing hit 60% versus 14% by chance, a gold sentence replacement repaired 55% of wrong answers, and the cascade matched the fully sampled arm using 23% of its translator generations.
6. **MuSiQue tests whether the neural solver adds value beyond formal execution.** U0 reproduced the reference answers on 6,912 development items, including 500 MuSiQue items with gold hop answers supplied. This is a graph and data check. D0’s frozen 4B whole-question CoT achieved 46.0% EM, and frozen 0.8B with gold decomposition achieved 24.6%. The two U1 adapters are available. Their comparative development accuracy is pending.

---

## 2. ICML Research Positioning & Related Work

### Core Positioning

The paper’s question is whether making dependencies explicit before execution helps a sub-1B model solve and identify errors on both formal and reading-based tasks.

A working title is

> **Pre-Solve Dependency Graphs and Selective Answering for Sub-1B Reasoning**

Three hypotheses distinguish the proposed experiments

1. **When the graph is built.** CGRiC constructs claim graphs over generated structured outputs and uses them for certification. Here a graph built from translated input determines which steps the solver runs. Test its benefit with matched model, supervision and compute wherever feasible. [CGRiC](https://proceedings.mlr.press/v306/shihab26a.html)
2. **What the solver executes.** A shared typed interface supports exact execution on formal tasks and neural reading hops on MuSiQue. U1 tests transfer across task families. A task requiring both kinds of node within one graph would provide a stronger test of mixed execution.
3. **Which evidence predicts failure.** Measure translation and local execution signals separately. Compare whether a gate that stops before downstream steps improves coverage, error, localization and compute. The resulting traces record dependencies and evidence for inspection. Causal influence requires intervention.

### Comparison Against Closest Prior Work

| Dimension | [**Logic-LM++**](https://aclanthology.org/2024.nlrse-1.6/) (2024) | [**GoV**](https://arxiv.org/abs/2506.12509) (AAAI 2026) | [**VFR-LLM**](https://arxiv.org/abs/2606.27281) (2026) | [**CGRiC**](https://proceedings.mlr.press/v306/shihab26a.html) (ICML 2026) | **Proposed U1–U3** |
|---|---|---|---|---|---|
| **Model regime** | Frontier LLM (prompted) | Large LLM (training-free) | Local 4B SLM (prompted) | Large LLM (post-hoc) | **Unified 0.8B LoRA** (translator + solver) |
| **When graph is built** | Symbolic formulation before solving | Reasoning blocks for iterative verification | Typed constraints before solving | Claim graph over structured outputs | Input-derived graph before execution |
| **Non-formal steps** | No | Yes (verification only) | No (finite-domain only) | Yes (verification only) | **Yes — hybrid formal + neural node execution** |
| **Verification mechanism** | Syntax + pairwise LLM refine | Multi-granular LLM check | Deterministic constraint check | External verifier + info-lift bounds | **Tier-0 code + Tier-1 grounding + Tier-2 cross-score / scoped verifier** |
| **Self-critique vs. independent check** | Self-refine + LLM backtrack | LLM self-verification | Symbolic diagnostics | Independent external verifiers | **Explicitly separates failure of SLM self-critique vs. cross-scoring** |
| **Early stopping & provenance** | Refinement feedback | Block-level verification feedback | Source spans and symbolic diagnostics | Risk-based abstention and localized repair | Prefix stopping and partial execution trace |
| **Evaluation scope** | Formal logic benchmarks | Reasoning verification | Two small synthetic evaluations | Calibrated risk over structured outputs | Five task families on dev, with held-out confirmation proposed |

*Additional related work for a fuller comparison.* [LM Harnesses Can Be Compositional Generalizers](https://www.alphaxiv.org/abs/2611.harness-cg) (2026), [Recursive Models for Long-Horizon Reasoning](https://arxiv.org/abs/2603.02112) (2026), [ARCHER](https://arxiv.org/abs/2611.18494) (2026), [All Roads Lead to Rome](https://arxiv.org/abs/2509.12908) (2025), and [When Small Models Are Right for Wrong Reasons](https://arxiv.org/abs/2601.00513) (2026). See also `docs/SHORT_TO_LONG_RESEARCH_REVIEW.md`.

---

## 3. Refined Methodology Blueprint

The pipeline uses a unified graph, independent confidence signals and a partial trace when it stops. Section 46 defines the primary policy as stopping and explaining.

### End-to-End Flow

1. **Step-by-step translation to Unified IR (`0.8B` LoRA translator).**
   - Translate each sentence/question into typed IR lines (`quantity`, `kinship`, `property`, `rule`, `hop`, `parameter`, `none`) tied to their source sentence index (`src/slm_decomposition/unified.py`).
   - Where text follows regular patterns (e.g., CLUTRR), rules-first with neural fallback remains an optional fast path (already validated in `HY` / `R2`).

2. **Translation verification.**
   - **Tier 0:** Check types, references, and the required graph shape where applicable.
   - **Tier 1:** Compare code-based word and span matching with the model-based support check.
   - **Tier 2:** Record the translator’s own score, a second seed’s cross-score and an independent verifier’s score as separate arms.
   - Use the checks to score, stop and explain. Keep the generated candidate available in the trace.

3. **Deterministic Graph Construction (code).**
   - `unified.py:build()` constructs the DAG $G = (V, E)$ deterministically from the IR lines. Each node $v \in V$ records its operation, parent inputs, source sentence provenance, and whether `formal` is `True` or `False`.

4. **Topological child-problem solving with node confidence.**
   - Traverse $G$ in topological order, filling intermediate values on nodes/edges:
     - **Formal nodes:** The hybrid arm executes code. A separate learned-execution arm uses the neural solver for arithmetic, kinship composition and rule application. Code checks the candidate relative to its supplied premises. The final formal merge and calculators use code. For ProofWriter and CLUTRR the builder uses rules to select the path, so learned execution is evaluated given that path.
     - **Reading nodes:** The 0.8B step solver reads filtered paragraphs and produces a short answer. Lexical support, own token probability, independent cross-scoring and a scoped verifier are separate signals. MedCalc uses neural extraction and a code calculator.

5. **Development calibration and early stopping.**
   - Compare a final-output score, a structural check, a weakest-node score and a two-boundary score. For the last, score each boundary by its weakest available signal and multiply the two minima.
   - The product ranks answers. Correlated node errors prevent interpreting a product of marginal scores as the probability the path is correct.
   - Fit thresholds on development groups for empirical error targets of 5%, 10% and 20%. Evaluate coverage and error on separate groups. Keep MathGAP renderings and ProofWriter questions from the same underlying problem together.
   - When a prefix fails the frozen policy, stop before solving its downstream steps and record the trigger. A full-execution control applies the same cutoff after the fact.
   - Return the partial trace with source links and the status of each completed step. Lexical support is evidence for inspection. Exact formal checks establish local consistency with the supplied premises.
   - Keep oracle repair and diagnostic retry experiments outside the primary stopping policy. A retry experiment would need a matched extra-call control.

   - Report wall time, tokens and calls. Early stopping saves downstream execution. This implementation generates the input translation before checking the prefix.

---

## 4. Do We Need a Dedicated LM Verifier? Scope for `U2`

**Principle:** Never pay for a neural verifier where Tier-0 code is exact, and never assume a trained LM verifier beats cross-scoring (`Lb`) without proving it head-to-head.

| Boundary / Step Type | Primary Check | Dedicated 0.8B Verifier Needed? |
|---|---|---|
| Graph structure & schema | **Tier-0 code** | G0 caught all 98 observed structural errors on its loose-wording panels |
| Formal child execution | **Tier-0 code** with a separate probability readout | Exact recomputation checks consistency with the supplied input |
| Semantic translation alignment (direction flips, paraphrases, coreference) | **Cross-scoring (`Lb_0.8b`)** vs. **Scoped 0.8B Verifier** | **Test head-to-head in `U2`** |
| Omission detection | **Scoped 0.8B verifier** | Test against cross-scoring and lexical checks |
| MuSiQue reading hops | **Cross-scoring vs. scoped verifier** | Test on aligned hop labels and report alignment coverage |
| MedCalc parameter relevance | **Cross-scoring vs. scoped verifier** | Evaluate extraction and calculator answer separately |

### Verifier training data

Section 46’s primary verifier retains gold and synthetic training. Vpw’s AUROC was 0.998 on synthetic edits, 0.823 on errors from translators and 0.963 for cross-scoring. U2 treats mined-error training as a separate exploratory arm.
- **`V-synth`:** trained only on gold lines/steps + code-made perturbations (direction flips, swapped names, dropped conditions, distractor-paragraph hop answers).
- **V-real:** Replace a capped share of synthetic pairs with real-error pairs from models trained on parent-disjoint training folds. Match example counts and training schedule with V-synth. Keep held-out candidate errors with unambiguous labels and report how many each task contributes.
- **Two-seed cross-scoring:** A second independently trained 0.8B adapter scores the same candidates. Report scoring passes and the additional adapter even though both seeds share one base model.

---

## 5. `U1 / U2 / U3` Experimental & Ablation Matrix

### Tasks (5 Task Families in One Unified IR)
- **Formal / Semi-formal:** MathGAP (`quantity`, loose F1/F2 wordings), CLUTRR (`kinship`, held-out wordings), ProofWriter NatLang (`rules`).
- **Real-world hybrid:** MedCalc-Bench Verified (`parameter` extraction from clinical notes + deterministic `calculator`).
- **Non-formal multi-hop (Hero ICML test):** MuSiQue-Ans (`hop` decomposition + `read` over 20 paragraphs). *(Optional `U3` generalization stretch: add **2WikiMultiHopQA** or **HotpotQA** using the exact same `hop` IR to show cross-dataset transfer on non-formal QA.)*

### Table A: Main System & Baseline Comparisons

U1 includes frozen MuSiQue arms, four task-specific translators and two execution arms. Whole-problem SFT and paper-specific replications are follow-up experiments. The matched post-hoc gate in U3 uses the same signals as the online policy.

| Arm | Translator | Graph / Executor | Solver | Confidence / Gate | What it tests |
|---|---|---|---|---|---|
| **B1: Frozen 0.8B CoT** | — | — | 0.8B CoT | Final-answer `P` | Lower bound |
| **B2: Frozen 4B CoT** | — | — | 4B CoT | Final-answer `P` | **Primary size bar** (e.g., 46.0% EM on MuSiQue D0) |
| **B3: End-to-End 0.8B SFT** | — | — | 0.8B SFT (whole-problem) | Final-answer `P` | Isolates value of constructive DAG vs. same-data whole-problem SFT |
| **B4: CGRiC-style Post-Hoc** | — | Post-hoc DAG on B2/B3 | — | Claim risk + abstain | Direct ICML 2026 baseline (constructive DAG vs. post-hoc on SLMs) |
| **B5: Logic-LM++ / VFR-LLM style** | 0.8B / 4B translator | Formal code + self-refine | Code only (N/A on MuSiQue) | Syntax check only | Isolates hybrid neural+code nodes & calibrated risk over formal-only self-refine |
| **Task-Specific 0.8B** | Per-task 0.8B | `unified.py` | Code for formal steps | Shared graph and checks | Measures the translation transfer gap |
| **Ours-Hybrid (`U1` + Code Exec)** | Unified 0.8B | `unified.py` | Code (`formal`) + Unified 0.8B (`read`) | Two-boundary calibrated gate | Measures a hybrid execution policy |
| **Ours-Neural (`U1` + Neural Exec)** | Unified 0.8B | `unified.py` | Unified 0.8B for learned child operations | Tier-0 `C` + Two-boundary gate | Tests learned child operations against exact execution on the same graph |

### Table B: Verification Signals and Stopping (`U2` on dev $\to$ frozen in `U3`)

Evaluate the scoring arms on identical U1 traces. Report full accuracy, AURC, error and coverage at dev-fixed thresholds, calibration error for raw scores, pointing eligibility and accuracy, and compute.

1. **Final-output score.** Use final answer probability for whole-question baselines, the last learned step for model execution, or the final available translation confidence for a code-only path.
2. **Tier-0 code only** (`K1–K4` + `C`)
3. **Tier-0 + Own `P`** (code + path-minimum translator/solver token probability)
4. **Tier-0 + Self-Review `R`** (negative control for self-review)
5. **Tier-0 + Two-Seed 0.8B Cross-Scoring (`Lb_0.8b`)**
6. **Tier-0 + Scoped 0.8B Verifier (`V-synth` vs. `V-real`)**
7. **Tier-0 and lexical support.**
8. **Two-boundary score and early stopping.** Compare online stopping with full execution at the same cutoff to measure work avoided.

### Table C: Explainability & Early-Stopping Diagnostics (Preserved & Expanded from Nov 22 Draft)

Separate four measurable properties rather than claiming "XAI" from readable graphs alone:

1. **Traceability:** Generated steps record the source indices of the IR lines they use (`unified.py:Line.source`).
2. **Verifiability:** Submitted-step validity (`C`) scored separately from final-answer accuracy.
3. **Faithfulness by intervention:** Measure answer changes after controlled on-path and off-path perturbations. Record whether the perturbation changed the graph. The expected off-path effect is a hypothesis.
4. **Human Utility & Early-Stopping Efficiency:**
   - **Pointing@1:** Report the hit rate and uniform chance over labelled on-path units, and the share of wrong items that can be attributed and scored.
   - **Oracle One-Step Repair Uplift:** Fraction of wrong/stopped items that become completely right when only the highlighted weakest node/sentence is corrected.
   - **Compute Saved by Topological Early Stopping:** Mean steps and tokens avoided by halting at step $t$ vs. running the full DAG and abstaining post-hoc.

---

## 6. Evaluation Rigor & ICML Go / No-Go Decision Gates

### Non-Negotiable Evaluation Standards (Carried Forward)
- **U3 freeze:** Record the policy, thresholds, checkpoints, data and code hashes before inference. Document how the holdout was held back, then evaluate the frozen policy once on it.
- **Multi-seed robustness:** Report multiple training seeds (at least 2–3 seeds for `U1`, which also supplies `Lb_0.8b`).
- **Honest denominator:** Unparseable outputs, failed graph construction (`no_chain`, `bad_reference`), and unanswerable early stops stay in the full-coverage denominator (never silently filtered out).
- **Full cost disclosure:** Report input/output tokens, retries, cross-scoring / verifier forward passes, wall-clock latency, and peak VRAM against matched-budget whole-problem baselines (including 4B CoT).
- **Zero-leakage practical framing:** Never claim neural arithmetic beats Python; demonstrate why formal nodes use Tier-0 code certification while messy text translation and non-formal reading hops test the value of the unified 0.8B model.

### Go / No-Go Gates Before Writing the ICML Paper

| Gate | Requirement | Decision if Missed |
|---|---|---|
| **Gate 1: Unification** | On matched dev items, compare the unified 0.8B with task-specific 0.8B baselines. A 1–2 point margin is a design target. | Inspect task-level negative transfer before confirmation. |
| **Gate 2: Non-formal solver** | On the same MuSiQue items, compare unified 0.8B with frozen 4B CoT on EM, F1, AURC and coverage at matched error. The existing 46.0% EM is a pilot reference and 52–55% is a design target. | Diagnose decomposition, paragraph retrieval and reading separately before a fresh evaluation. |
| **Gate 3: Verification signal** | Determine which signal improves error, coverage or pointing given its scoring cost. | Use the simplest supported policy. Report the synthetic-to-real comparison separately. |
| **Gate 4: Held-out reliability** | Report whether observed error stays near dev targets, with uncertainty and meaningful coverage. Compare online stopping with a matched full-execution gate. | Report calibration shifts and keep claims empirical. |

---

## 7. Open Questions for Teammate Discussion

1. **Non-formal benchmark breadth:** Should we add a second real-world multi-hop QA dataset (e.g., **2WikiMultiHopQA** or **HotpotQA**) to `U3` using the exact same `hop` IR, so the non-formal claim does not rest on MuSiQue alone?
2. **Verification scope:** Is the synthetic-only verifier plus cross-scoring sufficient for the main study, with the mined-error arm reported as a training ablation?
3. **MedCalc scope:** In `U1`, MedCalc currently has no neural solver steps (`make_u1.py` trains MedCalc in the translator only, executed by `calculator`). Should we keep MedCalc as a translation + code-calculator task, or split out subjective clinical criteria (risk/severity scores where MedCalc accuracy is ~53%) as explicit `formal: False` criterion nodes?
4. **Post-hoc baseline:** Should the paper include an independent reproduction of CGRiC’s information-lift procedure, or limit the first comparison to a matched post-hoc gate using the same signals?

---

## Implementation

[Part 10](../experiments/10-unified/README.md) documents the run order and analysis commands. U1 selects checkpoints by macro development accuracy. U2 fits per-task cutoffs on one partition of development groups and assesses them on another. U3 binds an explicit holdout to the selected policy and compares online stopping against full execution.

## Source Pointers

- Current project summary & full results: [`docs/SUMMARY.md`](SUMMARY.md), [`docs/REPORT.md`](REPORT.md)
- Detailed experiment plan (Parts 1–10, §46 Unified): [`docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md`](LEARNED_PIPELINE_EXPERIMENT_PLAN.md)
- Prior short-to-long literature review: [`docs/SHORT_TO_LONG_RESEARCH_REVIEW.md`](SHORT_TO_LONG_RESEARCH_REVIEW.md)
- Unified IR, graph builder, and executor: [`src/slm_decomposition/unified.py`](../src/slm_decomposition/unified.py)
- Unified `U0/U1` scripts, configs, and visualiser: [`experiments/10-unified/README.md`](../experiments/10-unified/README.md), [`experiments/10-unified/analysis/make_u1.py`](../experiments/10-unified/analysis/make_u1.py), [`configs/unified-translator.yaml`](../configs/unified-translator.yaml), [`configs/unified-solver.yaml`](../configs/unified-solver.yaml)
