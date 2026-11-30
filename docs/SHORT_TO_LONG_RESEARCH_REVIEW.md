# Short-to-Long Reasoning in Small Language Models: Research Review

**Review date:** November 21, 2026 (project evidence updated November 22, 2026)  
**Status:** Literature synthesis and proposed research agenda; no new model experiments were run for this review. The November 22 update re-checks Sections 5–7 against the cleaned `SLMsDecomposition` repository (commit `171d05e`) and the November 22 manuscript revision. The literature search was not repeated.

## 1. Main conclusion

The topic is important, but the broad idea is already crowded. Several papers explicitly train on easier or shorter computations and generalize through recursion, rule following, or external execution. The strongest opportunity is more specific:

> Determine what makes short computations compose reliably, predict where reliability breaks, and develop a method that extends that limit under small-model resource constraints.

The recommended framing is to make reliable state transfer the central problem, short-only fine-tuning the constraint, and small-model deployment the practical test. Model-generated checkers and explainability should support this claim after its underlying reliability mechanism is established.

This report accompanies the [refined feedback draft](NEXT_STEP_FEEDBACK_DRAFT.md). The [evidence ledger](short_to_long_literature/evidence.csv) records individual claims, limitations, reading depth, and implications. The [search log](short_to_long_literature/search_log.json) records queries, exclusions, deduplication, and the scoring definition.

## 2. Scope and interpretation

This was a bounded online literature review through November 21, 2026, not an exhaustive systematic survey. Thirty-three relevant studies were retained. Some received primary metadata and abstract screening; selected methods, results, and appendices were inspected for closer competitors. Read depth is explicit in the ledger. None of the external experimental results was independently replicated.

Three meanings of length must remain separate:

- **Reasoning depth:** more dependent computational or logical steps.
- **Input length:** more source tokens, relevant or irrelevant.
- **Generated trace length:** more output tokens, which need not represent more useful computation.

The current main experiment concerns dependent computation depth, implemented through repeated short calls. Cross-difficulty generalization is also broader than length generalization: difficult questions may require new knowledge or skills rather than more repetitions of familiar steps.

The relevance percentages below are subjective topic-overlap judgments, in five-point increments. **100% means the same combination of a compact model, short-only fine-tuning, unseen longer computations, and reliable composition.** They are not paper-quality scores, replication confidence, or award probabilities. No exact 100% match was identified. Publication labels are recorded in the ledger; preprint claims should not be treated as independently confirmed findings.

## 3. Rated references

### 3.1 Closest references: 80–95% relevance

| Paper | Year | Relevance | Source-supported overlap | Difference or limitation |
|---|---|---:|---|---|
| [Language Model Harnesses Can Be Compositional Generalizers](https://www.alphaxiv.org/abs/2611.harness-cg) | 2026 | **95%** | Short-task training transfers through recursive harnesses to longer tasks and other domains. | Larger models and RL; not the same compact-model SFT or handoff-verification experiment. |
| [Recursive Models for Long-Horizon Reasoning](https://arxiv.org/abs/2603.02112) | 2026 | **95%** | Recursive models use isolated contexts; experiments include Qwen2.5-3B SAT fine-tuning and length-OOD Go. | SAT and Go use different model regimes; computational expressivity does not guarantee learned reliability. |
| [Case-Based or Rule-Based: How Do Transformers Do the Math?](https://arxiv.org/abs/2402.17709) | 2024 | **90%** | Rule-Following Fine-Tuning improves arithmetic length extrapolation. | Rule-based single-task setting; not a checked multi-call handoff study. |
| [Beyond Single-Task: Robust Multi-Task Length Generalization for LLMs](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3c7435bc2086a5fe2421dfd1dfc6e407-Abstract-Conference.html) | 2025 | **90%** | Meta-RFFT studies cross-task length generalization across 86 tasks. | Extensive multi-task training and different model scales; no identical reliability interface. |
| [TD-Grokking: Learning from Zero-Reward Problems by Training-Time Decomposition](https://arxiv.org/abs/2606.09883) | 2026 | **85%** | Training on root-derived verifiable subproblems can recover some unsolved roots; mixed training is stronger overall. | RL rather than pure SFT; root recovery is not universal and requires construction/validation costs. |
| [LADDER: Self-Improving LLMs Through Recursive Problem Decomposition](https://arxiv.org/abs/2503.00735) | 2025 | **85%** | Recursive easier variants and verified learning improve compact-model integration performance. | Changes curriculum and uses RL/test-time learning; not a frozen short-only SFT depth test. |
| [Exploring Length Generalization in Large Language Models](https://arxiv.org/abs/2207.04901) | 2022 | **85%** | Naive fine-tuning and scratchpads show length-generalization failures; prompting combinations can help. | Different tasks and scales; not the same small-model controller. |
| [Decomposed Prompting: A Modular Approach for Solving Complex Tasks](https://arxiv.org/abs/2210.02406) | 2023 | **85%** | Modular prompting supports recursive subproblems and symbolic handlers. | Primarily prompting rather than short-only compact-model fine-tuning. |
| [Least-to-Most Prompting Enables Complex Reasoning in Large Language Models](https://arxiv.org/abs/2205.10625) | 2023 | **85%** | Sequentially solving simpler subproblems enables easy-to-hard compositional transfer. | Few-shot prompting with large models; not SFT with checked state. |
| [ARCHER: From Rationale Imitation to Executable Reasoning in Small Language Models](https://arxiv.org/abs/2611.18494) | 2026 | **85%** | Typed action traces combine compact-model training, calculator execution, verification, and RL. | Does not isolate strict short-to-long depth transfer; reported results are not independently replicated here. |
| [Recursive Language Models](https://arxiv.org/abs/2512.24601) | 2025/26 | **85%** | Programmatic context access and recursive calls support long tasks; includes an 8B SFT model. | Long-context task processing is not identical to sequential reasoning depth. |
| [Teaching Algorithmic Reasoning via In-context Learning](https://arxiv.org/abs/2211.09066) | 2022 | **80%** | Explicit skills can be accumulated, composed, and used as tools through prompting. | In-context learning rather than compact-model SFT. |
| [MathGAP: Out-of-Distribution Evaluation on Problems with Arbitrarily Complex Proofs](https://arxiv.org/abs/2410.13502) | 2025 | **80%** | Controlled proof depth, width, nonlinear structure, and premise order expose generalization limits. | A generator/evaluation framework rather than a short-to-long training method. |
| [The Unreasonable Effectiveness of Easy Training Data for Hard Tasks](https://aclanthology.org/2024.acl-long.378/) | 2024 | **80%** | Easy supervision often recovers much of hard-task performance under the studied hardness definitions. | Difficulty differs from sequential depth; relies on pretrained capabilities. |
| [Revisiting Generalization Across Difficulty Levels: It's Not So Easy](https://aclanthology.org/2026.eacl-long.330/) | 2026 | **80%** | Fine-grained model-derived difficulty bins reveal limited and inconsistent cross-difficulty gains. | Different difficulty measure and settings from depth-based chains. |
| [THREAD: Thinking Deeper with Recursive Spawning](https://aclanthology.org/2025.naacl-long.427/) | 2025 | **80%** | Recursive child threads return only information needed by the parent. | Prompted recursive inference rather than short-only compact-model SFT. |
| [Easy-to-Hard Generalization: Scalable Alignment Beyond Human Supervision](https://arxiv.org/abs/2403.09472) | 2024 | **80%** | Process evaluators trained with easy supervision can guide harder-task generation or selection. | Hard-task candidate evaluation/RL differs from only training short solver traces. |

### 3.2 Supporting references: 60–75% relevance

| Paper | Year | Relevance | Source-supported overlap | Difference or limitation |
|---|---|---:|---|---|
| [ADaPT: As-Needed Decomposition and Planning with Language Models](https://aclanthology.org/2024.findings-naacl.264/) | 2024 | **75%** | Decomposes recursively when execution fails and adapts to model capability. | Interactive agent tasks; no matched short-only SFT setup. |
| [Teaching Small Language Models to Reason](https://aclanthology.org/2023.acl-short.151/) | 2023 | **75%** | Distills teacher-generated reasoning into smaller students. | Does not directly isolate unseen reasoning depth. |
| [Faithful Chain-of-Thought Reasoning](https://aclanthology.org/2023.ijcnlp-main.20/) | 2023 | **75%** | Separates natural-language translation from symbolic execution to expose answer computation. | Execution faithfulness does not establish the correctness of language formalization. |
| [What Algorithms can Transformers Learn? A Study in Length Generalization](https://arxiv.org/abs/2310.16028) | 2024 | **75%** | Relates algorithmic length generalization to short RASP-style programs and representation. | Algorithmic inductive-bias analysis rather than compact-model tool orchestration. |
| [Complexity Agnostic Recursive Decomposition of Thoughts](https://arxiv.org/abs/2601.04210) | 2025/26 | **75%** | A small complexity estimator guides recursive decomposition and thought allocation. | No strict short-only training-to-long test; bibliographic metadata needs cleanup. |
| [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/abs/2112.00114) | 2021 | **70%** | Intermediate-step supervision supports multi-step computation and program execution. | Does not establish reliable extrapolation across arbitrary task lengths. |
| [Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381) | 2024 | **70%** | Formatting and intermediate steps improve arithmetic learning but length extrapolation remains difficult. | Models trained from scratch; not general pretrained SLMs. |
| [PCRLLM: Proof-Carrying Reasoning with Large Language Models under Stepwise Logical Constraints](https://arxiv.org/abs/2511.08392) | 2025 | **70%** | Explicit premises, rules, and conclusions enable stepwise logical checking. | Formal logical validation rather than short-chain SFT length transfer. |
| [Can an Easy-to-Hard Curriculum Make Reasoning Emerge in Small Language Models? Evidence from a Four-Stage Curriculum on GPT-2](https://arxiv.org/abs/2505.11643) | 2025 | **70%** | A staged curriculum studies sample efficiency in a 124M model and reports limitations in final-answer success. | Progressively harder training differs from exclusively short-task supervision. |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) | 2023 | **65%** | Compares process and outcome supervision and releases step-level feedback. | Not a short-to-long compact-model composition study. |
| [Solving math word problems with process- and outcome-based feedback](https://arxiv.org/abs/2211.14275) | 2022 | **65%** | Similar final-answer performance can conceal large differences in reasoning-step correctness. | Natural-language math feedback rather than depth extrapolation. |
| [PAL: Program-aided Language Models](https://proceedings.mlr.press/v202/gao23f.html) | 2023 | **65%** | Language models generate programs and delegate computation to an interpreter. | Not primarily short-supervision generalization. |
| [Enhancing the Reasoning Capabilities of Small Language Models via Solution Guidance Fine-Tuning](https://aclanthology.org/2025.coling-main.609/) | 2025 | **65%** | Small models learn semantic/logical solution guidance distinct from detailed computation. | No controlled unseen-depth claim in the screened abstract. |
| [Algebraic Decomposition Theory for Transformer Length Generalization](https://arxiv.org/abs/2608.13433) | 2026 | **60%** | Characterizes regular-language length generalization through algebraic decomposition. | Formal-language theory, not natural-language SFT or checked multi-call reasoning. |
| [GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models](https://arxiv.org/abs/2410.05229) | 2025 | **60%** | Template and numeric perturbations expose mathematical reasoning brittleness. | Evaluation critique rather than a short-to-long training method. |
| [Small Language Models Fine-tuned to Coordinate Larger Language Models improve Complex Reasoning](https://aclanthology.org/2023.emnlp-main.225/) | 2023 | **60%** | Trains a smaller decomposer to coordinate a larger solver. | Depends on a larger solver and does not match standalone SLM deployment. |

## 4. Findings that change the novelty assessment

### 4.1 Short-task training plus recursive transfer is close prior work

*Language Model Harnesses Can Be Compositional Generalizers*, submitted November 20, 2026, explicitly reports short-task training transferring to tasks 2–64 times longer through recursive harnesses. Its larger-model and RL setting differs from this project's compact-model SFT constraint. Nevertheless, a generic claim that decomposition enables short-to-long transfer is insufficiently differentiated. These are author-reported preprint results, and the full manuscript was not reviewed here. [Primary abstract](https://www.alphaxiv.org/abs/2611.harness-cg)

The project's November 22 manuscript now cites this paper and *Recursive Models for Long-Horizon Reasoning*, and states that its contribution is the checked handoff rather than the split itself.

### 4.2 Recursion, supervision, and small models already occur together

*Recursive Models for Long-Horizon Reasoning* fine-tunes Qwen2.5-3B on recursive SAT traces using easy/medium training instances with at most 15 variables. A separate Go experiment trains a small model from scratch and explicitly tests shorter-to-longer trace transfer. The two experiments use different model regimes; they should not be collapsed into one result. Its theory of computational power is also distinct from a guarantee that a learned solver remains reliable. [Methods and appendix](https://arxiv.org/html/2603.02112v2)

### 4.3 Rule-following is an important short-to-long SFT baseline

RFFT studies arithmetic length extrapolation from short examples using explicit rules. Meta-RFFT extends this direction to cross-task transfer across 86 tasks and uses a substantially larger training investment than the present study. Both matter when evaluating whether the project's improvement is specific to its handoff design or obtainable through better local supervision. [RFFT](https://arxiv.org/abs/2402.17709), [Meta-RFFT](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3c7435bc2086a5fe2421dfd1dfc6e407-Abstract-Conference.html)

### 4.4 Learning subskills does not guarantee learning their composition

TD-Grokking reports some recovery of difficult roots after subproblem-only training, but mixed root/subproblem training is stronger overall. Its analysis identifies planning and recomposition as further requirements. This motivates an explicit children-only versus joint-training comparison; it does not establish that every task requires long-root supervision. [Analysis](https://arxiv.org/html/2606.09883v1)

### 4.5 Typed traces and external verification are established ingredients

ARCHER combines compact-model training, executable action traces, calculator observations, verification, and RL. Proof-carrying reasoning and faithful executable reasoning have additional precedents. A new contribution must establish what the proposed interface or training changes accomplish, rather than relying on the presence of types, citations, or a checker alone. [ARCHER](https://arxiv.org/abs/2611.18494), [PCRLLM](https://arxiv.org/abs/2511.08392), [Faithful CoT](https://aclanthology.org/2023.ijcnlp-main.20/)

### 4.6 Positive and negative easy-to-hard findings coexist

Hase et al. report strong transfer from easy supervision under their studied hardness definitions. Kordi et al. report limited and inconsistent cross-difficulty gains using finer-grained model-derived difficulty bins. These findings use different operational definitions and settings. The project should define depth directly, seek failure cases, and avoid treating easy-to-hard generalization as a universal property. [Positive evidence](https://aclanthology.org/2024.acl-long.378/), [Counterevidence](https://aclanthology.org/2026.eacl-long.330/)

## 5. Assessment of the current project

### Evidence status

The first repository review, of the earlier DJWCB repository at `9a29f53`, verified bundled data counts and hashes and ran six passing tests. The project now lives in the cleaned `SLMsDecomposition` repository (package `slm_decomposition`, commit `171d05e`). Its bundled data are unchanged, and all 10 current tests pass with the pinned PyTorch 2.14.1 and Transformers 5.20.1.

The repository now commits aggregate results in [`experiments/0-original-study/results/mathgap.json`](../experiments/0-original-study/results/mathgap.json), with the archived adapter's SHA-256 and hashes of the source aggregates. They cover the core panel, endpoint readout, latency replay, and the Compact-without-feedback replay, and their counts match the manuscript. It also includes an archived [learned-routing pilot](../experiments/0-original-study/results/learned-routing-pilot.md) and an optional verified-carry arm (`evaluation.verified_compact`) with no archived full-panel results. Adapter weights and item-level predictions remain outside Git, so accuracies still cannot be recounted from individual predictions. The manuscript's follow-up experiments (in `Temp_ECE285/`, outside this repository) remain manuscript-reported evidence without released implementations. This review did not rerun training or inference.

### Most informative achievements

- Nested Compact solves 1,012/1,024, or 98.83% after rounding (archived).
- Nested children produce 2,018/2,048 correct endpoints versus 1,848 for flat children. Direct arithmetic on those endpoints solves 994 versus 832 parents, localizing much of the improvement before final merging (archived).
- Compact without feedback solves 994 parents, while Full without feedback solves 987 (archived). Their existence addresses an earlier missing comparison; the Compact condition was post hoc.
- On the selected 128-parent corrupted-feedback panel, Full falls from 126 to 121 correct answers and Compact from 128 to 93. This supports redundancy under that intervention, not universal robustness or faithful internal reasoning.
- Checking the carry before the next call: citation replay recovers 2,040/2,048 midpoints, and 11 disagree with the generated carry. Substituting the checked values raises endpoint readout from 994 to 1,005 and repairs three of four wrong Compact answers among those parents. Seven wrong carries lacked sufficient citations.
- Suffix calls given only local premises and the named carry match or beat calls given earlier history: 63/64 versus 58/64, and 24/24 versus 19/24 on a fresh 16-update pilot without a flat baseline. Both samples are small.
- On 128 eight-update operands, flat, 2+6, 4+4 and 6+2 calls recover 121, 126, 125 and 121 endpoints, so no best split position is identified.
- The strongest reported free-text control gains only one GSM8K answer and no SVAMP answers from child assistance; a weaker guarded control gains 13 GSM8K answers and one on SVAMP. This is important evidence limiting broad usefulness claims.
- Learned routing is so far negative. In the archived pilot, Qwen3.5-4B produced no complete route on 36 fresh counting problems, and FinQA model programs were rarely executable and never correct.

See the manuscript's `results.tex` and `appendix.tex` (protocol, diagnostics, and follow-up controls).

## 6. Evaluation against an exceptional-paper standard

Awards are unpredictable. The following is an assessment of scientific contribution, not an award forecast or a numerical quality ranking. Exceptional papers can succeed through different combinations of conceptual, methodological, theoretical, or empirical contributions; not every project needs all of them.

| Aspect | Current assessment | What would substantially strengthen it |
|---|---|---|
| Topic | Important, with strong resource-constrained deployment motivation; broad formulation has limited novelty | A precise unresolved question about reliable composition under bounded model capacity |
| Methodology | Useful controlled pipeline and shared weights; substantial dependency structure is supplied by code, and model-generated routes have so far failed | A transferable mechanism and clear accounting of learned versus programmed capabilities |
| Achievements | Strong within-setting improvements, archived aggregate results, and useful diagnostics including small carry and context replays | Item-level replayable artifacts, fresh confirmation, stronger baselines, and seed robustness |
| Generality | Main result is concentrated in a fixed additive grammar; strongest free-text controls show little added benefit | Another qualitatively different task family and end-to-end language robustness |
| Explainability | Provenance and correction are inspectable; faithful use remains unresolved | Intervention evidence, proof-validity measurements, and human debugging benefits |
| Efficiency | Compact improves accuracy at extra cost over Direct | Better accuracy–latency–memory tradeoffs against strong single-call and executable baselines |

The current work is a promising controlled empirical study. It is not yet evidence of a general solution to reliable long reasoning, and the available evidence does not justify an award-level claim.

The strongest candidate central finding is:

> Short-call competence alone does not determine long-task reliability; the distribution and validation of intermediate states determine how far composition remains useful.

This is a hypothesis. A compelling paper would explain the phenomenon, predict failures on unseen depths, and demonstrate a method that changes those outcomes. Another high score on a completely parseable grammar would not suffice. Nor would a basic independent-error model or elementary union bound alone provide a substantial theoretical contribution.

## 7. Prioritized actions

| Priority | Action | Deliverable and decision |
|---|---|---|
| P0 | Establish a reproducible, competitive starting point | Publish item-level predictions and follow-up implementations; recount current results; document differences from recursive SFT, RFFT, and executable reasoning |
| P1 | Measure the depth at which reliability breaks | Train only through depth four; test fresh depths 8, 16, 32, and 64, including unequal chains, with flat baselines and an eight-update adapter control; plot accuracy and cost. The released controller accepts only eight-update operands and needs generalizing first |
| P2 | Identify the source of failure | Extend the small verified-carry and context replays: reuse identical upstream generations; add perturbed and gold carries and source-hidden mergers; separate state errors, continuation errors, and merger repair |
| P3 | Test one method targeting the measured failure | Compare ordinary short-trace training with explicit boundary-state supervision and realistic corrupted-carry examples, under controlled budgets |
| P4 | Separate verification from answer reconstruction | Compare no feedback, error-only checks, and numeric correction; measure incorrect acceptance, coverage, retries, and full cost |
| P5 | Test transfer beyond one grammar | Add one different dependent-computation task and paired language variations; include routing failures in system-level results |
| P6 | Establish the small-model advantage | Confirm the key contrast at 2B (configuration documented in the README, no results yet) and 4B before expanding to 0.8B and another architecture |
| P7 | Develop explanation and application claims | Evaluate source fidelity, causal dependence, and human error localization before domain-specific claims |

Do not start with an exhaustive model-size sweep. First identify a failure mechanism worth fixing. Otherwise additional models may reproduce a known decomposition benefit.

For the first depth study, control numeric magnitude and language variation so depth effects are not confounded with unfamiliar values or parsing errors. Expose language variation in a subsequent paired panel. Correct carries are diagnostic upper bounds, not deployable inputs. When testing source-hidden mergers, distinguish inability to repair from failure to use the supplied state.

The proposed boundary-state training change is a candidate method, not an established novelty claim. Types and error-aware supervision have precedents; its significance depends on a distinctive, controlled effect.

**Decision gate:** if the improvement disappears against a matched-budget recursive or executable baseline, revise the claim before broadening the study. If a real depth-related failure remains, choose one intervention and confirm it rather than combining every proposed direction.

## 8. Important and plausibly reachable milestones

These are proposed milestones, not forecasts or established achievements.

| Milestone | Proposed success condition | Scientific value |
|---|---|---|
| Reproducible short-to-long transfer | Meaningful gains at 4–8 times training depth on fresh problems across seeds and strong controls | Establishes extrapolation beyond the current two-segment experiment |
| Predictive account of failure | Short-call and handoff measurements predict longer-depth performance better than a naive independent-error model | Provides an explanation useful beyond one pipeline |
| Reliable acceptance with useful coverage | A bounded verification/retry policy reduces wrong accepted answers while retaining substantial coverage and disclosing full cost | Makes reliability a measurable tradeoff |
| Compact-model deployment advantage | A smaller composed model beats a larger Direct model under a stated memory or latency constraint on multiple task families | Establishes why model size matters |
| Auditable reasoning benefit | Exposed evidence improves error detection/correction without presenting invalid steps as verified reasoning | Gives explainability an operational purpose |

As an illustration, with independent 99%-reliable handoffs, the probability that all 64 are correct is approximately 53%. This is not a prediction of the current system: final answers may recover or cancel errors, and real errors are correlated. The research challenge is to characterize and change that accumulation at practical cost, not to assume local accuracy implies global reliability.

## 9. Recommended scope

Keep the central story focused on reliable state transfer under short-only training. Use an initial staged study to establish the failure curve, identify its cause, and test one remedy. Add another task family and the smallest model set needed for confirmation. Broader graph structures, generated verification, and human-facing explanation are follow-on work unless the first results make them essential to the main claim.

No new model experiments were run while preparing this report. The milestones and interventions above remain proposals, except where Section 5 notes a small manuscript replay.
