# Next-Step Feedback Draft

**Date:** November 21, 2026 (updated November 22, 2026)  
**Status:** Research discussion draft. Small-scale versions of some proposed diagnostics have since appeared in the manuscript (Section 3); the full proposed experiments have not been run.

This document consolidates the two rounds of feedback, Shuoqi's responses, and the subsequent online literature review. It distinguishes verified repository checks from manuscript-reported model results and proposed experiments. The companion [research review](SHORT_TO_LONG_RESEARCH_REVIEW.md) contains all 33 rated references, the competitive assessment, and the reasoning behind the priorities below.

The November 22 update re-checks the draft against the cleaned `SLMsDecomposition` repository (commit `171d05e`), which replaces the earlier DJWCB repository, and against the November 22 manuscript revision.

## 1. Overall assessment and revised research direction

The current evidence supports a specific finding: a small model trained on short arithmetic computations can perform substantially better on longer chains when a controller organizes the computation into short calls with explicit intermediate quantities.

The result does not, by itself, establish learned decomposition, broad reasoning generalization, faithful explanations, or practical superiority over a deterministic solver. Those require separate evidence.

A stronger central question, refined after the literature search, is:

> Under short-only fine-tuning, what determines the depth at which a small model's composed computations become unreliable, and which state-transfer and verification choices extend that depth at practical cost?

Make reliable state transfer the central problem, short-only fine-tuning the constraint, and small-model deployment the practical test. Carry handling, feedback, and evidence representation should explain the mechanism. Joint training and smaller-model comparisons test its scope. Explainability and model-generated checkers are supporting directions rather than independent claims that must all be pursued at once.

The broad claim that short-task training plus decomposition enables longer reasoning is already close to existing work. The opportunity is to explain and improve reliability across repeated boundaries, rather than to claim decomposition or short-to-long transfer itself as new.

### Operational definitions and primary hypothesis

- **Long reasoning:** more dependent computational or logical steps. Input-token count and generated explanation length are separate variables.
- **Short-only supervision:** fine-tuning examples stay within a declared depth bound. Disclose any longer examples used to train planners/verifiers, choose checkpoints, or tune the method. This does not imply that the pretrained model never encountered longer reasoning.
- **Reliable composition:** correctness is evaluated across increasing depth, including failures, routing coverage, incorrect acceptance, retries, and cost. High local accuracy alone does not establish this property.
- **Programmed versus learned structure:** disclose the roles of parsing, ordering, splitting, checking, and execution. A controller-supplied decomposition is not evidence that the model learned to discover it. The repository's archived [learned-routing pilot](../experiments/0-original-study/results/learned-routing-pilot.md) is negative so far: Qwen3.5-4B produced no complete route on 36 fresh signed counting problems (14/36 schema-valid), and the Qwen planner produced no usable route on a 12-problem panel. The same adapted children solved 24/24 endpoints when the route was supplied.

**Primary hypothesis:** intermediate-state errors and distribution shifts explain an important part of reliability loss as the number of composed calls grows; training and verification targeted at those states can extend the useful depth range without long-task fine-tuning.

This is a hypothesis to test, not a conclusion of the current experiment. A meaningful result must survive strong recursive, rule-following, and executable baselines. Failure of the hypothesis is also informative if the experiment identifies another cause.

### Evidence and revisions to the initial feedback

The first review examined the earlier DJWCB repository at commit `9a29f53`, its README, implementation, and bundled data. Dataset counts and documented hashes were verified, and all six tests then in the repository passed.

The November 22 check covered the cleaned `SLMsDecomposition` repository at `171d05e`. The package is now `slm_decomposition`, and the bundled data are unchanged (512 training parents, 1,024 inputs and references). All 10 current tests pass with the pinned PyTorch 2.14.1 and Transformers 5.20.1. The repository now commits aggregate results in [`experiments/0-original-study/results/mathgap.json`](../experiments/0-original-study/results/mathgap.json), including the archived adapter's SHA-256 and hashes of the source aggregates. They cover the core panel, endpoint readout, 24-question latency replay, and the Compact-without-feedback replay. Their counts match the README and manuscript. The README also reports that a fresh training run reproduced the training examples, token totals, and 336 optimizer updates, while its learned weights differed numerically. Adapter weights and item-level predictions remain outside Git, so accuracies still cannot be recounted from individual predictions.

The repository also adds an optional verified-carry arm (`evaluation.verified_compact`). Before the second chunk, it replaces a generated midpoint when the first chunk's own citations establish a different value. No full-panel results for this arm are archived.

The subsequent review read the manuscript (`Temp_ECE285/`, kept outside this repository). Its November 22 revision reports additional experiments that address several initial concerns:

| Initial concern | Additional evidence | Updated interpretation |
|---|---|---|
| The checker might explain most of the gain | Nested children yield 2,018/2,048 correct endpoints versus 1,848 for flat children; endpoint subtraction solves 994 versus 832 parents (archived in `experiments/0-original-study/results/mathgap.json`) | A substantial improvement occurs before checker-assisted merging |
| Compact lacked a no-feedback comparison | Compact without feedback solves 994/1,024; Full without feedback solves 987 (archived replay) | The missing comparison now exists, but was added post hoc |
| Full workings had no demonstrated advantage | Corrupted-feedback intervention on 128 selected parents: Full falls from 126 to 121, Compact from 128 to 93 (loss difference 23.4 points, 95% interval 15.6–32.0); only 12 of Compact's 35 errors copy the altered value | Full workings provide useful redundancy under this particular single-channel fault |
| Positive answers permit a direction shortcut | A separate signed panel (32 documents; 24 positive, 24 negative and 16 zero answers) exposes four absolute-value errors by native Full; executing the subtraction solves 32/32 | The main panel remains limited; the signed probe begins to address the issue |
| Transfer beyond the fixed grammar was unclear | BBH expressions and GSM8K/SVAMP comparisons are reported | Execution helps when operators are explicit; child assistance adds little under the strongest free-text control |
| The split position was arbitrary | On 128 eight-update operands, flat, 2+6, 4+4 and 6+2 calls recover 121, 126, 125 and 121 endpoints | Splitting helps modestly at this depth; the probe does not identify a best split position |
| Bad carries pass forward unchecked | Citation replay recovers 2,040/2,048 midpoints; 11 disagree with the generated carry. Substituting them raises endpoint readout from 994 to 1,005, and replayed Compact repairs 3 of the 4 wrong answers among those 11 parents (estimated 1,015 versus 1,012 overall) | Checking the carry before the next call helps on a small targeted set; seven wrong carries lacked sufficient citations |
| Child calls might need earlier history | Suffix calls with only local premises and the named carry score 63/64 versus 58/64 with earlier history; a fresh 16-update pilot gives 24/24 versus 19/24 | Compact local state appears sufficient, but both samples are small and the 16-update pilot has no flat baseline |
| A stronger whole-question control was missing | A three-sample Direct vote solves 103/128, versus 105 for greedy Direct and 126 for Nested Full, at about 2.5 times Full's generated tokens | Sampling does not close the gap on this subset |

Apart from the counts archived in `experiments/0-original-study/results/mathgap.json`, these are manuscript-reported results, not independently replayed findings from this review. Their implementations and run artifacts are not in this repository. The manuscript's protocol section still links its "core study repository" to DJWCB at `9a29f53` rather than this repository.

## 2. Data complexity and scalability

### Shuoqi's questions

- Which dimensions actually scale: statements, independent chains, entities, updates, or numeric magnitude?
- What changes when reasoning branches have unequal lengths?
- Should the model handle distractors, similar unseen templates, and slightly randomized inputs?

### Consolidated assessment

Scalability has several dimensions, each testing a different capability:

| Dimension | Capability tested | Suggested control |
|---|---|---|
| Updates per chain | Sequential computation and error accumulation | Hold grammar and numeric range fixed |
| Number of independent chains | Tracking and combining several quantities | Specify the final aggregation rule |
| Relevant entities | Entity binding and state tracking | Control arithmetic depth and naming |
| Irrelevant entities/statements | Relevance selection | Preserve the required proof and answer |
| Branching/shared dependencies | Composition of dependent subproblems | Introduce graphs beyond independent paths |
| Numeric magnitude/digits | Arithmetic and numeric representation | Hold graph structure fixed |
| Wording and sentence order | Language robustness | Use paired variants of the same underlying problem |

For independent chains with depths `d_i` and `D` distractors, the statement count is `S = sum(d_i + 1) + D`. A larger `S` does not necessarily imply deeper reasoning.

The main panel contains two independent eight-update chains per problem, with a common grammar and positive final answers. Of the 512 training parents, 256 contain four updates on one side and 256 contain two updates on each side. Splitting evaluation chains into four-update segments therefore produces training-like local computations. This is a legitimate test of composition, but not evidence that an individual call handles much deeper reasoning. The manuscript's scope section now acknowledges this: the flat child exceeds the training depth, and an eight-update adapter would test depth-matched training.

The task family can scale in principle. The released controller is more restrictive: `CHUNK_UPDATES = 4` in `src/slm_decomposition/routing.py`, and its nested route rejects any operand path that does not contain exactly eight updates. The manuscript's 16-update pilot therefore falls outside the released pipeline. Its initial extension should support a depth sweep with a fixed maximum segment size, before adding unrelated complexity dimensions.

### Recommended extensions

1. Hold training depth at four updates per operand and evaluate fresh problems at depths 8, 16, 32, and 64, using bounded-length chunks and a shorter final chunk where needed. These are proposed evaluation points, not demonstrated capabilities. The manuscript's 24-operand pilot at 12 and 16 updates (24/24 with local context) is a first data point, but it has no flat baseline and stops before the parent merger.
2. Compare `(8,8)`, `(4,12)`, and `(2,14)` to hold total updates fixed while changing branch imbalance. Separately compare problems with equal maximum depth but different total work.
3. Treat unequal independent chains and shared/branching dependencies as different extensions.
4. Add paired paraphrases, reordered premises, unseen names, and distractors with unchanged reference answers.
5. Expand the direction test so correct answers cannot be obtained by always taking an absolute difference.

Language robustness must be measured end to end. The current parser/controller can reject paraphrases, different units, and extra disconnected components before the model gets an equivalent structured task. The manuscript reports that the two-chain controller matched none of the original GSM8K or SVAMP questions. Compare an oracle-structure condition with a fully inferred-structure condition to separate language/routing failures from computation failures. Count unsupported routing as a system failure rather than silently excluding it.

For the first depth study, control numeric ranges and wording so a performance decline is not misattributed to depth when it comes from unfamiliar state values or parsing. Test those shifts separately afterward. Keep final answers, endpoint correctness, and all-intermediate-state correctness distinct: errors can propagate, cancel, or be repaired.

## 3. Methodology: what produces the improvement?

### Why does Nested Full without feedback outperform Review?

The likely explanation combines shorter computation, training-matched segment lengths, fewer simultaneously relevant entities, and explicit external state. Review still revisits a long solution and may preserve or introduce errors in its draft.

The archived endpoint results strengthen this explanation: direct subtraction of nested endpoints solves 994 parents before any merger, compared with 832 from flat endpoints. However, shorter context, extra calls, and generated carries change together, so the individual causes remain unresolved. Because flat children run eight updates against four seen in training, the comparison also mixes decomposition with staying inside the training depth.

"Without feedback" means no terminal checker feedback. Deterministic grouping, ordering, split locations, and source access remain available.

**Discriminating experiment:** compare one eight-update call with two four-update calls using generated, correct, and deliberately perturbed carries. Correct carries provide a diagnostic upper bound; perturbations reveal propagation, repair, or disregard of the carry. Separately audit Review for anchoring on bad drafts, new arithmetic errors, and formatting failures.

The November 22 manuscript covers part of this design on small samples. The split-position probe compares one eight-update call with 2+6, 4+4 and 6+2 splits using generated carries. In the 4+4 and 6+2 splits, none of the three and five wrong carries, respectively, was recovered in the suffix. The verified-carry replay substitutes source-checked carries on the 11 parents where they disagree. The context-scope replay crosses generated or verified carries with local or historical suffix context. Still missing are deliberately perturbed carries, a gold-carry upper bound on the full panel, an eight-update (depth-matched) adapter, and a Review error audit.

Extend this intervention across the depth sweep. Use short-call and handoff measurements to predict longer-depth performance on a separate panel. A predictive model should be compared against the naive independent-error forecast, which the manuscript's existing probe already reports as overoptimistic in absolute reliability. An elementary product of local success rates is not sufficient evidence of a general reliability theory.

### Checker power, feedback disclosure, and stored evidence

Shuoqi proposed a less powerful checker, minimal stored information, and a model-generated checker. These are related but distinct choices:

| Design choice | Alternatives |
|---|---|
| Internal capability | Validate submitted steps; reconstruct quantities from source citations |
| Feedback disclosure | None; pass/fail; failing step/error type; corrected numeric value |
| Retained evidence | Typed endpoint; citation references; complete derivation |

The current checker reconstructs supported quantities from cited premises. In a diagnostic, invalid working that cited every source statement still caused it to return the correct numeric answer on all 1,024 problems. The archived results agree: replaying only the cited premises solves all 1,011 parents with complete citations, and a whole-source interpreter (the `symbolic` arm) solves all 1,024 without model calls. This demonstrates its solving capability; it does not establish how often the archived model run relied on corrections. The checker uses public source facts, so this finding is not evidence of gold-label leakage.

The archived checker audit in the [learned-routing pilot](../experiments/0-original-study/results/learned-routing-pilot.md) shows how it behaves under insufficient evidence. On 2,048 terminal operand records, it accepted 2,015 supported values, corrected 18 contradicted values, and abstained on 15. When the cited anchor was omitted or contradicted, it abstained in every case rather than returning a value.

A powerful checker is legitimate in a hybrid system. Its contribution must be explicit and compared with simpler alternatives.

**First intervention:** retain the same internal checker and replay identical child outputs with no feedback, binary feedback, error-location/type feedback without corrected numbers, and numeric correction. The repository's `verified_compact` option already applies numeric correction at the carry rather than at the merger. Run it on the full panel so carry-level and merger-level correction can be compared.

**Second intervention:** build a verifier that validates the submitted derivation and rejects the first unsupported transition, without reconstructing a replacement endpoint from citations. This changes verification capability rather than merely hiding the answer.

Do not assume weaker feedback preserves accuracy. Prespecify an acceptable accuracy loss and test noninferiority, alongside false acceptance, false rejection, coverage, retries, and cost. Bound retries because repeated binary feedback can itself support answer search.

For continuation, `(holder, value, unit)` may be enough state in this grammar. For verification and explanation, that record alone is insufficient. Full provenance can remain available outside the active merger prompt. Compact active state and retained audit evidence need not have the same size.

### Model-generated checkers

Distinguish a natural-language critic from an executable verification specification. A critic may share the solver's mistakes. A generated specification is auditable, but must itself be tested on correct proofs, arithmetic errors, wrong entities, missing premises, and invalid citations.

Prefer generating and freezing a reusable verifier from task rules before evaluation. A per-question program that directly calculates the answer should be compared as a program solver. Generating the code with a model does not remove its external computational contribution.

## 4. Novelty, joint training, and explainability

### Shuoqi's proposed contributions

- Short-chain training that supports longer compositions of the same steps.
- Understanding how carries, evidence representation, and correction affect reliability.
- Joint training across roles.
- Explainable reasoning, motivated by constrained deployments such as medical and automotive systems.

### Recommended positioning

The latest search makes the overlap more concrete. Decomposition, short-to-long transfer, compact-model reasoning training, and executable verification already have substantial precedent. The strongest potential contribution is a controlled account of **when short computations compose successfully, why they fail with depth, and what information makes their handoffs reliable**.

| Close reference | Relevance to this topic | Consequence for the contribution |
|---|---:|---|
| [Language Model Harnesses Can Be Compositional Generalizers](https://www.alphaxiv.org/abs/2611.harness-cg), submitted November 20, 2026 | 95% | Explicit short-task training and longer-task transfer through recursive harnesses already exist; distinguish compact-model SFT and reliability |
| [Recursive Models for Long-Horizon Reasoning](https://arxiv.org/abs/2603.02112) | 95% | Recursion, supervised traces, and small models already occur together; compare a recursive SFT control |
| [Rule-Following Fine-Tuning](https://arxiv.org/abs/2402.17709) | 90% | Compare improved local supervision rather than only ordinary CoT |
| [Meta-RFFT](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3c7435bc2086a5fe2421dfd1dfc6e407-Abstract-Conference.html) | 90% | Cross-task length generalization is established competition; account for different training investments |
| [TD-Grokking](https://arxiv.org/abs/2606.09883) | 85% | Subproblem competence does not automatically produce the strongest root performance; isolate joint training |
| [ARCHER](https://arxiv.org/abs/2611.18494) | 85% | Typed executable traces and verification in SLMs are not sufficient novelty by themselves |

These are subjective topic-overlap ratings, not quality scores. The [full review](SHORT_TO_LONG_RESEARCH_REVIEW.md) distinguishes abstract screening, selected full-text review, and preprint status. None of these studies was independently replicated here.

The November 22 manuscript has adopted this positioning. Its discussion cites the harness and recursive-model papers for the view that decomposition helps by keeping each call near its training distribution. It states that its contribution is the checked handoff rather than the split itself.

| Candidate contribution | Current support | Missing evidence |
|---|---|---|
| Longer computation through repeated short calls | Strong result within the fixed grammar; 24-operand 16-update pilot | Fresh depths with flat baselines, unequal branches, additional models |
| Carry handling | Intermediate-value diagnostics, observed error propagation, and small verified-carry and context-scope replays | Deliberate carry perturbations, full-panel verified-carry run, and scaling with handoff count |
| Evidence/feedback interfaces | Paired Full/Compact comparisons and corrupted-feedback probe | Broader corruptions and fresh confirmation |
| Joint training | One shared adapter serves all roles | Matched-budget role-mixture ablations |
| Explainability | Source links and recoverable quantities | Submitted-proof validity, causal use, human utility |

Joint training should compare Direct-only, solving-plus-children, and the complete role mixture under controlled data and training budgets. Measure retention as well as target-task gains: the manuscript reports Frozen-to-Adapted Direct declines of 944 to 881 correct on GSM8K and 859 to 811 on SVAMP.

Choose one candidate intervention only after diagnosing failure. One option is short-trace training that explicitly supervises boundary states and responses to realistic corrupted carries. Compare it with ordinary short-trace training using matched examples and compute. Types and error-aware supervision are established ingredients; any novelty claim must rest on the distinctive behavior the intervention produces.

### Explainability requires more than readable workings

Separate four properties:

1. **Traceability:** values link to source evidence.
2. **Verifiability:** the submitted steps justify the claimed values.
3. **Causal dependence:** the final answer uses the intermediate information.
4. **Human usefulness:** readers can locate and repair mistakes.

The current citation-replay checker may establish a source-supported answer despite invalid submitted arithmetic. Source recovery and proof validity must therefore be scored separately.

Use intermediate-value interventions with and without source access at the merger. An unchanged answer with source access may reflect legitimate repair, rather than evidence that the child was ignored. Executable traces can establish that an output follows the displayed computation, while the language-to-computation translation still requires validation. Neither establishes a full explanation of the model's internal computation.

Medical and automotive applications motivate auditability and resource constraints. The arithmetic experiments do not establish clinical or driving-system validity. Human error-localization and correction studies are a more immediate explainability evaluation.

## 5. Usefulness and practical baselines

Shuoqi's proposed goals—messy-language handling, explainable steps, and capabilities beyond fixed algorithms—suggest this practical objective:

> Handle a wider range of language than a fixed parser while retaining reliable, inspectable computation when the operations are known.

The current whole-source deterministic solver answers all 1,024 main-panel problems correctly (the archived `symbolic` arm). The useful comparison is therefore not whether neural arithmetic beats deterministic arithmetic on this grammar. It is whether a model can interpret language and construct a reliable computation where a fixed parser fails.

A suitable architecture is:

`language → structured facts/dependencies → checked computation → answer with provenance`

Compare it with a fixed parser plus executor, a model-to-program solver, and strong whole-question controls. Preserve a clear boundary between semantic extraction errors and execution errors.

The manuscript's strongest free-text control leaves only one additional correct GSM8K answer and no additional SVAMP answers from child assistance. Under the weaker guarded control, child workings add 13 GSM8K answers (+1.26 points, 95% interval 0.19–2.33) and one SVAMP answer. The best GSM8K policy (958/1,029) remains below a separately GSM8K-trained Direct model (975) on the same questions. The archived learned-routing pilot points the same way: on 24 FinQA development questions, only 2 model programs were executable and none was correct, versus 4/24 for Direct. These results limit broad usefulness claims. Extra child calls should be justified by improved accuracy, error localization, or deployment cost.

## 6. Evaluation requirements

- Publish item-level final predictions, the adapter checkpoint, and receipts. Aggregate counts, the adapter hash, and source-aggregate hashes are now in `experiments/0-original-study/results/mathgap.json`. The implementations behind the manuscript's follow-up probes are not in this repository: corrupted feedback, split position, carry/context replays, Direct vote, BBH, signed panel, GSM8K/SVAMP, and the learned-routing pilot. Update the manuscript's repository link from DJWCB `9a29f53` to this repository.
- Preserve development/test separation; confirm post hoc findings on fresh problems.
- Report paired uncertainty and multiple training seeds. Item-level intervals do not measure retraining variability.
- Separate numerical correctness, format compliance, routing coverage, midpoint accuracy, endpoint accuracy, and final-answer accuracy.
- Report how often merging repairs wrong endpoints or damages correct ones.
- Test equivalence/noninferiority explicitly; a nonsignificant Full/Compact difference does not establish equal accuracy.
- Measure complete cost: input/output tokens, retries, verifier execution, latency distribution, peak memory, and energy when measured directly.
- Compare accuracy at matched deployment budgets, not only matched maximum output allowances.
- Include frozen and adapted decomposition controls to distinguish the benefit of the controller from the benefit of fine-tuning. Add rule-following SFT and a recursive SFT implementation where the task and available compute permit a fair comparison.
- Compare verifier-supported answers with submitted-proof validity. A source-supported result can coexist with invalid generated reasoning.
- Reserve fresh confirmation data for post hoc conditions and candidate interventions. Do not select the final method on the held-out depth sweep.

Nested Compact is more accurate but slower than Trained Direct in the archived warm replay (7.82 versus 6.29 seconds). It is faster and more accurate than Whole Review (12.64 seconds). State the comparator when making efficiency claims.

## 7. Smaller models and other architectures

Shuoqi proposed testing even smaller models and other SLM architectures. First establish the failure mechanism and one useful intervention on the current backbone. Confirm the key contrast at 2B and 4B, then expand to 0.8B and one conventional full-attention model alongside Qwen's hybrid architecture if the result survives. A broad size sweep should not precede the mechanism study.

The competing hypotheses are that smaller models benefit more from shorter calls, but produce less reliable carries, plans, and formats. The central measurement is the model-size/depth boundary at which decomposition becomes worthwhile.

The README now documents a Qwen3.5-2B configuration (checkpoint and pinned revision), but no 2B results are archived. The learned-routing pilot also tried SmolLM3-3B as a planner, which produced no usable routes (0/36).

Compare each model's Direct-to-decomposition improvement. Absolute differences across families also reflect pretraining, instruction tuning, tokenization, and adaptation, so they cannot isolate architecture alone. The current loader (`src/slm_decomposition/model.py`) explicitly uses `Qwen3_5ForCausalLM`; another architecture requires implementation changes. Adapter targets and trainable capacity also need review.

Compare smaller decomposed systems against larger Direct systems under latency and memory constraints. Fewer parameters do not guarantee a faster system when the method requires more calls.

## 8. Proposed direction: a learned decompose–verify–merge–evaluate pipeline

### Shuoqi's proposal

Fine-tune one small model for every role in a decompose–verify–merge–evaluate system. The roles are solving short logic chains, planning the decomposition, carrying it out, merging intermediate values with additional verification, and, if possible, evaluating a complete logic chain. Then test the system on the situations listed in Sections 2–7.

### Assessment

The direction builds on the strongest current evidence: better generated endpoints from shorter calls, checked carries, and sufficient compact local state. It also targets the main gap in Section 1: the controller, not the model, currently supplies the decomposition. It could become a substantial contribution, but not as "a complete system with every role learned." Three findings shape how it should be pursued:

- **Planning is the weakest learned component.** In the archived learned-routing pilot, Qwen3.5-4B produced no complete route on 36 counting problems. On a separate 12-problem panel, all 24 single-operand planner calls reached their 1,536-token cap, yet with a supplied route the adapted children solved 24/24 endpoints.
- **A learned evaluator competes with a strong deterministic checker.** Citation replay alone answers all 1,011 covered parents. A model-based evaluator may share the solver's mistakes (Section 3), so it must be measured against that checker, not only against no checking.
- **Combining decomposition, verification and training is not new by itself.** The harness, recursive-model and ARCHER papers (Section 4) already do this. The distinctive contribution would be measuring which learned component limits reliability, at what depth, and what restores it.

If every component is learned at once and end-to-end accuracy falls, the cause cannot be attributed to the planner, a child call, the merger or the evaluator.

### Recommended form: a component ladder

1. Treat the current pipeline as the reference. Deterministic grouping, ordering and splitting, the citation checker, and executable or learned merging give an upper bound for each learned replacement.
2. Replace one component at a time with a learned version, in this order: route planning, then carry verification, then final chain evaluation. Report the accuracy, coverage and cost lost relative to the reference at each step.
3. Keep supervision short-only. A learned planner should extend a route a few hops per call, so planning itself stays within the training depth. Producing a whole long route in one call would reintroduce the length-generalization problem the pipeline is meant to avoid.
4. Run the ladder on the fresh depth sweep (Section 2) before any new task family or language variation. Count invalid or incomplete routes as system failures.
5. Score learned verification and evaluation as acceptance decisions: wrong answers accepted, correct answers rejected, abstentions and localization accuracy. Use the deterministic checker as the comparator.
6. Test joint training directly: one shared adapter versus role-specific adapters with matched updates, including retention of the existing roles.

### Follow-up proposal: executable (PAL-style) components

Shuoqi also proposed letting the model write small programs for child problems and, in specific cases, for the merge, to make the pipeline more deterministic and robust. This is reasonable, with three qualifications:

- **What execution removes:** it eliminates arithmetic slips and mis-carried running totals. It does not remove direction errors (a misread "more"/"fewer") or a wrong increment copied from a statement. Among the 11 wrong midpoints with complete citations in the study audit, 7 were direction reversals and only 2 were miscalculated sums. Comparing text and program chunks therefore tests whether reliability is limited by interpretation or by computation. Either outcome is informative.
- **Where it should help most:** signed answers. The study's neural merger returned absolute values on negative queries, while executed subtraction solved every signed document. The new panels are balanced across positive, negative and zero answers, but training answers are all positive.
- **What it adds as a baseline:** a whole-question program (PAL) is an executable baseline the earlier feedback already required. If it matches the decomposed pipeline at depth, the decomposition claim must be revised.

Merging is a single subtraction in this grammar, so model-written merge logic gets a proper test only in a follow-up task family with varied operations. The [experiment plan](LEARNED_PIPELINE_EXPERIMENT_PLAN.md) (Section 3.6) adds these conditions at the oracle-route level. It extends them to learned routes only if program chunks prove better.

Framed this way, the result is useful even if some learned components fail. "Learned routing breaks at depth *d* for reason *r*, and incremental routing or checking moves that boundary" is a defensible finding. "Our system works" can be undone by a single weak component. The [experiment plan](LEARNED_PIPELINE_EXPERIMENT_PLAN.md) specifies panels, conditions, hypotheses, decision gates and compute for the first study.

## 9. Prioritized next steps

| Priority | Action | Deliverable and decision |
|---|---|---|
| P0 | Make the starting point reproducible and competitive | Publish item-level predictions and follow-up implementations, recount results, classify failures, and define fair recursive/RFFT/executable controls |
| P1 | Find the depth at which reliability breaks | Fixed short-only training; fresh depths 8/16/32/64 and unequal chains, with flat baselines and an eight-update adapter control; endpoint/final accuracy and complete cost curves |
| P2 | Identify the failure mechanism | Extend the small carry/context replays to perturbed and gold carries and source-visible/source-hidden mergers with matched upstream outputs |
| P3 | Test one targeted training intervention | Controlled comparison of ordinary short traces with explicit boundary-state and corrupted-carry supervision |
| P4 | Isolate verification from reconstruction | No feedback, error-only feedback, and numeric correction; wrong accepted answers, coverage, retries, and cost |
| P5 | Confirm transfer beyond the original grammar | A different dependent-computation family plus paired language variations; routing failures remain in the denominator |
| P6 | Establish a small-model advantage and retention | Confirm 2B/4B contrasts, then 0.8B/second architecture if justified; evaluate general-task retention |
| P7 | Develop an explanation/usefulness result | Submitted-proof validity, causal dependence, and human error-localization evaluation |

The component ladder in Section 8 combines P1, P3 and P4 in one design: the depth sweep measures where each learned component fails, and learned routing, verification and evaluation are the candidate interventions. P0 remains a prerequisite.

### Immediate experimental package

Begin with artifact publication, the fresh depth curve, and full-panel carry interventions on the existing model, building on the manuscript's small replays. Freeze the training-depth bound, evaluation semantics, baseline budget, and confirmation split before comparing a candidate remedy. Use an initial pilot for feasibility, then confirm the selected contrast across independent training seeds. This is a staged design, not a request to launch every combination in a full factorial sweep.

**Decision gate:** if the advantage disappears against a strong matched-budget recursive or executable baseline, revise the claim before broadening the study. If a real reliability failure remains, choose the intervention that most directly tests its cause. A negative result can still support a useful empirical finding if it is well controlled and generalizes.

Defer broad architecture sweeps, model-generated checkers, arbitrary dependency graphs, and domain applications until the central result warrants them. Add directions because they discriminate explanations or establish usefulness, rather than to enlarge the contribution list.

## 10. Ambition and reachable milestones

The topic has substantial importance, but the broad short-to-long framing has limited novelty. The current work is a promising controlled empirical study, not yet a general solution or an established award-level contribution. Awards are unpredictable; the relevant standard is whether the paper changes understanding or practice through a substantial, reproducible result.

The most valuable existing evidence is the gain in generated endpoint quality, the checked-carry and local-context replays, the evidence-redundancy finding under corrupted feedback, and the limited gains under strong free-text controls. Build on those findings rather than relying on the 98.83% number alone.

| Milestone | Proposed success condition |
|---|---|
| Reproducible short-to-long transfer | Meaningful gains at 4–8 times training depth on fresh instances across seeds and strong controls |
| Predictive explanation | Short-call and handoff measurements predict longer-depth behavior better than a naive independent-error model |
| Reliable acceptance | Bounded verification/retry reduces incorrect accepted answers while retaining substantial coverage and reporting full cost |
| Small-model deployment value | A smaller composed model improves over a larger Direct system under a specified memory or latency constraint on multiple task families |
| Auditable reasoning value | Evidence improves error detection/correction without presenting invalid steps as verified reasoning |

These are proposed targets, not forecasts. An exceptional contribution would explain a nontrivial failure of composition, predict where it occurs, and demonstrate a transferable remedy. A simple product-of-probabilities argument, elementary union bound, or another high score on a completely parseable grammar is insufficient by itself. A new algorithm is not mandatory if a rigorous empirical discovery provides comparable scientific value.

## Source pointers

### Project materials

- [Literature review, all relevance ratings, priorities, and exceptional-paper assessment](SHORT_TO_LONG_RESEARCH_REVIEW.md)
- [Experiment plan for the learned decompose–verify–merge–evaluate ladder](LEARNED_PIPELINE_EXPERIMENT_PLAN.md)
- [Source-to-claim evidence ledger](short_to_long_literature/evidence.csv)
- [Search scope and queries](short_to_long_literature/search_log.json)
- [Committed method and reference results](../README.md)
- [Archived aggregate results](../experiments/0-original-study/results/mathgap.json)
- [Learned-routing and checker-audit pilot](../experiments/0-original-study/results/learned-routing-pilot.md)
- [Study configuration](../configs/study.yaml)
- [Controller and carry construction](../src/slm_decomposition/routing.py)
- [Source checker](../src/slm_decomposition/source_check.py)
- [Scorer](../src/slm_decomposition/score.py)
- Manuscript (`Temp_ECE285/`, kept outside this repository): `main.tex`, `results.tex` (additional results), and `appendix.tex` (protocol, diagnostics, and follow-up controls)

### Relevant prior work

- [MathGAP](https://arxiv.org/abs/2410.13502): controlled variation in arithmetic proof complexity.
- [Least-to-Most Prompting](https://arxiv.org/abs/2205.10625): sequential composition of simpler subproblems.
- [Decomposed Prompting](https://arxiv.org/abs/2210.02406): modular decomposition with prompted and symbolic handlers.
- [PAL](https://arxiv.org/abs/2211.10435): language interpretation combined with external execution.
- [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388): limits of interpreting generated explanations as faithful accounts.
- [Faithful Chain-of-Thought Reasoning](https://aclanthology.org/2023.ijcnlp-main.20/): explicit reasoning representations executed by a solver.
- [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798): evidence motivating controlled evaluation of intrinsic self-correction, rather than a universal claim about every current model.
