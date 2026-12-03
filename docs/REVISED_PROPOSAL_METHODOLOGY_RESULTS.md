# Small-Model Decomposition: Local Semantic Translation, Exact Composition, and Selective State Revision

**Integrated proposal, methodology, results, and related-work map**  
**Evidence snapshot: 2 December 2026. Language: English.**  
**Status:** the latest feasibility experiment is complete and audited. This document launches no training, inference, transfer, or confirmation experiment.

## Executive summary

The research objective remains to improve small language models' ability to solve a difficult problem by decomposing it into manageable subproblems and composing their solutions. The latest evidence supports a narrower working baseline than the earlier proposal: **a trained 0.8B model translates individual source statements into typed relations, and a deterministic interpreter composes those relations into the complete solution. A learned verdict model is not required in this baseline.**

On the latest fresh development panel of 32 questions in 16 paired worlds, this trained target-only equation pipeline produced 208/208 correct relations and 32/32 jointly correct solutions, including all intermediate values. Frozen 0.8B whole-question Direct and Review reached 7/32 and 8/32; frozen 4B Direct and Review both reached 32/32. The 32/32 small-model pipeline was a preregistered **secondary** arm. The preselected primary, a frozen 0.8B action-extraction pipeline, reached 26/32: its descriptive feasibility gate passed, but its advantage screen against every strong control failed.

The current experiments do **not** establish useful learned fault tolerance. Source review damaged correct records without repairing errors. The trained 0.8B verdict model accepted every valid candidate, including all seven incorrect ones. Consequently, the revised proposal separates three questions:

1. **Translation and composition:** under which interfaces, source scopes, and training conditions can short local model calls support reliable complete solutions?
2. **State revision:** when a dependent subproblem receives an incorrect intermediate state, can source-conditioned repair improve complete-problem outcomes beyond rederivation and ordinary review?
3. **Optional verification:** when does a verdict-guided action improve outcomes enough to justify its cost and erroneous rejections?

Only the first has a promising fresh-panel feasibility result. The second and third remain unresolved, with unfavorable prerequisite evidence preserved. Translation into code, world models, decomposition, local repair, and verification all have substantial prior art. The possible contribution is a carefully identified and generalizable account of their **interaction in small-model composition**, not the invention of those components.

## 1. Research question and revisions to the proposal

**Central question.** Can a small model trained for local semantic interpretation solve longer composed problems reliably, and can bounded source-conditioned revision improve that system when genuine dependency errors occur?

The intended end-to-end behavior is:

> Natural-language problem → fixed subproblem agenda → local reasoning/translation → explicitly represented intermediate results → composition → answer or `insufficient`.

Local reasoning can use short chain-of-thought or structured reasoning internally, but the currently successful configuration emits concise relations; it does not expose or require a long verbal rationale. The exact interpreter performs the demonstrated long-chain composition. Calling this result “the model learned deep CoT” would misattribute the computation.

| Earlier emphasis | Revised treatment | Reason |
|---|---|---|
| Learn where to divide a problem. | Keep decomposition fixed while studying local interpretation and composition. | Adaptive division is already well studied and would confound the present mechanism test. |
| Learn when to keep or revise an incoming state. | Retain as a conditional research extension, separate from the working translator. | Successful source-only generation did not imply successful candidate-conditioned repair. |
| Add a small verifier to prevent propagation. | Default to no learned verdict; require an incremental-utility comparison before enabling one. | The tested verdicts either accepted wrong claims or rejected many correct ones. |
| Use a “world model” to improve reasoning. | Distinguish an extracted action representation, supplied dynamics, and a learned dynamics model. | The current experiment supplies action laws; it does not learn an interactive world model. |
| Treat correct final answers as evidence of reliable reasoning. | Report literal extraction, canonical relations, every intermediate value, and final answers separately. | Errors can cancel. Correct arithmetic does not establish faithful interpretation. |
| Claim an algorithmic innovation from combining components. | Seek a falsifiable empirical contribution with strong matched controls. | Close precedents cover the broad architecture and several proposed remedies. |

The current preferred engineering baseline is `F08At`, the trained 0.8B target-only equation pipeline. This preference is **post-result planning**, not a retrospective change to the experiment's primary hypothesis.

## 2. Terms and evidence levels

| Term | Meaning in this document |
|---|---|
| Decomposition | Dividing the task into bounded local interpretation or solution calls. Current sentence boundaries are supplied; the model does not discover them. |
| Local semantic translation | Mapping a source statement to a relation with the correct entities, units, sign, and original/current-state interpretation. |
| Canonical relation | A normalized equation such as `current(Asha) − current(Bela) = −4`. Equivalent equation orientations map to the same meaning. |
| Task world model | An explicit task representation of entities, states, actions, and constraints. The current action arm uses supplied deterministic laws, not learned environmental dynamics. |
| Exact composition | Computing consequences of generated relations using fixed code. Its correctness is conditional on the relations being appropriate and complete. |
| Solved versus verified | A mechanically valid solution is still semantically fallible. “Verified” must name the check and its limitations. |
| Verdict | A model-generated `supported`, `refuted`, or `insufficient` judgment about a specified claim and source. These are predictions, not guarantees. |
| Insufficient | No admissible conclusion under the declared evidence and readout. Its unresolved value must not be passed onward as an established fact. |
| Fault tolerance | Recovery from an actual incorrect incoming result that survives downstream composition. Independent accurate local calls alone do not demonstrate this. |
| Repair / damage | An incorrect-to-correct / correct-to-incorrect transition. Measure these separately for source records and complete problems. |
| Parent / world | A parent is one complete question; a world groups related paired versions. Paired versions and repeated source occurrences are not independent observations. |
| Feasibility / confirmation | A small development screen can establish that a recipe runs and sometimes works. Confirmation requires a newly frozen method and fresh evaluation designed for a stated precision target. |

## 3. Related work and the novelty boundary

Appendix A consolidates the papers recovered from the earlier project discussions and review notes, including peripheral application papers. Each entry states its relevant idea and the consequence for this study. This is a bounded, traceable literature map, not a claim to have exhaustively reviewed the field or independently reproduced the cited results. Conference and preprint versions of the same work are consolidated.

### 3.1 The closest architectural comparisons

| Dimension | WorldCoder | RAP | Current implemented study | Proposed extension |
|---|---|---|---|---|
| Main representation | Executable transition/reward programs. | LLM-predicted reasoning states. | Equations or extracted action fields plus supplied dynamics. | Source-linked, versioned intermediate states. |
| Control | Planning with a program-based environment model. | Search, including MCTS, over reasoning actions. | Fixed local calls followed by exact composition. | Fixed agenda with bounded keep/revise/rederive choices. |
| Corrective evidence | Observed interactions with the environment. | Task-dependent rewards and model assessments. | Original text and declared mechanical checks. | The same permitted source evidence; no hidden reference state. |
| Learned object | Programs explaining environmental behavior. | Reasoning action/state behavior of the model. | A small source-to-relation adapter; frozen action extraction is also tested. | A state-update policy, if its prerequisites can be met. |
| What is not established here | — | — | Interactive learning, learned dynamics, or search benefits. | Useful repair and verifier utility remain hypotheses. |

WorldCoder already combines program synthesis, a world model, and planning. RAP already treats subquestions as reasoning actions and intermediate answers as states. Our current experiment is not a reproduction of either complete system. An interactive comparison would require equal feedback access; a static WorldCoder-inspired baseline must not receive reference transitions unavailable to other arms. [WorldCoder](https://arxiv.org/abs/2402.12275), [RAP](https://aclanthology.org/2023.emnlp-main.507/).

PAL, Program of Thoughts, Faithful CoT, LINC, ARIS, and intermediate-representation work already establish substantial parts of language-to-structure-to-execution. SCoRe and REFINER establish trained correction and structured feedback; SSV and COVER cover semantic formalization checks and scoped repair; CGRiC covers dependency-aware risk and repair. The presence of a smaller model, a typed JSON interface, or a single repair call is not by itself a defensible novelty claim. [PAL](https://proceedings.mlr.press/v202/gao23f.html), [LINC](https://aclanthology.org/2023.emnlp-main.313/), [REFINER](https://arxiv.org/abs/2304.01904), [SCoRe](https://arxiv.org/abs/2409.12917), [SSV](https://ijcai.org/proceedings/2025/516), [COVER](https://journals.sagepub.com/doi/10.3233/FAIA260737), [CGRiC](https://proceedings.mlr.press/v306/shihab26a.html).

### 3.2 What could still become a contribution

The candidate contribution is **an identified interaction between local representation, supplied context, task-specific supervision, and complete-problem reliability under limited model capacity**. A stronger extension would demonstrate that source-conditioned state revision adds useful recovery beyond source-only regeneration, ordinary review, and verification baselines at comparable resources.

This would require more than reproducing a known failure mode. It should yield a transferable design rule or mechanism, supported by matched interventions and fresh data. For example: when does removing predecessor context reduce semantic contamination without removing necessary evidence, and when does a small learned updater outperform simply regenerating the local relation? Existing work already addresses context costs, state sufficiency, intermediate reuse, and controller-aware training; the study must compare against those explanations rather than rename them.

**Current novelty assessment:** promising empirical questions, an implemented baseline, and an informative feasibility result; no established novel algorithm, broad superiority, or publication-readiness claim.

## 4. Implemented methodology

### 4.1 The supported engineering baseline: trained local equations

```text
Natural-language problem
  ├─ public sentence segmentation and literal entity/unit metadata
  ├─ frozen 0.8B: anchor extraction and query binding
  └─ trained 0.8B: one target statement → one typed current-count relation
                         ↓
              strict parsing and mechanical checks
                         ↓
              exact constraint composition
                         ↓
         all required values + final answer, or insufficient
```

1. **Retain the original source.** The public input supplies sentence boundaries and the literal two-entity pair/unit for a relation. These are task scaffolding, not learned decomposition or a gold reasoning route.
2. **Extract the anchor and query.** Frozen 0.8B calls identify the initial known quantity and the requested entity/unit. No gold numerical answer is inserted.
3. **Translate each target independently.** The fixed crossed-training adapter receives the target statement and declared schema. It does not receive the previous solved value in the target-only arm.
4. **Validate mechanically.** Require completed output, strict structure, permitted entity/unit bindings, and the declared literal-number provenance rule. These checks do not decide whether the actor roles or sign faithfully express the source.
5. **Compose exactly.** Propagate the generated affine relations from the generated anchor. Missing required quantities, conflicts, or unusable necessary records produce `insufficient` under the declared readout.
6. **Return the result.** Final answers are derived from generated records. Reference equations are used only for post-completion scoring.

An illustrative example, not a new experimental item:

> Bela currently has 10 tokens. If Asha received 4 tokens, Asha would then have as many tokens as Bela currently has. How many tokens does Asha currently have?

The intended relation is `current(Asha) − current(Bela) = −4`, so the interpreter derives `current(Asha) = 6`. A representative equation output is:

```json
{
  "decision": "revise",
  "rule": {
    "lhs": "Asha", "rhs": "Bela", "unit": "tokens",
    "frame": "current", "offset": -4
  }
}
```

Here `revise` is an inherited serializer tag. With no incoming draft, generating this output is **source-only synthesis**, not an observed successful repair. The lhs/rhs order is fixed by the supplied canonical entity ordering.

### 4.2 The action interface used by the preselected primary

The action arm emits a restricted description:

```json
{
  "status": "determined",
  "actor": "Asha", "verb": "received", "amount": 4,
  "other": "Bela", "unit": "tokens"
}
```

The interpreter supplies the generic law:

```text
current(actor) + signed_change = current(other)
signed_change = +amount for received, −amount for gave away
```

Thus the model binds the actor, action, amount, other entity, and unit; the interpreter performs algebraic inversion and subsequent composition. These laws are also available to the equation prompts and the additional definition-aware whole-question controls.

This is not learned dynamics. The action representation retains distinctions that a canonical equation can erase: swapping both actor and verb can produce a correct equation from a literally incorrect program. Accordingly, literal program fidelity and canonical equation fidelity are scored separately.

### 4.3 Scope and representation controls

The completed study crosses three weight settings with two interfaces and two source scopes:

| Factor | Levels |
|---|---|
| Weights | Frozen 0.8B; the same 0.8B with the designated source adapter; frozen 4B. |
| Representation | Canonical equation (`F`); literal action fields with fixed interpretation (`W`). |
| Scope | Target statement only (`t`); preceding statement plus explicitly marked target (`w`). |

The 12 resulting initial pipelines share the declared executor and evaluation rules. However, equation and action outputs are **not information-equivalent** and allocate different work to model and interpreter. This experiment is therefore not the fully matched representation-by-training factorial previously proposed. Moreover, the adapter was trained for equations, not for action serialization; a weak adapted action arm is not proof that learning action models is ineffective.

### 4.4 Optional review and verdict mechanisms

All verdict comparisons use the primary's generated candidate records. Available judgments are `supported`, `refuted`, and `insufficient`; malformed or unfinished judgments default to `insufficient`. A blocked claim is not supplied as an established downstream input. The no-judge route calls its records mechanically admissible, not semantically certified.

The tested additions are:

- One frozen-0.8B source-program review.
- Gate-only and gate-plus-repair variants with a trained 0.8B judge, frozen 0.8B judge, or frozen 4B judge.
- A source-first 4B derivation/comparison gate and unconditional 4B replacement.

Repair variants use the declared shared proposals and rejudgment rules; they do not insert reference relations. Their costs include the necessary initial candidate, review, judgment, and retry calls. A repair policy must improve complete outcomes rather than merely produce plausible feedback or a higher acceptance rate.

## 5. Actual training recipe and prerequisite findings

The designated equation translator comes from the crossed engineering study on **16 exposed training worlds**. It crosses actor position, action direction, and requested equation orientation, giving eight relation variants per world. Correct-draft, wrong-draft, absent-draft, and withheld-evidence cases yield 512 rows, including declared repeats. This changes combination coverage within the same worlds; it is not 512 independent problems.

| Training item | Fixed setting |
|---|---|
| Backbone | Qwen3.5-0.8B, pinned revision. |
| Adaptation | LoRA rank 16, alpha 32; q/k/v/o projections in six full-attention layers. |
| Scope of weight changes | 1,081,344 trainable parameters; the 18 linear-attention layers were not adapted by this recipe. |
| Optimizer | AdamW; learning rate `1e-4`; weight decay `.01`; four warmup updates; clip norm 1. |
| Schedule | Seed 17; accumulation 8; eight fixed epochs; 512 updates per adapter. |
| Objective | Mean response-token cross-entropy; prompt masked; exactly one EOS; no truncation. |
| Checkpoint | Fixed final checkpoint, no selection on the fresh panel. |
| Integrity | Finite gradients/losses, nonzero updates, frozen-base hashes, changed adapter, and fresh-load identities checked. |

Only the **source-only compilation** prerequisite passed. The crossed updater generated correct source-only relations but copied 124/128 wrong drafts; four other wrong-draft cases produced the correct relation with an incorrect `keep` decision and therefore did not count as valid repairs. Its judge accepted all 128 contradicted claims. These failures explain why the fresh study treats the judge as an unqualified diagnostic, not a ready safety mechanism.

Earlier ordinary and semantic-weighted losses did not establish successful repair. Conversely, a repeated-original control fit its repeated seen prompts, so the evidence does not justify an intrinsic “0.8B cannot learn this” conclusion. Dataset coverage, autoregressive copying, output decisions, and deployment scope must be separated from teacher-forced loss and architecture capacity.

Six prerequisite runs trained ten adapters before the fresh feasibility panel. Their preserved cumulative costs were 2,688 optimizer updates, 1,740.079 training seconds, and 3,363 new inference attempts. These are development costs, not additional held-out successes. The designated translator alone required 326.793 training seconds. No new training occurred in the 32-question feasibility run.

## 6. Completed feasibility experiment

### 6.1 Data and scope

The run used 32 previously uninferred development parents grouped into 16 paired worlds, with eight parents at each relation depth 2, 4, 8, and 12. It contains 208 relation occurrences and 32 anchors. Source-first auditing and source/world exclusions were pinned before inference. References were accessed for scoring only after all model policies finished.

This panel uses familiar controlled single-action language. It is not natural-domain transfer, a broad ambiguity benchmark, or proof of pretraining independence. Public segmentation and entity/unit scaffolding simplify parsing. AI source auditing and root arithmetic replay are not human expert annotation or external replication.

### 6.2 Policies and resources

The run contains **39 main policy summaries and 21 uniform compiled partial readouts**. Here “main” means primary readout rather than partial execution; only `W08t` is the preselected scientific primary candidate. Whole-question controls include Direct, Review, reasoned Expression, and Expression Review for frozen 0.8B and 4B, both with original instructions and additional generic dynamics. Same-adapter 0.8B Direct/Review are also retained.

Greedy decoding, seed 17, and the pinned SDPA/BF16 runtime were unchanged across the comparison. Initial/retry output caps were 192/384 tokens for relation or verdict calls, 96/192 for copying, and 1,024/2,048 for whole-question calls. Retry was permitted only after a cap hit, and every attempt was charged. No reference-based repair or post-hoc parser relaxation was applied.

The prospective ceilings were 4,656 logical requests, 9,312 physical attempts, 900,000 generated tokens, 14,400 synchronized generation seconds, and 16,200 wall seconds. The panel completed within them. An earlier exposed engineering gate remained failed; renewed user authorization permitted this separate feasibility screen without altering its prompts, weights, parsers, caps, or controls.

### 6.3 Metrics and frozen decisions

- **Final accuracy:** correct complete answers over all 32 parents, counting abstentions and unfinished outputs as failures.
- **Joint correctness:** every intermediate value and the final answer are correct.
- **Source fidelity:** literal action fields where applicable, canonical relations, validity, and binding errors.
- **Intervention utility:** natural source repairs/damage, complete-parent gains/losses, false acceptance, and correct-claim rejection/abstention.
- **Completion and cost:** EOS/caps, raw requests/attempts, input/output tokens, and measured generation time.
- **Pairing:** whole-world bootstrap intervals, using 16 worlds, 10,000 resamples, and seed 17. Source occurrences are not treated as independent trials.

The primary's operational gate required at least 29/32 answered parents, 188/208 correct literal programs, 188/208 correct canonical relations, and 24/32 joint successes. A separate advantage screen required at least two net final-answer gains and at most one loss against **each** of the 16 frozen whole-question controls. Passing operational feasibility was not defined as superiority.

## 7. Results

### 7.1 Main comparison

| Policy | Final correct / 32 | Joint correct / 32 | Correct relations / 208 | Component generation seconds / question |
|---|---:|---:|---:|---:|
| Frozen 0.8B Direct | 7 | Not applicable | Not applicable | 18.27 |
| Frozen 0.8B Review | 8 | Not applicable | Not applicable | 32.30 |
| **Frozen 0.8B target-only action program — primary (`W08t`)** | **26** | **26** | **200** | **2.79** |
| **Trained 0.8B target-only equations — secondary (`F08At`)** | **32** | **32** | **208** | **3.03** |
| Frozen 4B Direct | 32 | Not applicable | Not applicable | 16.23 |
| Frozen 4B Review | 32 | Not applicable | Not applicable | 27.75 |
| Primary + source review | 19 | 19 | 191 | 4.83 |
| Primary + trained 0.8B verdict gate | 26 | 26 | 200 | 3.32 |
| Primary + frozen 0.8B verdict gate | 1 | 1 | 48 | 3.33 |
| Primary + frozen 4B verdict gate | 0 | 0 | 72 | 3.69 |

**Decision:** operational feasibility passed; advantage over every strong control failed. The best secondary arm is not promoted to the primary after observing results. Its 32/32 tie with 4B does not establish equivalence or noninferiority.

### 7.2 Representation, scope, and weights

Final correctness; joint scores are identical for these compiled arms.

| Weight setting | Equation, window | Equation, target only | Action, window | Action, target only |
|---|---:|---:|---:|---:|
| Frozen 0.8B | 0/32 | 1/32 | 25/32 | 26/32 |
| Adapted 0.8B | 5/32 | **32/32** | 6/32 | 8/32 |
| Frozen 4B | 0/32 | 1/32 | 30/32 | 17/32 |

This is a strong descriptive interaction, not a universal recommendation to remove context. Target-only input helped the adapted equation arm while window context helped the frozen 4B action arm. The adapter's training interface and the model/interpreter work allocation remain alternative explanations requiring matched controls.

| Depth | Primary action pipeline | Secondary trained equations | Frozen 0.8B Direct | Frozen 0.8B Review | Frozen 4B Direct/Review |
|---|---:|---:|---:|---:|---:|
| 2 | 6/8 | 8/8 | 5/8 | 5/8 | 8/8 |
| 4 | 8/8 | 8/8 | 2/8 | 2/8 | 8/8 |
| 8 | 4/8 | 8/8 | 0/8 | 1/8 | 8/8 |
| 12 | 8/8 | 8/8 | 0/8 | 0/8 | 8/8 |

Longer chains increase the interpreter's composition workload while the target-only model still sees a short statement. The primary's errors are not monotonic in depth.

### 7.3 Paired outcomes of the registered primary

| Comparator | Gains | Losses | Net difference, percentage points | 95% world-bootstrap interval, points |
|---|---:|---:|---:|---|
| Frozen 0.8B Direct | 20 | 1 | +59.375 | [31.25, 84.375] |
| Frozen 0.8B Review | 19 | 1 | +56.25 | [28.125, 81.25] |
| Frozen 4B Direct | 0 | 6 | −18.75 | [−37.5, −3.125] |
| Frozen 4B Review | 0 | 6 | −18.75 | [−37.5, −3.125] |
| Secondary trained target-only equations | 0 | 6 | −18.75 | [−37.5, −3.125] |
| Frozen 0.8B action window | 4 | 3 | +3.125 | [−18.75, 25] |

These are small development-panel comparisons, not multiplicity-adjusted confirmatory claims.

### 7.4 What review and verdict actually did

The primary produced 207 valid relations: 200 correct and seven wrong, plus one invalid source output. The trained judge supported all 207 valid claims. Thus its unchanged root score reflects unconditional acceptance on this candidate bank, not demonstrated verification skill.

| Judge | Correct claims supported / 200 | Wrong valid claims supported / 7 | Correct claims not supported | Gate / repair final correct |
|---|---:|---:|---:|---:|
| Trained 0.8B | 200 | 7 | 0 | 26/32 / 26/32 |
| Frozen 0.8B | 48 | 0 | 152 | 1/32 / 1/32 |
| Frozen 4B | 72 | 7 | 128 | 0/32 / 0/32 |

“Not supported” combines rejection and abstention; it is not synonymous with a confident false judgment. Source review repaired zero errors and damaged nine correct source occurrences at five world/source positions across four worlds. It lost seven parents without gaining any, reducing 26/32 to 19/32. Independent 4B derivation/comparison achieved 13/32; replacement achieved 17/32. None establishes useful fault tolerance.

### 7.5 Fidelity and completion diagnoses

The primary's eight incorrect/missing canonical relations occur at five world/source positions across four worlds: seven valid actor-role reversals and one invalid program. Literal fidelity is 198/208 rather than canonical 200/208 because two actor/action mistakes cancel algebraically. The secondary's 208 relations and all 32 complete state assignments passed a separate source-arithmetic replay, so its success is not merely final-answer cancellation.

Completion limits materially affect the whole-question 0.8B baseline. Direct left 14/32 final calls capped after retry and had 11 completed wrong answers; Review left ten final calls capped. These are valid fixed-budget system results, not estimates of unconstrained 0.8B reasoning capacity. Frozen 4B Direct/Review completed all final calls correctly.

The 21 uniform partial compiled readouts have the same final and joint scores as their strict counterparts on this necessary-chain panel. The stricter all-component-EOS sensitivity changes some reviewed numerical scores: 0.8B Review becomes 7 instead of 8; 4B Expression Review becomes 28 instead of 29; its definition-aware version becomes 25 instead of 29. Final-review-completion rules remain the registered primary readout.

### 7.6 Actual costs

| Accounting item | Measured value |
|---|---:|
| Logical requests | 4,650 |
| Distinct requests after exact within-panel reuse | 2,642 |
| Cache reuse events | 2,008 |
| Physical attempts, including retries | 2,867 |
| Capped attempts, including first attempts and retries | 334 |
| Input tokens | 1,400,898 |
| Generated tokens | 836,633 |
| Synchronized generation seconds | 9,574.409 |
| Recorded run wall seconds | 9,600.094 |

Six potential judgment calls were skipped because the candidate was unusable. No historical model requests were imported or rerun in this fresh panel.

| Standalone policy across 32 parents | Input tokens | Output tokens | Generation seconds |
|---|---:|---:|---:|
| Primary frozen 0.8B actions | 59,260 | 7,807 | 89.309 |
| Secondary trained 0.8B equations | 87,340 | 8,020 | 96.981 |
| Frozen 0.8B Direct | 14,052 | 60,992 | 584.643 |
| Frozen 4B Direct | 12,883 | 37,915 | 519.461 |
| Frozen 4B Review | 55,702 | 64,600 | 888.021 |

Standalone costs charge each policy for all components it requires even when the physical experiment reused a cached call. They must not be summed as unique physical work. The secondary uses **1.88× the total inference tokens** of 4B Direct, despite much lower measured generation time. Generation time excludes training, loading, and service overhead; sessions are not interleaved latency controls. No compute-matched or training-amortized efficiency claim follows.

## 8. Supported conclusions and open hypotheses

| Statement | Evidence status |
|---|---|
| Short local semantic translation plus exact composition is implementable on this machine with a 0.8B backbone. | Supported by completed inference and integrity audits. |
| A trained target-only equation arm solved all tested fresh development roots and intermediate values. | Supported on 32 questions / 16 worlds; secondary result. |
| The frozen action primary improves on frozen 0.8B Direct/Review under the fixed protocol. | Supported on this panel, including their completion limits. |
| The small pipeline is independently more accurate than strong 4B reasoning. | Not supported: 4B Direct/Review also scored 32/32. |
| Task-specific local training is better than equally trained whole-question reasoning. | Unresolved: no matched whole-interface training control. |
| Removing context generally improves small-model reasoning. | Not supported: scope effects depend on interface and weights. |
| A 0.8B judge provides useful semantic verification or repair here. | Not supported; current trained judge accepts all valid errors. |
| Exact execution certifies faithful language interpretation. | False as a general inference; it certifies consequences of admitted records. |
| The model tolerates errors in prior dependent states. | Not demonstrated by the successful independent-translation arm. |
| The system learned an interactive or stochastic world model. | Not tested. |
| The result transfers to new language families, natural tasks, or another model family. | Not yet demonstrated by this run. |
| The complete method is novel enough for a major-conference paper. | Unresolved; requires a differentiated result beyond adopted components. |

## 9. Proposed next methodology and ablations — not executed

The following is a research plan, not authorization to allocate data or run models. It retains the original goal of useful decomposition while making each unproven component earn its place.

### 9.1 Establish the translation/composition effect

Freeze the secondary trained-equation pipeline as a new candidate **before** new confirmation. Compare it against: frozen and equally trained whole-question reasoning; whole-question program generation with the same executor; fixed-block local generation; target-only and necessary-context inputs; and a deterministic source parser where the controlled grammar permits one. Report the supplied segmentation/entity metadata explicitly.

Use a representation × scope × training design. Train the equation and action interfaces under matched source coverage and measured token/update budgets; distinguish equal examples, equal tokens, and equal wall time. Add an information-equivalent representation control before attributing an advantage to an explicit world-state format. Include a minimal execution control so arithmetic offloading is not misreported as a new decomposition benefit.

### 9.2 Test dependent-state fault tolerance separately

Build a fixed agenda whose later steps genuinely depend on earlier generated states. Keep source evidence addressable. For the same incoming state and source, compare:

1. Keep the incoming state.
2. Rederive the local relation from source without the incoming candidate.
3. Ordinary source-informed review.
4. A trained `KEEP / REVISE / INSUFFICIENT` updater.
5. Bounded overlap/lookahead or whole-problem regeneration at a comparable budget.

Train with matched correct, incorrect, absent, and evidence-withheld states. Preserve correct-state cases in every evaluation; do not create a favorable error-only benchmark. Naturally generated errors are the main effectiveness test. Injected perturbations are labeled diagnostics. A corrected record invalidates its dependent values and triggers bounded replay; unchanged independent records are retained. This versioned update-and-replay mechanism is proposed infrastructure, not implemented evidence from the 32-parent screen.

### 9.3 Make the verdict model optional

| Ablation | Question it answers |
|---|---|
| J0: no learned judge | Does the base composition pipeline already suffice? |
| J1: gate only | Does abstention reduce harmful acceptance without destroying useful coverage? |
| J2: solver judges its own result | Is a separate model actually necessary? |
| J3: dedicated 0.8B judge | Does specialization beat J2 and J0 on identical candidates? |
| J4: source-only regeneration / ordinary review | Is judgment adding anything beyond another attempt at the subproblem? |
| J5: binary versus three-way verdict | Does explicit insufficiency improve decisions when evidence is absent or ambiguous? |
| J6: localized feedback plus bounded repair | Does feedback improve repairs beyond a label or unconditional regeneration? |
| J7: source-generated examples / discriminating states | Do SSV-style or witness checks add value over support judgments under equal information? |

Use identical candidate banks for component evaluation and separate closed-loop runs for end-to-end utility. Measure false acceptance, rejection of correct claims, abstention, source and parent repair/damage, and actual cost. Do not select a threshold on confirmation outcomes. If `insufficient` is returned, no unresolved value is committed; a separately budgeted rederivation may be attempted, but abstention itself is not successful verification.

For nondeterministic tasks, a binary truth claim may be the wrong object: assess source compatibility, constraint satisfaction, or calibrated outcome distributions under a declared task model. That requires a new task contract and evaluation; the present deterministic-count experiment provides no evidence for it.

### 9.4 Generalization, precision, and stopping

Separate source/world-disjoint development, language-family transfer, natural-domain evaluation, and confirmation. Use another model family rather than treating 0.8B and 4B Qwen as independent families. Stronger whole-interface training and actual-compute comparisons precede broad performance claims.

A confirmation plan must specify one primary comparison, a meaningful effect size, paired-world analysis, and a precision or power target before allocation. The earlier proposed confidence-interval half-width target of three percentage points remains a planning option, not an achieved precision. Determine the required number of independent worlds prospectively; do not stop when a favorable significance level appears.

Failing to fit exposed repair examples blocks a repair-effectiveness study. No adequate natural error opportunities means no demonstrated fault-tolerance benefit; do not weaken the initializer to manufacture them. If ordinary regeneration, support, or SSV explains the gains, retain that explanation and revise the contribution. A ceiling tie is not superiority. No failure authorizes hidden extra epochs, prompt search, larger budgets, or expansion.

## 10. Limitations and integrity boundaries

The latest result comes from one seed, one model family, a small paired panel, familiar language, fixed segmentation, and a restricted affine-count executor. The source adapter received task-specific training; whole-question baselines lack matched whole-interface supervision. Formula prediction and literal action extraction differ in information and task allocation. Lower component generation time is not a total-cost guarantee. Selecting a promising secondary configuration requires fresh confirmation.

Source references, schema validation, numeric copying, EOS, and a solver can all pass while a relation is semantically wrong. Parent success can also hide errors through cancellation. Conversely, correcting one source may reveal a previously canceled error elsewhere. Source preservation and parent preservation are therefore distinct outcomes.

The fresh run's raw output token-ID sequences were not retained; EOS flags come from the pinned backend. Audit claims concern the recorded artifacts and replayable fields, not unavailable token traces. Root source replay is an additional internal check, not an external replication.

Earlier translate-and-solve, verifier, state-contract, symbolic, SFT, LOTUS, multihop, and source-handoff studies remain separate evidence. Their datasets, supervision, readouts, and hardware differ. Upstream branch reports must not be silently labeled as newly reproduced local results. Their unfavorable outcomes and protected confirmation reserves remain unchanged.

## 11. Evidence and implementation index

The tables above are self-contained. These artifacts provide the audit trail:

- [Completed feasibility summary](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/RESULT_SUMMARY.md), [all policy results and costs](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/REPORT.md), and [machine-readable scores](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/discovery.scores.json).
- [Raw/prompt/weight/cost replay audit](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/RESULT_AUDIT.json), [root review](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/ROOT_RESULT_REVIEW.json), and [semantic diagnosis](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/SEMANTIC_DIAGNOSIS.json).
- [Actual SVG figure](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/evidence.svg) and [actual PNG figure](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/runs/world-transition-feasibility-2026-12-02/evidence.png), previously visually inspected.
- [Frozen feasibility protocol](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/local_research/world_transition_feasibility/PROTOCOL.md), [implemented interfaces and interpreter](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/local_research/world_transition_screen/core.py), and [inference/scoring implementation](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/local_research/world_transition_screen/run.py).
- [Crossed-training protocol](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/local_research/state_revision_crossed/PROTOCOL.md), [six-run prerequisite history](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/local_research/SESSION_RESULTS_2026-12-02.md), and [current experiment record](/home/patrickalee/Documents/Courses/ECE285/Proj/SLMsDecomposition-reproduction/local_research/CURRENT_EXPERIMENT.json).

The latest run lock is `8f56bff03e624149d6b07e41f44c146ba26104d355354f3ff7f9a0e0f6aea702` with 155 verified pins. The translator adapter SHA256 is `e00c487a3d644868ecab2fc4fb6810a1148d76e6d186a7780657747c5f57dbc4`. The pinned model revisions are `2fc06364715b967f1860aea9cf38778875588b17` for 0.8B and `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` for 4B. The runtime used RTX 5080, BF16/SDPA, Torch 2.7.1+cu128, and Transformers 5.22.2 with the recorded reference convolution fallback.

This consolidated document changes the research narrative, not any locked method, historical score, or outcome.

## Appendix A. Consolidated related-work ideas

The following catalogue includes the previously discussed method, theory, diagnosis, benchmark, and application papers recovered from the project notes. A paper's entry is an overlap/contrast map, not a reproduction claim. The closest current precedents were checked against primary paper or proceedings pages during this consolidation; the remaining entries preserve the earlier bounded reviews. A short abstract-based summary is not a full methodological audit. All novelty implications are our interpretation, not claims made on behalf of the cited authors.

The old nonstandard `alphaxiv.org/abs/2611.harness-cg` link is replaced below by the primary arXiv record for the same harness paper. Acronyms such as SSV, ARIS, and LOTUS are paired with their actual paper titles. The user-supplied OpenReview discussion for CGRiC is represented by its accessible primary proceedings page.

### A.1 Fixed, adaptive, and recursive decomposition

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| D01 — [Least-to-Most Prompting Enables Complex Reasoning in Large Language Models](https://arxiv.org/abs/2205.10625) | Solve simpler subproblems in sequence, using earlier answers for later steps. | Sequential decomposition and easy-to-hard composition are established baselines; our contribution cannot be that architecture alone. |
| D02 — [Decomposed Prompting: A Modular Approach for Solving Complex Tasks](https://arxiv.org/abs/2210.02406) | Route subproblems through modular prompts and symbolic handlers, including recursive calls. | Fixed local calls plus deterministic composition are adopted infrastructure. |
| D03 — [ADaPT: As-Needed Decomposition and Planning with Language Models](https://aclanthology.org/2024.findings-naacl.264/) | Decompose recursively when execution cannot solve a task, adapting granularity to capability. | Failure-triggered repartitioning is prior art; any future adaptive variant needs a direct, resource-aware comparison. |
| D04 — [Solver-Aware Decompositions for Programming-by-Example](https://arxiv.org/abs/2608.03461) | Train decomposition against a frozen downstream synthesizer rather than only matching annotated subgoals. | “Learn boundaries suited to a small solver” is not a new central claim. Distinguish error recovery from ordinary solver-aware difficulty. |
| D05 — [Optimizing Decomposition for Optimal Claim Verification](https://aclanthology.org/2025.acl-long.254/) | Optimize claim granularity for downstream verification. | Verifier-friendly atomicity is established; complete-problem solving utility must be measured separately. |
| D06 — [Complexity Agnostic Recursive Decomposition of Thoughts — CARD](https://arxiv.org/abs/2601.04210) | A small complexity estimator guides decomposition and per-step reasoning allocation. | Predicting difficult subproblems and adapting the budget already has a close precedent. Historical notes had inconsistent date metadata; no venue claim is inferred here. |
| D07 — [LEAD: Breaking the No-Recovery Bottleneck in Long-Horizon Reasoning](https://arxiv.org/abs/2603.06870) | Studies irreversible errors under overly atomic decomposition and uses lookahead/overlap. | Recovery opportunities at boundaries are not an untouched topic. Include bounded overlap as a control if testing fault tolerance. |
| D08 — [Complex Question Decomposition Based on Causal Reinforcement Learning](https://doi.org/10.3390/sym17071022) | Uses causal/counterfactual information to guide question decomposition and ordering. | Counterfactual-guided decomposition is not new; an incoming-state intervention needs a distinct tested purpose. |
| D09 — [Causal consistency for long chain-of-thought reasoning in large language models](https://link.springer.com/article/10.1007/s44443-026-01400-3) | Examines responses to interventions on reasoning subchains and their downstream effects. | Boundary interventions are useful diagnostics, not by themselves a new training method. |
| D10 — [Recursive Models for Long-Horizon Reasoning](https://arxiv.org/abs/2603.02112) | Recursive self-invocation isolates active contexts; theory and SAT/Go experiments study long-horizon computation. | Recursion and context-efficiency arguments do not guarantee faithful learned handoffs. The distinct experimental settings should not be conflated. |
| D11 — [Recursive Language Models](https://arxiv.org/abs/2512.24601) | Treat context as a programmatically accessible environment and invoke submodels recursively. | External context management and delegated calls are existing mechanisms; long input length is not identical to reasoning-chain depth. |
| D12 — [Language Model Harnesses can be Compositional Generalizers](https://arxiv.org/abs/2611.28298) | Train harnesses to keep local calls familiar while composing novel long tasks; use surrogate environments for training. | Short-task training plus longer-task composition is close prior work. A smaller backbone or SFT alone is a setting difference, not sufficient novelty. |
| D13 — [THREAD: Thinking Deeper with Recursive Spawning](https://aclanthology.org/2025.naacl-long.427/) | Child reasoning threads return selected information to the parent. | Compact recursive returns and local context isolation are adopted ideas. |

### A.2 Semantic parsing, intermediate representations, and execution

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| S01 — [PAL: Program-aided Language Models](https://proceedings.mlr.press/v202/gao23f.html) | Translate language into a program and delegate numerical work to an interpreter. | Whole-question program generation with the same executor is a required control; execution offloading is not a new decomposition result. |
| S02 — [Program of Thoughts Prompting](https://arxiv.org/abs/2211.12588) | Separate language interpretation from executable numerical computation. | Named variables and code intermediates are established components. |
| S03 — [Faithful Chain-of-Thought Reasoning](https://aclanthology.org/2023.ijcnlp-main.20/) | Translate a question into symbolic reasoning whose execution determines the answer. | An answer can be faithful to the program while the program is unfaithful to the source. Report both. |
| S04 — [LINC: A Neurosymbolic Approach for Logical Reasoning](https://aclanthology.org/2023.emnlp-main.313/) | Use an LM as a semantic parser into first-order logic and a prover for deduction. | Learned translation plus an exact solver is an established architecture with known translation bottlenecks. |
| S05 — [Logic-LM: Empowering Large Language Models with Symbolic Solvers](https://aclanthology.org/2023.findings-emnlp.248/) | Formalize language, solve symbolically, and use solver feedback to revise formalization. | Format/execution repair must be separated from repairing a well-formed but wrong relation. |
| S06 — [Faithful Logical Reasoning via Symbolic Chain-of-Thought — SymbCoT](https://aclanthology.org/2024.acl-long.720/) | Connect symbolic translation, reasoning, and verification. | Symbolic intermediate checks are not a novel addition by themselves. |
| S07 — [Learning to Solve Arithmetic Word Problems with Verb Categorization — ARIS](https://aclanthology.org/D14-1058/) | Represent quantities and verb-induced changes explicitly when interpreting arithmetic language. | Actor/action/state extraction predates the current “world-model” framing. |
| S08 — [Using Intermediate Representations to Solve Math Word Problems](https://aclanthology.org/P18-1039/) | Predict an executable meaning representation instead of directly predicting equations. | The action-versus-equation comparison must isolate what representation changes accomplish, not claim the first intermediate representation. |
| S09 — [Unit Dependency Graph and its Application to Arithmetic Word Problem Solving](https://arxiv.org/abs/1612.00969) | Model unit dependencies to constrain quantitative interpretation. | Units and typed entity relationships are adopted semantics, not new verification guarantees. |
| S10 — [Span-based Semantic Parsing for Compositional Generalization](https://aclanthology.org/2021.acl-long.74/) | Build compositional programs from span-aligned meanings. | Locality and text-to-program alignment already serve compositional generalization; supplied spans must be disclosed. |
| S11 — [ARCHER: From Rationale Imitation to Executable Reasoning in Small Language Models](https://arxiv.org/abs/2611.18494) | Train small models on typed action traces with calculator observations and verification, followed by reinforcement learning. | Executable small-model reasoning is especially close prior work. Separate supervision format, controller behavior, and arithmetic offloading. |
| S12 — [PCRLLM: Proof-Carrying Reasoning with Large Language Models under Stepwise Logical Constraints](https://arxiv.org/abs/2511.08392) | Emit premises, rules, and conclusions to permit stepwise formal checking. | Explicit checkable handoffs are not inherently novel; source-faithfulness remains a separate obligation. |
| S13 — [MoCA-Agent: A Market-of-Claims Code Agent for Financial and Numerical Reasoning](https://aclanthology.org/2026.emnlp-main.478/) | Organize numerical reasoning around claims, code, verification, and bounded revision. | Typed claims plus an execution-and-repair loop substantially overlap existing systems. |

### A.3 Supervision, subskills, and short-to-long transfer

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| T01 — [Case-Based or Rule-Based: How Do Transformers Do the Math? — RFFT](https://arxiv.org/abs/2402.17709) | Rule-following fine-tuning studies arithmetic length extrapolation. | Better local supervision is a necessary explanation/control for the observed composition gains. |
| T02 — [Beyond Single-Task: Robust Multi-Task Length Generalization for LLMs — Meta-RFFT](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3c7435bc2086a5fe2421dfd1dfc6e407-Abstract-Conference.html) | Extend rule-following training across many tasks. | Single-template success must not be conflated with broad rule transfer. |
| T03 — [TD-Grokking: Learning from Zero-Reward Problems by Training-Time Decomposition](https://arxiv.org/abs/2606.09883) | Obtain learning signal from verifiable subproblems of otherwise unsolved roots. | Compare local-only with joint root/local training; acquired subskills do not automatically establish reliable recomposition. |
| T04 — [LADDER: Self-Improving LLMs Through Recursive Problem Decomposition](https://arxiv.org/abs/2503.00735) | Generate easier related problems and learn from verified solutions. | Recursive curricula and learning from easier variants already exist; this changes training rather than only inference boundaries. |
| T05 — [Teaching Algorithmic Reasoning via In-context Learning](https://arxiv.org/abs/2211.09066) | Demonstrate explicit algorithmic skills and compose them through prompting. | Skill composition has a prompting precedent; isolate the additional effect of local fine-tuning. |
| T06 — [Teaching Small Language Models to Reason](https://aclanthology.org/2023.acl-short.151/) | Distill reasoning from a larger teacher into smaller models. | Small-model rationale training is a baseline, not a novelty claim. |
| T07 — [Enhancing the Reasoning Capabilities of Small Language Models via Solution Guidance Fine-Tuning](https://aclanthology.org/2025.coling-main.609/) | Train semantic/logical solution guidance apart from detailed computation. | Separating interpretation from arithmetic has small-model supervision precedents. |
| T08 — [Small Language Models Fine-tuned to Coordinate Larger Language Models Improve Complex Reasoning](https://aclanthology.org/2023.emnlp-main.225/) | Train a small coordinator/decomposer for a larger solver. | Distinguish an independently capable small system from one that delegates hard work to a larger model. |
| T09 — [The Unreasonable Effectiveness of Easy Training Data for Hard Tasks](https://aclanthology.org/2024.acl-long.378/) | Study transfer from easier supervision under specified difficulty measures. | Easy-to-hard success is plausible but already studied; define our depth and language shifts explicitly. |
| T10 — [Revisiting Generalization Across Difficulty Levels: It's Not So Easy](https://aclanthology.org/2026.eacl-long.330/) | Finer-grained difficulty evaluations find limited or inconsistent transfer. | Preserve negative transfer and do not assume a universal easy-to-hard law. |
| T11 — [Easy-to-Hard Generalization: Scalable Alignment Beyond Human Supervision](https://arxiv.org/abs/2403.09472) | Use easier supervision for evaluators that guide harder-task generation or selection. | An easy-trained verifier for hard problems needs comparisons beyond an untrained judge. |
| T12 — [Can an Easy-to-Hard Curriculum Make Reasoning Emerge in Small Language Models?](https://arxiv.org/abs/2505.11643) | Examine staged curriculum learning in GPT-2, including remaining final-answer limitations. | Curriculum order, sample efficiency, and final success are distinct; progressive hard training is not short-only transfer. |

### A.4 Correction, critics, process supervision, and semantic verification

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| V01 — [REFINER: Reasoning Feedback on Intermediate Representations](https://arxiv.org/abs/2304.01904) | Train a critic to give structured feedback that a reasoner uses iteratively. | This is a direct precedent for the earlier small-verifier proposal. Compare feedback against direct local regeneration and labels alone. |
| V02 — [Steer, Don't Solve: Training Small Critic Models for Large Code Agents](https://arxiv.org/abs/2606.21811) | Train smaller critics to diagnose planning errors and guide larger coding agents without writing their concrete actions. | A useful critic need not solve the entire task; however, the paper's 4B/8B coding setting does not establish 0.8B arithmetic-verdict competence. |
| V03 — [Training Language Models to Self-Correct via Reinforcement Learning — SCoRe](https://arxiv.org/abs/2409.12917) | Train multi-turn correction on model trajectories, rewarding improvements and discouraging harmful changes. | Repair/preservation training is prior art. A different loss or correction tag needs a matched benefit, not merely a new name. |
| V04 — [DenoiseRL: Bootstrapping Reasoning Models to Recover from Noisy Prefixes](https://arxiv.org/abs/2605.28421) | Learn to recover from weak-model reasoning prefixes through reinforcement learning. | Recovery from generated errors is an existing objective; distinguish evidence access, preservation, and reuse cost. |
| V05 — [Instantiation-based Formalization of Logical Reasoning Tasks Using Language Models and Logical Solvers — SSV](https://ijcai.org/proceedings/2025/516) | Generate formalizations and concrete positive/negative examples, then check their consistency with a solver. | Numerical witnesses and source-generated examples are adopted controls. Our smaller SSV-style arm is not a reproduction of its full system. |
| V06 — [COVER: Counterexample-Guided Repair for Natural-Language Constraint Modelling](https://journals.sagepub.com/doi/10.3233/FAIA260737) | Typed representations, solver counterexamples, local patches, and regression checks; includes reference-model and test-driven settings. | Scoped repair and replay are prior art. Do not describe every COVER mode as depending on a full gold oracle. |
| V07 — [Chain-of-Verification Reduces Hallucination in Large Language Models](https://aclanthology.org/2024.findings-acl.212/) | Form verification questions and answer them independently before revising a response. | Answer-blinded checking is a baseline, not new semantic certification. |
| V08 — [SAFE: An LLM-as-Verifier Framework for Evidence-Grounded Multi-Hop Reasoning](https://arxiv.org/abs/2604.01993) | Check atomic evidence-grounded steps and provide feedback before propagation. | An external verifier for typed local facts already has a close precedent. Evaluate additional value under identical opportunities. |
| V09 — [Learning to Self-Verify Makes Language Models Better Reasoners](https://arxiv.org/abs/2602.07594) | Study and train generation/verification capabilities, including other models' solutions and corrupted prefixes. | Generation–verification asymmetry is not a new discovery; our source-binding setting needs a more specific contribution. |
| V10 — [Neuro-symbolic PRM: Enhancing Scientific Reasoning via Structured Traces and Symbolic Verification](https://arxiv.org/abs/2608.26329) | Distinguish executable, unit-consistent steps from semantically grounded steps in process evaluation. | A semantic-residual verifier and type-preserving negative examples overlap this work. |
| V11 — [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) | Compare process supervision and outcome supervision with step-level feedback. | Step labels and a process reward model are established approaches; local labels must predict full-system utility. |
| V12 — [Solving Math Word Problems with Process- and Outcome-Based Feedback](https://arxiv.org/abs/2211.14275) | Study how supervision choices affect answer and reasoning-step quality. | Equal final accuracy can conceal different intermediate fidelity; our evaluation should retain both. |
| V13 — [ProcessBench: Identifying Process Errors in Mathematical Reasoning](https://arxiv.org/abs/2412.06559) | Evaluate identifying errors in mathematical solution processes. | Include first-error detection and false alarms rather than only aggregate verdict accuracy. |
| V14 — [On the Selection of Positive and Negative Samples for Contrastive Math Word Problem Neural Solver](https://educationaldatamining.org/EDM2024/proceedings/2024.EDM-long-papers.8/index.html) | Study structural similarity when forming contrastive equation pairs. | Correct/wrong paired training requires an ordinary augmentation control and a specific failure model; contrastive equations alone are not novel. |

### A.5 Verification limitations, agreement, and faithful repair

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| F01 — [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) | Examine failures of intrinsic correction without reliable external feedback. | A second pass is not presumed beneficial; retain direct review and damage measurements. The title is not a universal impossibility theorem. |
| F02 — [On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks](https://proceedings.iclr.cc/paper_files/paper/2025/file/f3c5e56274140e0420baa3916c529210-Paper-Conference.pdf) | Test checking separately from solving, including crafted solutions and reasoning/planning tasks. | Verification is not automatically easier for a neural model. Our generation/verdict gap requires careful scope, not an intrinsic-capacity conclusion. |
| F03 — [Variation in Verification: Understanding Verification Dynamics in Large Language Models](https://arxiv.org/abs/2509.17995) | Relate verification to task difficulty and generator/verifier capabilities. | Stronger model size alone does not establish effective checking of a particular candidate distribution. |
| F04 — [Confidence v.s. Critique: A Decomposition of Self-Correction Capability for LLMs](https://aclanthology.org/2025.acl-long.203/) | Separate preserving correct answers from correcting wrong ones. | Reporting repair and damage transitions is adopted evaluation, not an independently novel metric. |
| F05 — [When Should LLMs Trust Their Own Revisions? A Risk-Aware Study of Intrinsic Self-Correction](https://arxiv.org/abs/2609.35832) | Compare keeping, always revising, and selectively revising, including harmful reversals. | Selective revision needs keep/always-revise controls. Earlier review notes identify provenance limitations in some reported gate results; do not treat them as guarantees. |
| F06 — [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388) | Show that verbal reasoning can fail to reveal influences on an answer. | A plausible explanation is not proof of semantic correctness or causal use. |
| F07 — [Two Failures of Self-Consistency in the Multi-Step Reasoning of LLMs](https://arxiv.org/abs/2305.14279) | Study hypothetical and compositional consistency under changed intermediate steps. | Consistency across decompositions is an established diagnostic; agreement alone is insufficient. |
| F08 — [When Verification Is Not Agreement: Cross-Agent LLM-to-Dafny Formalization](https://arxiv.org/abs/2611.07073) | Audit shortcuts in independently formalized specifications and implementations. | Formal verification success need not establish independent source interpretation. Preserve source-truth and agreement as separate metrics. |
| F09 — [Agreement Before Diversity: Verification-First Complementarity for Heterogeneous Language-Model Coordination](https://arxiv.org/abs/2608.04618) | Separate candidate availability from permission to replace a corroborated answer. | Agreement gates, candidate headroom, and recovery-minus-damage accounting are prior ideas; assess their actual source fidelity. |
| F10 — [Verifiable Semantics for Agent-to-Agent Communication](https://arxiv.org/abs/2602.16424) | Test shared observable events and certify vocabulary under disagreement/coverage conditions. | Mutual agreement and independently correct interpretation are distinct. Any statistical certificate requires its stated assumptions. |
| F11 — [Beyond LLM Judge: Mechanical Verification for Agentic Autoformalization](https://arxiv.org/abs/2610.20573) | Combine semantic review with numerical and vacuity checks. | Mechanical checks are valuable complements but do not magically certify all natural-language meaning. |
| F12 — [Faithful Autoformalization via Roundtrip Verification and Repair](https://arxiv.org/abs/2604.25031) | Translate between language and formal representations, diagnose disagreement, and repair the implicated stage. | Reference-free roundtrips and scoped repair are close prior art. Their effectiveness still depends on diagnosis quality. |
| F13 — [Validating Autoformalized Specifications via Contrapuntal Languages](https://arxiv.org/abs/2610.30059) | Use distinct formal representations and solver comparisons to reduce correlated validation errors. | Representation diversity for verification is an existing idea; do not call agreement a new guarantee. |
| F14 — [ReThink: Adversarially Robust Arithmetic Reasoning via Neuro-Symbolic Soft Constraints](https://aclanthology.org/2026.findings-aacl.66/) | Combine filtering, symbolic constraints, neural reasoning, and cross-checking under perturbed inputs. | Robust neuro-symbolic reasoning is prior art; difficult but valid source constraints must not be silently discarded. |
| F15 — [Causal Consistency Regularization: Training Verifiably Sensitive Reasoning in Large Language Models](https://arxiv.org/abs/2509.01544) | Train sensitivity to operator changes in reasoning traces. | Sign perturbations and causal-sensitivity objectives are established. Source-faithful interpretation is different from merely changing an answer after a trace edit. |

### A.6 World models, state handoffs, evidence, and intervention control

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| H01 — [WorldCoder, a Model-Based LLM Agent](https://arxiv.org/abs/2402.12275) | Write executable world models, revise them against interactions, and plan with them. | Program-based world models are not new. Our supplied action laws and static text are a much narrower setting without interactive corrective feedback. |
| H02 — [Reasoning with Language Model is Planning with World Model — RAP](https://aclanthology.org/2023.emnlp-main.507/) | Treat reasoning as planning over model-predicted states and actions, using search. | Subquestions-as-actions and answers-as-states are already explicit. The current screen has no MCTS or learned planning advantage. |
| H03 — [State Commitment Learning: Training Language Models to Distinguish Computation from Memory](https://arxiv.org/abs/2606.05201) | Train persistent state to remain sufficient after temporary computation is erased. | Learning a sufficient handoff is established; source-error recovery is a separate, still unproven target. |
| H04 — [Training Language Models to Cooperate with Inference-Time Controllers — CALM](https://arxiv.org/abs/2607.23771) | Put controller-induced interaction patterns into post-training. | Training a model for its local calling convention is not a new principle; test transferable interface effects. |
| H05 — [Semantic Context Handoff with On-Demand Evidence for Long-Horizon Agents](https://arxiv.org/abs/2611.24357) | Keep compact interpreted state separate from recoverable supporting evidence. | Source pointers, compact memory, and evidence retrieval are adopted infrastructure. |
| H06 — [Tandem Training for Language Models](https://arxiv.org/abs/2510.13551) | Train stronger reasoning to remain usable by weaker collaborators. | Compatibility across model handoffs is an existing training objective. |
| H07 — [When Can LLM Reasoning Reliably Reuse Intermediate Results?](https://arxiv.org/abs/2610.27662) | Analyze checked reuse, retries, and their computation costs. | General reuse benefits and verification overhead are already research questions; our extension must identify source-grounded recovery under imperfect evidence. |
| H08 — [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037) | Distinguish failure to use evidence from absence of enough evidence. | `Insufficient` should reflect the available evidence contract, not simply low model confidence. |
| H09 — [Active Task Disambiguation with LLMs](https://arxiv.org/abs/2502.04485) | Acquire clarifications that reduce uncertainty about the intended task. | Asking for missing information is established; it would be a separately budgeted action, not an implicit correctness oracle. |
| H10 — [Attention Tax, Handoff Tax: A Stylised Model of When Multi-Agent LLM Systems Help](https://arxiv.org/abs/2610.06069) | Model the tradeoff between processing large contexts and losing information across handoffs. | Context/handoff tradeoffs are prior theory. Measure actual errors and costs rather than present that tradeoff as newly discovered. |
| H11 — [Doctor-RAG: A Failure-Aware Repair Framework for Agentic Retrieval-Augmented Generation](https://arxiv.org/abs/2604.00865) | Diagnose evidence/reasoning failures and repair locally while reusing prefixes. | Evidence-aware local repair already exists. Our primary evaluation must include ordinary successful runs, not assume a known failed trajectory. |
| H12 — [CGRiC: Compositional Risk Certification for Structured LLM Outputs](https://proceedings.mlr.press/v306/shihab26a.html) | Decompose outputs into claim dependencies, compose calibrated risks, and trigger localized repair. | Claim graphs, selective repair, and risk composition overlap directly. Our empirical thresholds are not formal semantic certificates. |
| H13 — [Calibration Is Not Control: Intervention Value for LLM-Agent Oversight](https://arxiv.org/abs/2606.21399) | Separate predicting a failure from predicting whether an intervention helps. | Evaluate verdict-guided actions by outcome changes and costs, not accuracy or AUROC alone. |
| H14 — [Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis](https://arxiv.org/abs/2609.38851) | Compare correct, incorrect, and unassisted prerequisites to distinguish intrinsic and cascading failure. | Counterfactual prerequisite tests are adopted diagnostics; their training value remains to be established here. |
| H15 — [Diagnosing the Fact-Grounding Gap in Multi-Hop Question Answering](https://arxiv.org/abs/2609.17043) | Distinguish retrieving the needed passage from extracting the needed fact. | Evidence availability and faithful local extraction must be scored separately. |
| H16 — [Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control](https://arxiv.org/abs/2110.01052) | Use held-out calibration/testing procedures to control stated risks under assumptions. | Any future selective guarantee needs a proper calibration design; the present feasibility rates are not such guarantees. |
| H17 — [SelectiveNet: A Deep Neural Network with an Integrated Reject Option](https://proceedings.mlr.press/v97/geifman19a.html) | Learn prediction and rejection jointly to manage risk and coverage. | Abstention is an established tool; retaining very few correct answers is not useful merely because accepted error is low. |

### A.7 Recurrent depth, latent reasoning, and architectural alternatives

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| L01 — [Reasoning with Latent Thoughts: On the Power of Looped Transformers](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2676109d49d1eb26d6bc584a8f556305-Abstract-Conference.html) | Shared recurrent depth can implement iterative computations; study expressivity and empirical reasoning. | More computation need not require proportionally more parameters. This does not prove that repeating arbitrary frozen layers improves the current model. |
| L02 — [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach — Huginn](https://arxiv.org/abs/2502.05171) | Pretrain a recurrent-depth model that can spend more latent computation at inference. | Architectural recurrence is a separate training investment, not a free substitution for external decomposition. |
| L03 — [From Chain-of-Thought to Loops: Non-Autoregressive Latent Reasoning via Looped Transformers — LLoCoT](https://arxiv.org/abs/2610.11472) | Iteratively refine a latent workspace and train from explicit-reasoning representations. | A latent workspace is distinct from our auditable typed source records; neither result transfers automatically to the other. |
| L04 — [Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers — LOTUS](https://arxiv.org/abs/2606.31779) | Use shared loops and supervision on parallel latent positions to approximate explicit reasoning. | Preserve the project's earlier LOTUS results separately; adding loops is an adopted architectural branch, not current pipeline evidence. |
| L05 — [Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals — LoopRes](https://arxiv.org/abs/2611.31094) | Convert pretrained models using loop-aware residual connections and restricted residual windows. | Learned loop conversion is more specific than adding layers; any comparison must charge its training and inference computation. |

### A.8 Length generalization, fidelity metrics, and benchmark design

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| E01 — [Exploring Length Generalization in Large Language Models](https://arxiv.org/abs/2207.04901) | Examine failures and successes of length extrapolation under different prompting/training choices. | Short training and a scratchpad do not ensure extrapolation; define the axis being lengthened. |
| E02 — [What Algorithms Can Transformers Learn? A Study in Length Generalization](https://arxiv.org/abs/2310.16028) | Relate length generalization to algorithmic representation and inductive biases. | Favorable algorithms/representations matter, but results on formal tasks do not certify semantic translation. |
| E03 — [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/abs/2112.00114) | Supervise intermediate computation rather than only the final answer. | Explicit intermediate reasoning is established; evaluate whether it helps beyond the structured local target. |
| E04 — [Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381) | Investigate formatting and intermediate steps in arithmetic learning and generalization. | Arithmetic format effects motivate matched serialization controls; from-scratch arithmetic is not our pretrained-language setting. |
| E05 — [Algebraic Decomposition Theory for Transformer Length Generalization](https://arxiv.org/abs/2608.13433) | Characterize length generalization for regular languages through algebraic structure. | This is formal-language theory, not a guarantee about natural-language reasoning or the current controller. |
| E06 — [MathGAP: Out-of-Distribution Evaluation on Problems with Arbitrarily Complex Proofs](https://arxiv.org/abs/2410.13502) | Generate problems with controlled proof structures, depth, width, and presentation. | Our controlled generator is MathGAP-inspired, not automatically the official benchmark. Separate novel names/numbers from novel composition. |
| E07 — [GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models](https://arxiv.org/abs/2410.05229) | Probe sensitivity to changes in templates, numbers, and irrelevant information. | Paired language/number changes are useful stress tests; template familiarity limits interpretation. |
| E08 — [DAG-Math: Graph-of-Thought Guided Mathematical Reasoning in LLMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/79179a9c80561608fa85f925cc88aaa9-Abstract-Conference.html) | Evaluate how reasoning trajectories follow a derivation graph beyond final-answer success. | Derivation fidelity is an existing objective; all-node accuracy is needed but is not a novel contribution on its own. |
| E09 — [CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text](https://aclanthology.org/D19-1458/) | Test relational composition through kinship stories and systematic structural splits. | Separate story translation from relation composition, and disclose any provided graph or route. |
| E10 — [ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language](https://aclanthology.org/2021.findings-acl.317/) | Generate deductions and proofs, including iterated one-step inference. | Iterative local reasoning and depth transfer already have direct precedents. Keep its natural-language/rule setting distinct from arithmetic chains. |
| E11 — [Transformers as Soft Reasoners over Language — RuleTaker](https://arxiv.org/abs/2002.05867) | Evaluate reasoning over explicitly supplied facts and rules expressed in language. | Entailment labels require declared open/closed-world semantics; `unknown` is not a wrong factual claim. |
| E12 — [MuSiQue: Multihop Questions via Single-hop Question Composition](https://aclanthology.org/2022.tacl-1.31/) | Construct multihop questions with meaningful dependencies between component questions. | Natural multihop transfer needs genuine dependence, not a collection of independently answerable items. |
| E13 — [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://aclanthology.org/2021.emnlp-main.300/) | Couple financial text/tables with questions and numerical programs. | Preserve every reference and audit source interpretation separately from official-program agreement; the current count executor is not a ratio compiler. |
| E14 — [ConvFinQA: Exploring the Chain of Numerical Reasoning in Conversational Finance Question Answering](https://aclanthology.org/2022.emnlp-main.421/) | Evaluate numerical reasoning whose conversational steps depend on prior context. | A possible dependency-sensitive transfer setting, requiring a new interface and strict split discipline. |
| E15 — [DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs](https://aclanthology.org/N19-1246/) | Combine language understanding with discrete operations such as counting and arithmetic. | Natural transfer adds extraction, operation selection, and ambiguity; success on affine chains does not establish DROP capability. |
| E16 — [FOLIO: Natural Language Reasoning with First-Order Logic](https://aclanthology.org/2024.emnlp-main.1229/) | Pair natural statements with logical formalizations and inference labels. | It offers a translation-versus-deduction test, but reference and ambiguity audits remain necessary. |
| E17 — [Fixing FOLIO and MALLS: Verified Annotations and an LLM-assisted Framework to Focus Human Relabeling](https://arxiv.org/abs/2606.02837) | Audit semantic formalizations and focus human annotation effort. | Benchmark labels are not unquestionable source truth; AI-only review must not be described as human relabeling. |
| E18 — [MedCalc-Bench: Evaluating Large Language Models for Medical Calculations](https://arxiv.org/abs/2406.12036) | Evaluate applying clinical calculators to patient information. | This is an application benchmark, not evidence of medical readiness for our system. Keep extraction, calculator choice, arithmetic, and conventions separate. |

### A.9 Previously discussed application-specific translation systems

These papers were raised as transfer/application precedents. Their inclusion does not change the current controlled-count task or authorize deployment in those domains.

| ID / paper | Relevant existing idea | Consequence for our proposal |
|---|---|---|
| A01 — [Tool-Augmented Large Language Models for Reliable Medical Calculation from Patient Notes](https://arxiv.org/abs/2610.21477) | Extract variables from free-form notes and invoke explicit calculators. | The interpreter cannot repair an incorrectly extracted clinical variable; source fidelity is a central transfer issue. |
| A02 — [Improving Medical Calculation of LLMs with Embedded Coding — MedCode](https://arxiv.org/abs/2609.31908) | Train models to select calculations, extract inputs, and emit executable code. | Domain-specific code generation is an existing approach, requiring its own data and validation. |
| A03 — [TR2MTL: LLM Based Framework for Metric Temporal Logic Formalization of Traffic Rules](https://arxiv.org/abs/2406.05709) | Translate traffic rules into temporal logic with human involvement. | Legal/temporal formalization has different semantic and validation requirements from current-count equations. |
| A04 — [Structured Four-Stage Legal Translation: From Natural-Language Traffic Rules to PROLOG](https://arxiv.org/abs/2609.20334) | Decompose legal translation through structured stages before executable logic. | Staged semantic translation is prior art; a transfer experiment must measure each stage rather than assume the arithmetic interface applies. |
| A05 — [Integrating Legal and Logical Specifications in Perception, Prediction, and Planning for Automated Driving: A Survey of Methods](https://arxiv.org/abs/2510.25386) | Survey formal/legal specifications across an uncertain perception-to-planning pipeline. | Domain assumptions and perception errors add failure modes absent from the present text-only task. |
| A06 — [Bridging Language Models and Formal Methods for Intent-Driven Optical Network Design](https://arxiv.org/abs/2509.22834) | Combine intent parsing, domain retrieval, symbolic methods, and verification. | Natural-language intent to formal configuration is an existing application of the broad architecture. |
| A07 — [Intent-Based Network for RAN Management with Large Language Models](https://arxiv.org/abs/2507.14230) | Translate high-level network objectives into operational configurations. | A possible application needs operational feedback and constraints, not merely a renamed arithmetic chain. |
| A08 — [TopoIntent: Compiling Security Intent into Executable, Compliance-Checked Network Topologies](https://arxiv.org/abs/2608.13389) | Use schema-constrained intent compilation, reference structures, and checks. | Schema contracts and staged validation are adopted mechanisms; source intent remains the grounding problem. |
| A09 — [Agentic AI Empowered Intent-Based Networking for 6G](https://arxiv.org/abs/2601.06640) | Hierarchical agents decompose intent and consult domain specialists to produce configurations. | Multi-agent decomposition for real-world configuration is prior art; its environment and resources differ from this local small-model study. |

### A.10 Reading the literature map as a design constraint

The catalogue contains **116 distinct paper entries**, including the benchmark papers needed to identify previously discussed tasks. It intentionally retains negative findings, theoretical work, and peripheral applications. It does not count alternate proceedings/arXiv links as different contributions.

The most direct competitors to the revised **working baseline** are PAL, Program of Thoughts, Faithful CoT, LINC, ARIS/intermediate representations, ARCHER, and compositional harness training. The closest constraints on the proposed **repair extension** are REFINER, SCoRe, DenoiseRL, SSV, COVER, SAFE, and Neuro-symbolic PRM. The strongest constraints on a **handoff/control novelty claim** include LEAD, solver-aware decomposition, state commitment, context handoff, checked intermediate reuse, and CGRiC.

A future paper should explain a concrete positive or negative finding beyond these precedents. “Small models can translate and execute,” “verification can fail,” and “decomposition needs good state” are insufficiently specific on their own. A controlled interaction with reliable transfer, an effective bounded update mechanism, or a reproducible accuracy–cost design rule would be more defensible targets. None is asserted as already established.

## Appendix B. Complete main-policy result roster

The 12 initial compiled arms appear in Section 7.2. The following 18 numerical and nine intervention arms complete the 39 main policies. All denominators are 32; failed/capped outputs remain included. The 21 partial compiled readouts do not change final or joint scores on this panel.

### B.1 Whole-question controls

| Weights / instructions | Direct | Review | Expression | Expression Review |
|---|---:|---:|---:|---:|
| Frozen 0.8B, original | 7 | 8 | 5 | 6 |
| Frozen 0.8B, generic dynamics added | 6 | 7 | 3 | 2 |
| Frozen 4B, original | 32 | 32 | 27 | 29 |
| Frozen 4B, generic dynamics added | 32 | 32 | 23 | 29 |
| Adapted 0.8B, original | 7 | 7 | Not run | Not run |

Applying a relation-trained adapter to whole-question prompts is not matched whole-question training. Both unchanged and definition-aware controls are retained; no weaker control replaces a stronger one.

### B.2 Intervention controls

| Policy identifier | Addition to the common initial state | Final correct / 32 |
|---|---|---:|
| `review08` | Frozen 0.8B source-program review | 19 |
| `derive4_gate` | Independently derive with frozen 4B, then compare | 13 |
| `regenerate4` | Replace using frozen 4B source derivation | 17 |
| `judgeJ_gate` | Trained 0.8B gate | 26 |
| `judgeJ_repair` | Trained 0.8B gate and bounded repair | 26 |
| `judgeS_gate` | Frozen 0.8B gate | 1 |
| `judgeS_repair` | Frozen 0.8B gate and bounded repair | 1 |
| `judge4_gate` | Frozen 4B gate | 0 |
| `judge4_repair` | Frozen 4B gate and bounded repair | 0 |

## Appendix C. Prerequisite evidence retained without promotion

| Completed engineering round | Relevant result | What it does not establish |
|---|---|---|
| Initial state-revision fit | Solver 88/128; judge 97/128; readiness failed. | Aggregate training accuracy did not establish reliable correction or balanced verdict behavior. |
| Loss-design diagnosis | Ordinary solver 96/128; weighted solver 80/128; both copied all 32 wrong drafts. Both judges accepted all 32 wrong claims. | Teacher-forced fitting or a lower loss is not autoregressive repair. |
| Initial source-first composition screen | Four exposed parents; structured methods 0/4 while several whole controls solved all four. | An interface/coverage failure is not an intrinsic small-model impossibility. |
| Crossed actor/action/orientation fit | Source-only generation and withholding passed; candidate-conditioned repair and judgment failed. | Correct source-only synthesis is not learned state revision. |
| Crossed source integration screen | Structured solution 3/4; one copied predecessor magnitude corrupted the target. | A small exposed screen does not establish a universal context-contamination effect. |
| Action-interface engineering screen | Primary 4/4 and 8/8 relations; the full old control gate still failed. | A ceiling on exposed examples did not authorize automatic scaling or erase the failed gate. |
| Separately authorized fresh feasibility | Primary 26/32; secondary trained equations 32/32; 4B Direct/Review 32/32. | Feasibility and a secondary ceiling do not establish independent superiority, useful verdicts, or fresh confirmation. |

The proposal now rests on the narrow demonstrated translator–interpreter capability and explicitly testable extensions. Historical failures, their costs, and the distinction between an implemented baseline and an unproven research contribution remain part of the record.

