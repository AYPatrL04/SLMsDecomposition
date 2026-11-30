# Real-World Applications of the Component Ladder

*Written November 23, 2026, while P4 was still running. The D32 results are not in yet. Numbers come from development panels only, so treat them as indications, not confirmed results.*

*Section 6, added November 28, 2026, covers the translation phase: which practical datasets (patient records, autonomous driving, network traffic) would fit it, whether they would add novelty, related work in those domains, and the research gap.*

This note asks which real problems the current method fits, why each one fits, where I am doubtful, and what experiment would settle each doubt. The method and its stages are described in [LEARNED_PIPELINE_EXPERIMENT_PLAN.md](LEARNED_PIPELINE_EXPERIMENT_PLAN.md).

## 1. What the method does, and what the evidence supports

The method breaks a question into a chain of short model calls. A small model (Qwen3.5-4B with one rank-16 LoRA adapter, fine-tuned only on short chains) handles each piece, and the hand-off of each intermediate value (the *carry*) is checked. The ladder replaces one component at a time with a learned version: the router, the carry verifier, the merger and the final evaluator. This shows which learned component limits reliability, and at what depth.

The development results relevant to applications:

| Finding | Evidence |
|---|---|
| A short input with a deep chain still defeats whole-question methods | D16n inputs average about 350 tokens. Trained Direct gets 2/64, a three-sample vote 0/64, Review 4/64. The checked pipeline (L1) gets 60/64. The symbolic solver gets 64/64 |
| A single whole-question program fails at depth for a 4B model | B6: 1/64 (U16a), 3/64 (U16b), 0/64 (D16n). Programs written one chunk at a time and then executed (L0p) get 61–62/64 |
| The learned carry verifier rarely flags correct carries | It wrongly flags 6.2% of correct carries at D8 and 1.4% at D16. It catches 11 of 13 wrong carries at D8 and 2 of 3 at D16 |
| Learned checking adds a little over no checking | L3o vs L2no: +5 questions at D8, +1 at D16 out of 128. It still trails the rule-based checker (L1) by 8 and 6 |
| The learned final evaluator fails | It keeps only 66–70% of answers, and those are no more accurate than keeping all of them. The rule-based check keeps 75% (D8) and 92% (D16), and every kept answer is correct |
| A 4B model cannot learn the decomposition from short labels | After one revision, complete routes reached 66% at D8 and 14% at D16 (Gate A failed) |
| Single training runs are noisy | Three seeds of the same A1 setup scored 105, 116 and 119 out of 128 with L1 at D8 |

**What transfers** is a design in which the decomposition is given, small calls are checked at every hand-off, and the final answer is accepted only when the checks pass. **What does not transfer yet** is a small model that both finds its own decomposition and judges its own final answer.

## 2. What makes a problem fit

A real problem fits the current method when most of these hold:

1. **Serial dependency.** Step *n* needs step *n−1*'s result, so errors compound instead of averaging out. Independent items that can be processed in parallel favour long-context harnesses instead.
2. **Short input, long chain.** The difficulty comes from depth, not from the amount of text to read.
3. **A carried state** that can be stated briefly: a balance, a count, a dose, a variable's value.
4. **Checkable hand-offs.** Each step's change can be compared with the source text that causes it.
5. **A known workflow.** The order of steps comes from a document, a rule book or a process. This matters because only the oracle-route results hold up.
6. **A reason to use a small model:** cost per query, latency, on-device use, or data that cannot leave the premises.
7. **Messy language.** A deterministic parser cannot read the input reliably. Otherwise a parser plus arithmetic wins, as the symbolic solver's 100% shows.

Criterion 7 matters most and is the one our panels test least. Section 5 returns to it.

## 3. Applications

Each application lists the chain, how it maps onto the method, why it fits, my doubts, and how I would address them.

### 3.1 Bookkeeping and ledger reconstruction

**The chain.** A running balance rebuilt from a sequence of transactions described in invoices, receipts, emails or bank memos, for example "refunded the $40 deposit" or "paid half of the remaining invoice".

**How it maps.** This is the closest match to our panels. MathGAP chains are signed updates to a carried quantity, and a ledger is signed updates to a balance.
- Chunk calls compute the balance change over a window of transactions.
- The carry check asks whether the new balance equals the old balance plus this window's change.
- The merge combines separate accounts, like our two operands.

**Why it fits.**
- Real ledgers run to hundreds of entries, and one wrong sign corrupts everything after it, which is exactly the compounding our depth panels measure.
- Bookkeeping data is often confidential, which favours a small local model.
- The order of steps is usually just date order, so the oracle-route assumption is realistic.

**Where I am doubtful.**
- Structured bank exports already have amounts and signs, and a parser handles them. The model is needed only for unstructured descriptions.
- Real entries involve percentages, currencies, fees and reversals, not only adding and subtracting integers.
- Our verifier was trained only on the grammar's phrasing.

**How I would address it.**
- Build a *semi-natural ledger panel*: the same signed-update chains, rewritten into varied invoice and memo wording with a paraphrase model and then checked by hand. Include reversals ("the $40 charge was refunded") and partial amounts.
- Measure separately how often the verifier flags correct carries and how often it catches wrong ones. A drop relative to MathGAP shows the verifier depends on the grammar.
- Keep integer arithmetic at first. Add percentages as a second panel so the two causes of failure stay separate.

### 3.2 Inventory and bills of materials

**The chain.**
- Stock levels after a sequence of receipts, shipments, returns and transfers between sites.
- A bill of materials: how many base parts a product needs through several nested levels of sub-assemblies.

**How it maps.**
- Stock movements are signed updates, like the ledger.
- A bill of materials is a tree of multiplications, so it resembles our two-operand merge extended to many branches.
- The U16a and U16b panels, which have unequal branches, are a small step toward the uneven depth of real parts trees.

**Why it fits.**
- Conservation gives a natural check: stock never goes negative, and totals across sites balance.
- Supply-chain documents are messy (shipping notices, emails) and often private.

**Where I am doubtful.**
- Our merges combine two operands. Real parts trees branch widely and repeat sub-assemblies, which needs a different merge and caching of repeated parts.
- Multiplication over several levels makes numbers grow quickly, while our panels keep quantities between 2 and 120.

**How I would address it.**
- Add a panel with three or four chains of unequal depth, testing whether merging extends beyond two branches.
- Test multiplicative updates in a separate panel with controlled value ranges, as Section 4 of the plan already does for depth 32.

### 3.3 Medication schedules and dose calculations

**The chain.** Doses that change over time (titration up or down), conversions from weight-based dosing to a volume, and adjustments for kidney function. Each step uses the previous step's value.

**How it maps.** The carried value is the current dose. Each chunk applies one adjustment, and the carry check confirms it.

**Why it fits.**
- Errors are costly and compound, and every hand-off is a natural point for a human to look.
- The final evaluator idea of accepting only certified answers and handing the rest to a person matches clinical practice.

**Where I am doubtful.** This is the riskiest application, and our numbers do not support autonomous use.
- The best rule-based check kept 75% of D8 answers with all of them correct. That is fine for triage but says nothing about the rare failures that matter clinically.
- The learned evaluator failed, so the system cannot yet judge its own answers.
- Clinical rules involve rounding, thresholds and conditional branches, which go beyond our simple sequential updates.
- Any deployment would need regulatory review and validation far beyond this study.

**How I would address it.**
- Position it as *decision support that shows every hand-off for review*, never as an autonomous calculator.
- Study it only on de-identified textbook-style dosing exercises.
- The research question worth answering is whether a checked pipeline helps a reviewer find errors faster than reading a single long answer. That is a user study, not an accuracy benchmark.

### 3.4 Tax, benefits and eligibility rules

**The chain.** Income leads to adjustments, then deductions, then brackets, then credits, then the amount owed or the decision on eligibility. Each rule takes earlier results as inputs.

**How it maps.** The rule book fixes the order of steps, so the route is known. Each rule is one chunk, and each intermediate figure is a carry that can be checked against its rule.

**Why it fits.**
- These are deep, serial and fixed workflows, the case our oracle-route results cover.
- Financial records are private, which favours small local models.

**Where I am doubtful.**
- Each step is a different kind of rule, not a repeat of the same operation. Our adapter learned one operation type, and its success may come from that sameness.
- Tax software already encodes these rules exactly. The model adds value only in reading the facts from messy documents, not in applying the rules.

**How I would address it.**
- Split the task in two. The model extracts the facts from the documents, with each extraction checked against the source text. Executed code applies the rules (our program variant, L0p). Measure extraction separately.
- This tests whether "the model reads, code computes, and each hand-off is checked" works beyond arithmetic chains.

### 3.5 Tracing program and spreadsheet state

**The chain.**
- A variable's value through a sequence of statements.
- A cell's value through a chain of dependent spreadsheet formulas.

Both come up in code review, debugging and auditing spreadsheets.

**How it maps.**
- Following which statement or cell feeds the next is a routing problem, like our router following comparison statements.
- Each update to the state is a chunk, and the carry check confirms the state after each window.

**Why it fits.**
- Programs are short but dependency chains are long, the same profile as D16n.
- Tracing state is a known weakness of language models.
- Small models running in an editor have an obvious cost and latency advantage.

**Where I am doubtful.**
- An interpreter traces code exactly, so the model only helps when the code cannot be run (incomplete snippets, unknown inputs, reasoning about intent).
- Real control flow (loops, branches, aliasing) differs from a linear chain. Following dependencies is the job our router failed to learn.

**How I would address it.**
- Use straight-line snippets first, which match our setup directly, then add one branch at a time.
- Use the interpreter as the reference answer and gold route, so panels can be generated at any depth, as with MathGAP.
- Treat this as the main test of whether the router can work in a different domain. If routing stays the bottleneck here too, the Gate A failure is a general limit of 4B models rather than a quirk of our grammar.

### 3.6 Fixed multi-step workflows for agents

**The chain.** Insurance claims, intake forms and data-cleaning pipelines, where step *n* processes step *n−1*'s output and the process is set in advance.

**How it maps.** The workflow is the route. Each step is a small model call, and a check on each step's output decides whether it is passed on, retried or escalated. This is our L3o and L4do, with oracle routes, a learned carry check that retries once, and deterministic certification at the end.

**Why it fits.**
- It is the most direct use of the result: when routes are given, checked small steps reach 92–97% accuracy at D16, against single digits for whole-question methods.
- Error compounding across agent steps is a well-known practical problem, and a measured verifier speaks to it directly.

**Where I am doubtful.**
- Real steps produce structured records, not single integers, so "is this carry correct?" becomes harder to define.
- A learned verifier that is good on our carries may not generalize to new output types.
- Retries cost time. Our learned verifier wrongly flags 1–6% of correct carries, and over a 50-step workflow even a small rate adds noticeable latency.

**How I would address it.**
- Report the verifier's cost alongside its benefit: extra calls and time per accepted answer, against the errors it catches.
- Fit the compounding-error model from Section 4.2 so we can predict, for a workflow of length *n*, whether checking pays for itself.

### 3.7 Multi-hop relations: ownership, inheritance and access

**The chain.**
- Ownership through layers of companies.
- Inherited permissions through nested groups.
- Family relations in genealogy or legal documents.

**How it maps.** Each hop is a stated fact, and the route checker's question, whether this statement links the current holder to the next, transfers unchanged.

**Why it fits.**
- Following links is exactly what the route checker verifies.
- Ownership questions are deep and serial (who ultimately controls company X?), and errors carry real consequences.

**Where I am doubtful.**
- This needs the router, the component that failed. With known routes, a graph query solves it exactly.
- Real relation chains branch and form cycles (cross-holdings), while ours are simple paths.

**How I would address it.**
- Hold this application until a router passes Gate A. The candidates are a router trained with a hop budget of one, a larger router model, or a router that writes a graph query to be executed.
- Our route checker would grade any of these at no extra cost.

## 4. Doubts that apply to every application

### 4.1 "If the task is formal, just use a parser"

The symbolic solver gets 100% on every panel. Every application above is credible only where the input is too messy to parse and the steps are still checkable. Our panels use one clean grammar, so they cannot yet show that.

**What I would do.** Build one paraphrase panel (the ledger panel in Section 3.1 is the natural choice):
- The same chains and the same gold answers, with varied wording.
- Report three things on both the original and the paraphrased panel: the parser's accuracy, L1 with the rule-based checker, and L3o with the learned verifier.

The interesting result would be a parser that fails on the paraphrases, a rule-based checker that can no longer check, and a learned verifier that still works. If the learned verifier fails as well, the usefulness of the method stays limited to formal inputs.

### 4.2 "This is engineering, not an explanation"

A pipeline that scores well on a benchmark is a weak contribution by itself. What transfers to new domains is a model that predicts reliability over long chains from measurements of short ones.

**What I would do.**
- Measure each component's error rate at D8: chunk errors, carry errors, how often the verifier catches them, and merge errors.
- Use these to predict accuracy at D16 and D32 for L2no, L3o and L1, before looking at the D32 results.
- Compare with a simple independent-error model (per-step accuracy to the power *n*).

If the prediction holds, a practitioner can estimate from a few short trials whether checking pays off for their workflow. That is the most useful thing this study could give to all the applications above.

### 4.3 "The decomposition is given"

Only the oracle-route conditions work. The honest claim covers *fixed workflows*. That covers many production systems (Sections 3.1–3.4 and 3.6), but not open-ended problem solving.

**What I would do.**
- Report the router failure at 4B as a result in its own right.
- Run a small router experiment on the code-tracing domain (Section 3.5) to see whether the failure is general.
- Do not claim that the model learns to decompose.

### 4.4 "A frontier model with tools would do this"

Probably, in most cases. The case for this method rests on cost, latency, privacy and running on device, not on being the only way to solve the problem.

**What I would do.** Run one comparison on D16 and D32:
- a frontier model answering directly;
- a frontier model with a code tool;
- our 4B pipeline.

Report accuracy, cost per correct answer and time per correct answer. If the 4B pipeline matches the frontier model's accuracy at a fraction of the cost, the case for small models is concrete. If it does not, the paper should say so.

### 4.5 "One training run tells us little"

Seeds of the same setup span 11 points at D8. Every claim needs more than one seed, which the P5 plan for three seeds of A1 already covers. Applications should quote ranges across seeds, not one seed's score.

## 5. Suggested order of work

| Priority | Work | Settles | Cost |
|---|---|---|---|
| 1 | Compounding-error prediction from D8 measurements, checked on D16 and D32 (Section 4.2) | Whether the study explains reliability or only reports it | No GPU: uses existing generations |
| 2 | Paraphrased ledger panel with the parser, L1 and L3o (Sections 3.1 and 4.1) | Whether the learned verifier works beyond the grammar | New panel; one development run |
| 3 | Frontier comparison for cost and accuracy on D16 and D32 (Section 4.4) | Whether a small model is worth using | API calls only |
| 4 | Straight-line code-tracing panel with an interpreter as reference (Section 3.5) | Whether the router failure is general | New generator; one training run |
| 5 | Panels with more than two branches, and multiplicative updates (Section 3.2) | Whether merging extends beyond two operands | New panels |

Items 1 and 3 fit within the current study. Items 2, 4 and 5 are follow-up work and should be kept out of the confirmation run (P5), so the frozen analysis plan stays intact.

## 6. Practical datasets for the translation phase (added November 28, 2026)

Since November 25 the project has followed a different design: a small model (Qwen3.5 0.8B or 4B with LoRA) only translates each sentence into fixed-form facts, code solves, and a combined score chooses among sampled translations (plan Sections 13–30; REPORT.md, Section 11). This section asks whether practical datasets (simulated patient records, traffic analysis for autonomous driving, and network traffic analysis for choosing the best path) would fit that design and strengthen its novelty.

### 6.1 Why the question matters

On both current benchmarks, hand-written rules are strong: 86.0% on CLUTRR fresh set 3 and 99.5% on ProofWriter (REPORT.md, Section 11.4). Both have closed vocabularies: CLUTRR draws names from one pool of 600 and uses about 20 kinship words; ProofWriter has 8 names and 10 attributes. A reviewer can fairly ask why a trained model is needed at all. A practical dataset helps only if its wording is open enough that rules break and a small translator becomes necessary.

### 6.2 How close each idea is

The method needs three things: text written by people, a fixed target format each sentence translates into, and code that computes a checkable answer from that format.

| Idea | Fit | Why |
|---|---|---|
| Patient records → clinical scores or decisions | **Close; already partly done** | MedCalc-Bench Verified (clinical calculators applied to patient notes) was the second task in X2 (plan Section 14). The 4B translator got 77.5% against 63.0% for the frozen 4B reasoning step by step. The candidate-choosing pipeline (samples plus the combined score, rules first, abstention) has not been applied to it. |
| Network traffic → best path | **Partial** | Traffic logs and telemetry are already structured, so there is nothing to translate; code reads them directly. The fit is operator requests in plain text ("send video from site A to C, avoid link B, keep latency under 20 ms"): these translate into constraints, and a path solver computes the route. |
| Traffic analysis for autonomous driving | **Far** | The input is sensor data, not text, and decisions are real-time and safety-critical. Text appears in traffic laws (translated once, offline; prior work uses GPT-4) and in crash or incident reports. Neither is the driving loop itself. |

### 6.3 Would it add novelty?

**A new domain on its own does not.** Translating clinical notes for a calculator is already done with large models: one 2026 paper reaches 86.7% on MedCalc-Bench Verified with LLM extraction into a fixed schema and a deterministic calculator (arXiv 2610.21477). Replacing CLUTRR with a practical domain would add only "applied to medicine".

**What would add novelty** is a question that practical data makes possible:

1. **When does a small trained translator beat hand-written rules?** Our results show that rules win when vocabulary is closed. No work found measures where the balance tips as wording opens up, from templated to paraphrased to real notes. Simulated records suit this: the generator gives exact answers and unlimited fresh test sets (as CLUTRR's generator does), and the wording can be varied in controlled steps. Simulated text from templates alone would repeat the CLUTRR caveat.
2. **Small local models for privacy-sensitive extraction.** Clinical notes often cannot leave the hospital, which is the strongest practical reason to use a 0.8B–4B model rather than an API. The open question is whether checked choice among samples plus abstention brings a small local model close to large models with tools (77.5% now against 86.7%), and at what cost.
3. **Rules first, then a small model, then a human.** Our rules are right 99.9% of the time when they answer (CLUTRR fresh set 3). A pipeline with a guaranteed accuracy on the answers it gives, handing the rest to a clinician, is directly useful in medicine and little studied with small models.

### 6.4 Related work in these domains

Similarity uses the same scale as the interactive report's related-work table: overlap with this project's combination of (1) a small trained model whose only job is translation, (2) one sentence at a time, (3) code solves, (4) checked choice among sampled translations, (5) multi-step reasoning tasks. It is a judgement of overlap, not a quality score. These were found by web search on November 28, 2026, and read from search summaries or abstracts only.

| Work | Domain | What it does | Similarity |
|---|---|---|---|
| [Tool-Augmented LLMs for Reliable Medical Calculation from Patient Notes (arXiv 2610.21477)](https://arxiv.org/abs/2610.21477) | Clinical | Finds the calculator's rule, extracts values into a fixed schema, runs a deterministic calculator; 86.7% on MedCalc-Bench Verified | 65%: same split of labour; large models; one extraction, no choice among candidates |
| [MedCode: Improving Medical Calculation of LLMs with Embedded Coding (arXiv 2609.31908)](https://arxiv.org/abs/2609.31908) | Clinical | Fine-tunes a model to write a calculator script with extracted values; an interpreter computes the result | 60%: fine-tuned and executed, but the model writes the whole script; model size not confirmed |
| [MedCalc-Bench (NeurIPS 2024 Datasets and Benchmarks)](https://arxiv.org/abs/2406.12036) | Clinical | Benchmark of 55 calculators; errors come from extraction, rule choice and arithmetic | The benchmark already used here |
| [TR2MTL (arXiv 2406.05709)](https://arxiv.org/abs/2406.05709) | Driving | GPT-4 and GPT-3.5 translate traffic rules into metric temporal logic, with a human in the loop | 35%: text to logic, but offline rules, large models, no solver answers |
| [Structured Four-Stage Legal Translation: Traffic Rules to Prolog (arXiv 2609.20334)](https://arxiv.org/abs/2609.20334) | Driving | Four-stage translation from traffic law to Prolog | 35%: date and content not confirmed; treat with caution |
| [Integrating Legal and Logical Specifications for Automated Driving: A Survey (arXiv 2510.25386)](https://arxiv.org/abs/2510.25386) | Driving | Survey of formal rule specifications in perception, prediction and planning | Background |
| [Bridging Language Models and Formal Methods for Intent-Driven Optical Network Design (arXiv 2509.22834)](https://arxiv.org/abs/2509.22834) | Networks | An LLM parses the operator's request; a formal planner (PDDL) checks feasibility | 45%: request to formal form to solver check; large models |
| [Intent-Based Network for RAN Management with LLMs (arXiv 2507.14230)](https://arxiv.org/abs/2507.14230) | Networks | LLM agents turn requests into structured JSON configurations | 35%: agents; the translation is not checked |
| [TopoIntent (arXiv 2608.13389)](https://arxiv.org/abs/2608.13389) | Networks | Compiles security requests into network topologies that pass compliance checks | 40%: from the search summary only |
| [Agentic AI Empowered Intent-Based Networking for 6G (arXiv 2601.06640)](https://arxiv.org/abs/2601.06640) | Networks | Multi-agent decomposition of requests into network-slice configurations, scored against expert configurations | 30% |

The general translate-then-solve and candidate-choice literature (Logic-LM, LINC, SatLM, Faithful CoT, the Thatikonda et al. papers, Yang, Ishay and Lee on CLUTRR, self-consistency, trained verifiers, SummaC, and others) is in the interactive report's Direction section.

### 6.5 The research gap

The most defensible gap combines the three points of Section 6.3. Working title: **"Small local translators with checked choice and abstention: when do they beat rules on practical text?"**

- **No measured tipping point.** No work found measures where a small trained translator starts beating hand-written rules as wording becomes more open.
- **Domain work uses large models.** The medical, driving and network papers translate with frontier or large models; small local models remain open.
- **Translations are not checked.** Those papers check formats or final outputs, not whether the text supports each translated statement before solving.

### 6.6 Suggested order of work

| Priority | Work | Settles | Cost |
|---|---|---|---|
| 1 | Apply the existing pipeline (samples plus the combined score, rules first, abstention) to MedCalc-Bench Verified with the X2 translators already trained. The entailment check must be adapted to statements such as "the note supports creatinine = 1.2 mg/dL" | Whether checked choice and abstention close part of the gap between small local models (77.5%) and large models with tools (86.7%) | Translators exist; code for the adapted check, then sampling and scoring runs |
| 2 | Simulated patient records with exact answers, written at controlled levels from templated to paraphrased to clinician-style; rules, the small translators and the hybrid on each level | Where the tipping point between rules and small translators lies: the main result of the gap above | New generator; choosing the paraphrasing model is the open design question, since generated wording may not resemble real notes |
| 3 | Network requests in plain text, translated into constraints for a path solver | Whether the pattern holds in a second practical domain | New data and solver |
| – | Autonomous driving | Not now: the input is not text, and the parts that are text (laws, incident reports) are outside the driving loop | – |

Only item 1 is small enough for the cluster time remaining before December 1, 2026. Each item would need its own plan section, written before its results exist.
