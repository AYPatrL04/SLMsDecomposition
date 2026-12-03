# Small Language Models for Long Reasoning Chains: Results Report

*Status: December 2, 2026, 8:45 pm PST. Nothing is running; Section 11.12 lists every study. Development results are labelled as such; pre-registered tests used unseen data.*

For the design, see the [experiment plan](LEARNED_PIPELINE_EXPERIMENT_PLAN.md); for the frozen tests, see the [analysis specification](../experiments/1-ladder/LADDER_ANALYSIS_SPEC.md).

## How this report is organised

The section numbers are kept stable because the plan, the READMEs and the web report cite them.

| Part | Sections | What it covers |
|---|---|---|
| Component ladder (P1–P5, November 22–25) | 1–10 | One 4B adapter replaces programmed parts of a MathGAP solver one at a time; three seeds; Holm-corrected confirmation |
| Translation: the model only translates, code solves | 11.1–11.11, 11.13 | CLUTRR, ProofWriter and MedCalc; choice among sampled translations; rules first; fresh test sets |
| Reliability: knowing when to stop and where it went wrong | 11.7, 11.8, 11.16 | The risk–coverage ledger, pointing at the wrong sentence, sampling only where unsure |
| Step solving with the structure supplied | 11.14 | B0: trained and frozen step solvers at 0.8B, 2B and 4B; the step checks (SBD, SBD2, SBD3) |
| Design reading | 11.15 | Model, code or both for each part, and the smallest neural setup |
| The graph built from translations, end to end | 11.17–11.19, 11.21, 11.22 | G0/G1 (graph checks and review), C1-dev (solver on translated graphs), TR1 (re-translation), B1 (pre-registered, fresh passages), C1S (seeds) |
| A task code cannot solve | 11.20, 11.23 | MuSiQue: frozen-model pilot (D0) and the unified pipeline |
| One pipeline across five task families | 11.23, 11.24 | U0 (one format), U1 (one translator and one step solver), U2 (which signal predicts failure), MuSiQue retrieval and hop controls |
| Status | 11.12 | Every study since November 28, with status and what it decides |
| Appendix | – | The status note this report carried until December 2 |

## Key findings, with the numbers

**Decomposition and the ladder (Sections 1–10).**
- Short chunks beat answering the whole question: at D16, L1 95.3% against Direct 3.1% (three seeds, Holm p < 10⁻¹⁰⁰); at D32, L1 96.9% against Direct 2.7%.
- An executed (code) merge scores 96.5–96.9% on all five panels for seed 17.
- Learned routing, a learned final evaluator and learned-versus-code checking were not supported (Section 10.2).
- Two trace-reading bugs found on November 25 handicapped the feedback merger. The frozen results stand as run; the re-runs with the fixes are in Section 7.7.

**Translation, with code solving (11.1–11.10, 11.13).**
- **Small trained translators work:**
  - ProofWriter: 0.8B 95.6%, 4B 96.9–98.9%;
  - MedCalc: 0.8B 74.5%, 4B 77.5%;
  - for comparison, a frozen 4B reasoning step by step gets 40.8% on CLUTRR and 68.9% on ProofWriter.
- **On unseen CLUTRR stories:**
  - choosing among sampled translations reaches 92.1–92.6% (fresh set 5, three training seeds);
  - rules first with a neural fallback reaches 94.4% (fresh set 4) and 94.8–95.5% (fresh set 5).
- **MedCalc:** neither pre-registered reliability test held. It is about 97% accurate on the half of items it answers.

**Reliability (11.7, 11.8, 11.16; pre-registered on fresh set 6).**
- **Pointing:** the least confident sentence on a wrong answer's path is the mistranslated one in 60% of cases, against 14% by chance.
- **Repair:** correcting that one sentence fixes 55% of wrong answers.
- **Cost:** sampling only uncertain sentences matches sampling every sentence 16 times (92.6% against 92.7%) with 23% of the generations. Rules first, the cascade reaches 94.9%.

**Step solving with the structure supplied (11.14).**
- **Trained solvers reach the ceiling.** The trained 0.8B (LoRA) answers 100%, 100% and 98.4% of 16-update dev questions at 1, 2 and 4 updates per call; the 2B and 4B do the same.
- **Frozen models do not:**
  - frozen 0.8B: 1.6%;
  - frozen 2B at one update per call: 84.4%, the frozen bar;
  - frozen 4B: 70.3% at best, held back by a format slip.
- **LoRA beats full fine-tuning:** training all weights reaches only 61%.
- **Step checks rank errors.** On solvers that err, the weakest step's probability cuts the final step's ranking error by 27–82%, and the code check by 65–97%. The model reviewing its own step is near random for the 0.8B.

**The graph built from translations (11.17–11.19, 11.21, 11.22).**
- **Code checks catch structure, not direction.** They flag all 98 structurally wrong graphs but only 10 of 715 flipped comparisons (G0).
- **Other translators catch direction.** Their probability finds the flipped comparisons (AUROC 0.95–0.99, G1).
- **Repair by weaker models hurts the best translator.** Repair by the other translators' vote helps the 2B and 4B translators but hurts the 0.8B. Re-translation with the same small models gains at most 1.1 points (TR1).
- **The trained solver adds no errors at one update per call.** On translated graphs it scores 83.8% against code's 83.6% (C1-dev). This holds for three training seeds: at most 0.8% of errors are its own (C1S).
- **B1, pre-registered, 768 fresh passages: all four tests hold.**
  - trained 0.8B solver 69.8% against the frozen 2B's 61.8%, and the trained 4B's 69.7%;
  - ranking error 0.141 by weakest step × weakest sentence, against 0.251 by the final step;
  - pointing 40.5% against 3.4% by chance.

  Caveats: its passages are 384 problems in two wordings, so its intervals are too narrow, and its merge was a model call.

**A task code cannot solve, and one pipeline for five task families (11.20, 11.23, 11.24).**
- **D0, frozen models on MuSiQue** (500 dev questions, exact match, directly / reasoning first / hop by hop with the gold decomposition):

  | Frozen model | Directly | Reasoning first | Hop by hop |
  |---|---|---|---|
  | 0.8B | 16.4% | 20.2% | 24.6% |
  | 2B | 28.2% | 36.4% | 36.4% |
  | 4B | 34.0% | 46.0% | 40.2% |

- **U0:** one shared line format, graph builder and code executor reproduce all 6,912 gold dev answers of MathGAP, CLUTRR, ProofWriter, MuSiQue and MedCalc.
- **U1: one 0.8B translator against each task's own translator:**
  - CLUTRR +0.9 points;
  - MedCalc −2.0;
  - ProofWriter −2.2;
  - **MathGAP −29.5**: a held-out wording is lost to interference between tasks, and adding the 814 capped MathGAP examples changes nothing.
- **Formal steps stay in code.** Letting the 0.8B do kinship composition costs 30.7 points.
- **MuSiQue:** the unified 0.8B pipeline reaches 34.6% (selected checkpoints; 38.8% for the full-epoch pair), against 20.2% for a frozen 0.8B and 46.0% for a frozen 4B.
- **Where the MuSiQue gap comes from** (development controls, Section 11.23):
  - giving each hop all paragraphs instead of the top ten changes little (39.4% against 38.0%; +1.4, −1.0 to +4.0) at 86% more input tokens;
  - the gold decomposition adds 5.6 points (to 44.4%);
  - gold answers to the earlier hops add another 11.8 (to 56.2%);
  - guaranteeing the supporting paragraph adds 1.0 (57.2%).

  So the losses are mostly in decomposition and in errors carried from hop to hop. Reading itself still misses a third of hops (67.1% of reads right).
- **U2, which signal predicts failure:** two-seed cross-scoring had the higher AUROC at every boundary, for example MuSiQue reads 0.845 against 0.699 and 0.703 for the synthetic and real-error 0.8B verifiers. It also ranked answers better on CLUTRR, MedCalc and MuSiQue. The verifiers ranked better only on MathGAP (AURC 0.192 against 0.219), and pointed at errors half as often there (21.1% against 42.9%). On learned ProofWriter rule steps the synthetic verifier's AUROC was 0.001: it was confident on exactly the failed steps. The real-error verifier (1.6% real pairs) showed no consistent gain over the synthetic one.

**What did not work, consistently.** Every small-model judge either lost to plain token probabilities or failed outright:
- the learned 0.8B verifiers V1 and V2 lost to them on real errors;
- self-review is near random at 0.8B;
- feedback repair was no better than another sample;
- repair by weaker reviewers hurt the best translator;
- re-translating with the same small translators gained at most 1.1 points (TR1).

The review's role is to flag, rank and stop early, not to rewrite.


## 1. Summary of the component ladder (P1–P5)

1. **Splitting each chain into short chunks holds up with depth, and whole-question methods fail.** The reference pipeline L1 answers 63/64 questions at depth 32 (D32). L0, which uses the same chunks with no carry check and an executed merge, answers 64/64, so in development the carry check did not look necessary at depth. The larger D32 confirmation panel (256 questions) qualifies this: L1 gets 96.9% and L0 93.4%, and all 17 of L0's wrong answers come from wrong amounts that L1's check repairs. Trained Direct gets 1/64, a vote of three samples 0/64, and Review 2/64. The flat one-call-per-operand baseline falls from 42/64 at U16a to 20/64 at D32. The prompts are short (about 1,190 input tokens for Direct at D32, instructions included), so the failure comes from depth, not from the length of the input.
2. **A single whole-question program fails at depth.** The PAL baseline (B6) gets 0–3/64 on every 64-question panel. Programs written one chunk at a time and then executed (L0p) get 56–63/64.
3. **The learned router failed Gate A.** After one revision it completed 66% of routes at D8 and 14% at D16. L2 was 21 points below L1 at D8. Following the plan, verification and evaluation were studied with oracle routes.
4. **The learned carry verifier passes Gate B on every panel.** It wrongly flags 1.4–6.2% of correct carries (limit 10%) and catches 19 of 25 wrong carries in total. Its benefit is small: L3o beats L2no by 0–5 questions per panel.
5. **The learned final evaluator fails.** It keeps 64–70% of answers, and those kept answers are no more accurate than all answers together. Deterministic certification keeps 75–92%, and every answer it keeps is correct.
6. **Most errors are negative answers that the merger gets wrong when it has no checker feedback.** Conditions without feedback (L2no, L3o) lose almost only negative-answer questions. At D32 no carry was wrong, and L1's 5-question lead over L2no comes entirely from the merge feedback. Every training answer is positive, which is the likely cause.
7. **Training runs vary noticeably.** Three seeds of the same A1 setup scored 105, 116 and 119/128 with L1 at D8.
8. **The P5 confirmation (three seeds, D8 and D16, Holm-corrected) confirms the main claims.** A result counts as confirmed only if seeds 2 and 3 point the same way as seed 17 (Section 7.1).
   - **Confirmed:** chunking beats Direct, the vote of three, Flat and the whole-question program at D16, on every seed (H2a–d: +86 to +95 points against the whole-question methods, +39 to +63 against Flat). The learned verifier beats no check on every seed, by a small margin (H3a: +1.8 to +4.9 points).
   - **Not supported on any seed:** learned routing (H1: −17, −41 and −34 points) and the learned final gate (H4: it keeps 61–74% of answers, below the 90% floor).
   - **Not confirmed:** learned verification as good as deterministic checking (H3b). It fails for seeds 17 and 2 and passes for seed 3 only because the trace bug handicapped seed 3's L1.
   - **Text chunks beat program chunks at D16 on every seed (H5),** but the size is not reliable: −4.9 points for seed 17, −35 and −33 for seeds 2 and 3. For seed 17 the gap comes from chunk programs that leave out the carry line (Section 7.6). For seeds 2 and 3 it comes almost entirely from a second trace bug (Section 7.7); with the fixes, the gap is a few points and its direction differs by seed (point 10).
   - **The executed merge beats the neural merger on every seed in direction (H6),** but seed 2's +1.4 points is not significant, and the trace bug inflates seeds 17 and 3 (+5.9 and +14.6). Not reliably confirmed.
   - **The descriptive panels (seed 17) agree.** At D32, L1 gets 96.9%, Flat 27.7% and Direct 2.7%. The executed merge L1m scores 96.5–96.9% on all five panels, and the learned verifier passes Gate B on all five.
9. **Two trace-reading bugs handicapped the feedback merger (found and fixed November 25; Section 7.7).** Chunk models sometimes copy the prompt's original-ID note: text chunks label lines `S1=R6:`, and chunk programs write comments like `# R14`. The code read only `S1:` and `# S1`, so those lines were dropped or marked invalid. The source check then wrongly told the merger an amount was unsupported, and the merger re-solved the whole chain instead of subtracting, often wrongly. How often this happens depends strongly on the seed. It explains most of seed 3's low L1 at D8 (80 of 102 wrong answers) and most of seeds 2 and 3's huge program-chunk gap at D16 (182 of 208 and 224 of 231 of L1p's wrong answers). **H6 is probably overstated, H5's size is overstated for seeds 2 and 3, H3b is skewed against L1,** and H2c's margin over Flat is somewhat overstated (at least about 26 points remain). The frozen results stay as run.
10. **Exploratory re-runs with the fixes bear this out (Section 7.7).** L1 at D8 rises to 95.3%, 94.7% and 92.0% for seeds 17, 2 and 3 (from 90.8%, 94.5% and 80.1%). L1p at D16 rises to 91.6%, 89.8% and 94.7% (from 90.4%, 59.4% and 54.9%). L1m does not change, and Flat at D16 improves only for seed 17 (56.4% → 68.8%). Re-tested with the fixed conditions: the executed merge's lead (H6) shrinks to +1.2, +1.2 and +2.7 points, significant for seed 3 only; the learned verifier (H3b) fails noninferiority on all three seeds; chunking still beats Flat by 27–67 points (H2c); and the difference between text and program chunks (H5) shrinks to a few points with no consistent direction: text chunks lead by 4.5 and 5.1 points for seeds 17 and 2, program chunks by 2.5 for seed 3. L1 at D16 rises to 96.1%, 94.9% and 92.2% (from 95.3%, 94.5% and 87.5%). These numbers are exploratory and do not replace the frozen tests.

## 2. Setup in brief

- **Model:** Qwen3.5-4B (revision `851bf6e8`), loaded in bf16 on one RTX A6000.
- **Adapters:** rank-16 LoRA on the attention projections, trained on short chains only.
  - **A0** is the original study adapter: 2,688 examples, 336 updates.
  - **A1** is one shared adapter for every ladder role: 8,199 examples, 1,025 updates.
- **Task:** MathGAP two-chain signed comparisons. The answer is the difference between two people's amounts, each reached through a chain of comparison statements.
- **Panels:** answers are balanced across positive, negative and zero.

| Panel | Updates per operand | Development questions | Average input tokens for Direct (instructions included) |
|---|---|---:|---:|
| D8 | 8 + 8 | 128 | — |
| D16 | 16 + 16 | 128 | — |
| D16n | 16 + 16, extended name pool | 64 | 690 |
| D32 | 32 + 32 | 64 | 1,187 |
| U16a | 4 + 12 | 64 | 448 |
| U16b | 2 + 14 | 64 | 447 |

D8 and D16 were not run with Direct during development, so no input size was measured for them.

**Conditions** (the full definitions are in the analysis specification):

| ID | What it is |
|---|---|
| B1 / B2 / B3 | Trained Direct / whole-question Review / majority of 3 Direct samples |
| B4 | Flat: oracle route, one call per operand, Compact merge with feedback |
| B5 | Symbolic solver (ceiling, no model calls) |
| B6 | Whole-question program, executed (PAL) |
| L0 | Oracle route, 4-update chunks, merge executed by code |
| L1 | Oracle route, chunks, deterministic carry check and replacement, Compact merge with checker feedback (reference pipeline) |
| L2m / L2 | Learned router without / with the structural route check; otherwise as L1 |
| L2no | Oracle route, no carry check, Compact merge without feedback |
| L3o | L2no plus the learned carry verifier with one retry |
| L4o / L4do | L3o plus a learned evaluator / deterministic certification as a final accept-or-abstain gate |
| L0p / L1p | L0 / L1 with chunks written as programs |
| L1m | L1 with a model-written merge program, executed |

## 3. P1: environment baseline

The retrained A0 replayed the original 1,024-question study panel on the server. Compact scored 1,003, against the archived 1,012, a difference of 0.9 points, within the 3-point gate. Every arm was within 3 points of its archived result. Whole-question arms gained 2–3 points and decomposed arms lost up to 1.2. Token use matches the archive to within 0.5%. The server is about 2.8 times slower (different hardware and software). Details: [P1_ARCHIVED_COMPARISON.md](../experiments/1-ladder/results/P1_ARCHIVED_COMPARISON.md).

## 4. P2: learned routing

### 4.0 What routing is

*Routing* means finding which statements form each person's chain, and in what order. Here is a real D8 development question (`mg-ladder-7bb022b275f71c0a6e3a`). The statements are numbered S1–S18 in document order:

```
S1  Logan has 17 paintings fewer than Jackson.
S2  Lily has 3 paintings more than Elijah.
S3  Henry has 12 paintings less than Liam.
S4  Sophia has 16 paintings more than Avery.
S5  Nathan has 14 paintings less than Liam.
S6  Lucy has 8 paintings.
S7  Jacob has 2 paintings more than Evelyn.
S8  Grace has 6 paintings.
S9  Elizabeth has 9 paintings less than Jackson.
S10 Grace has 3 paintings more than Nathan.
S11 Henry has 3 paintings fewer than Andrew.
S12 Lucy has 10 paintings fewer than Sophia.
S13 Emma has 12 paintings fewer than Jacob.
S14 Samuel has 11 paintings more than Avery.
S15 Samuel has 10 paintings fewer than Logan.
S16 Christopher has 12 paintings more than Andrew.
S17 Christopher has 13 paintings fewer than Evelyn.
S18 Elizabeth has 3 paintings less than Lily.
How many paintings does Emma have less than Elijah?
```

Emma's amount comes from the chain that starts at a directly stated amount and ends at Emma:

S8 Grace = 6 → S10 Nathan = 3 → S5 Liam = 17 → S3 Henry = 5 → S11 Andrew = 8 → S16 Christopher = 20 → S17 Evelyn = 33 → S7 Jacob = 35 → S13 Emma = 23

This ordered list, `[8, 10, 5, 3, 11, 16, 17, 7, 13]`, is Emma's **route**. Elijah's route uses the other nine statements, `[6, 12, 4, 14, 15, 1, 9, 18, 2]`, and gives 31. The answer is 31 − 23 = 8. The statements are shuffled and the two chains are mixed together, so finding a route is real work.

**Why the route matters.** Each operand's route is cut into chunks of 4 updates, and each chunk call sees only its own statements. If the route is wrong or incomplete, the chunks compute the wrong thing, or the question cannot be answered.

**Oracle routes** (L1, L2no, L3o, L4o, L4do, and the B4 and program conditions) are copied from the answer key. These conditions measure everything except finding the route.

**Learned routing** (L2 and L2−) has the A1 model find the route itself. It works backward from the person asked about, following at most 3 statements per call:

```
Call 1, starting from Emma:
  S13: Emma from Jacob
  S7: Jacob from Evelyn
  S17: Evelyn from Christopher
  Continue: Christopher

Call 2, starting from Christopher. The prompt adds "You reached Christopher through S17, so do not use S17 again":
  S16: Christopher from Andrew
  S11: Andrew from Henry
  S3: Henry from Liam
  Continue: Liam

Call 3, starting from Liam (do not use S3 again):
  S5: Liam from Nathan
  S10: Nathan from Grace
  Anchor: S8
```

- **L2** checks each call deterministically. Each cited statement must name the current person and link to the next one. Reused statements, loops, wrong anchors and malformed lines are rejected. A rejected call gets one retry with the reason added, and a second failure leaves the operand without a route.
- **L2−** accepts the router's output without the check.
- Each question allows at most 16 router calls.

**Training.** A1 saw 1,927 router examples like these calls, built from the gold chains of the short training questions. Each starts at the target or partway along the chain, and follows a budget of 1–4 statements. The test-time budget is 3. "Learning the routing" asks whether, after that training, the 4B model produces correct routes on new, deeper questions.

**What makes it hard.** Each middle person appears in two statements. Christopher is in S16 and S17, for example. The router has to take the one that leads further back, not the one it arrived through. The first attempt did not tell it which statement that was, and most of its errors were turning back the way it came (Section 4.1). Longer chains also give more chances for a wrong link, a malformed line or a wrong anchor.

### 4.1 Results

| Run | Panel | L1 | L2− | L2 | Complete routes (L2) |
|---|---|---:|---:|---:|---:|
| First attempt (`p2-router-1`) | D8 | 80 | 17 | 20 | 6/128 |
| | D16 | 74 | 4 | 6 | 0/128 |
| Revision 1 (`p2-router-2`) | D8 | 116 | 75 | 89 | 85/128 |
| | D16 | 124 | 18 | 25 | 18/128 |

- **First attempt.** 107 of 163 cycle errors were the router turning back through the statement it had just used to reach a person. The prompt did not say which statement that was.
- **Revision 1.** Each continuation prompt, and the matching training examples, now ends with "You reached <holder> through S<n>, so do not use S<n> again". Cycle errors at D8 fell from 163 to 4. At D16 the errors are spread out: 48 wrong links, 39 format errors, 34 bad anchors and 25 cycles. No single fix is obvious.
- **Gate A** (complete routes ≥ 90% and L2 within 3 points of L1 at D8) **failed twice**. As the plan prescribes, P3–P5 use oracle routes. L2 is still run once on the D8 confirmation panel, for H1.
- **The checked router costs more.** At D16, L2 averaged 15.7 calls and 8,913 input tokens per question, against 10.0 calls and 3,395 tokens for L1.

### 4.2 A0 check

The first A1's L1 score at D8 (80/128) was low. The same pipeline with A0 scored 110/128 (positive 41/43, negative 28/43, zero 41/42). So the problem was in that particular A1, not in the panel. Revision 1's A1 scored 116.

## 5. Seed variance

| A1 | L1 on D8 | Positive | Negative | Zero |
|---|---:|---:|---:|---:|
| First attempt, seed 17 (before revision 1) | 80 | 29/43 | 23/43 | 28/42 |
| Revision 1, seed 17 | 116 | 39/43 | 38/43 | 39/42 |
| Revision 1, seed 2 | 119 | 40/43 | 40/43 | 39/42 |
| Revision 1, seed 3 | 105 | 37/43 | 31/43 | 37/42 |

The seed changes only the adapter's starting values and the order of examples. The three revision-1 seeds span 14 questions (11 points). Most of the spread is in negative answers, from 31 to 40 correct. The 80 from the first attempt is below all three, and its training data differed slightly (510 router examples gained the arrival line). It is most likely an unlucky run. A comparison based on one seed cannot detect differences of about 10 points. P5 therefore runs every hypothesis with three seeds.

## 6. P3 and P4: verification, evaluation, depth and branching

All runs use revision 1's seed-17 A1. P3 covered D8 and D16 (128 questions each). P4 covered U16a, U16b, D16n and D32 (64 questions each, plus the baselines).

### 6.1 Accuracy

| Condition | D8 | D16 | U16a | U16b | D16n | D32 |
|---|---:|---:|---:|---:|---:|---:|
| *n* | 128 | 128 | 64 | 64 | 64 | 64 |
| B1 Direct | — | — | 16 | 24 | 2 | 1 |
| B2 Review | — | — | 25 | 30 | 4 | 2 |
| B3 vote of 3 | — | — | 16 | 24 | 0 | 0 |
| B4 Flat | — | — | 42 | 39 | 36 | 20 |
| B5 symbolic | — | — | 64 | 64 | 64 | 64 |
| B6 whole program | — | — | 1 | 3 | 0 | 0 |
| L0 | — | — | 62 | 62 | 59 | 64 |
| L1 | 116 | 124 | 58 | 61 | 60 | 63 |
| L2no | 103 | 117 | 59 | 58 | 52 | 58 |
| L3o | 108 | 118 | 59 | 60 | 54 | 58 |
| L0p | — | — | 60 | 61 | 63 | 56 |
| L1p | — | — | 60 | 58 | 62 | 58 |
| L1m | — | — | 59 | 59 | 61 | 62 |

L4o and L4do answer the same as L3o; they only decide which answers to keep (Section 6.4).

What this shows:
- **Chunked conditions do not decline with depth.** From U16 (16 updates in total) to D32 (64 in total), L0 and L1 stay between 58 and 64 out of 64. Their errors do not grow with chain length in this range.
- **Whole-question baselines collapse between U16 and D16n.** Both have 16 updates per operand at most, but D16n has 32 in total against U16's 16. Direct drops from 16–24/64 to 2/64.
- **Splitting each operand into chunks matters, not just splitting the two operands.** At D32, the flat baseline B4 (one call per operand) gets 20/64, against L1's 63/64 with 4-update chunks. B4 has the same merge as L1.
- **Unequal branches (U16a, U16b) cause no special trouble** for the chunked conditions.
- **No clear name effect.** L1 scores 93.8% on D16n and 96.9% on D16, a gap within the noise of 64 questions.

### 6.2 Where the errors are: answer sign

| Condition | Panel | Positive | Negative | Zero |
|---|---|---:|---:|---:|
| L1 | D8 | 39/43 | 38/43 | 39/42 |
| L2no | D8 | 41/43 | **26/43** | 36/42 |
| L3o | D8 | 42/43 | **26/43** | 40/42 |
| L1 | D16 | 41/43 | 41/43 | 42/42 |
| L2no / L3o | D16 | 41/43 | **35/43** | 41/42 or 42/42 |
| L1 | D32 | 22/22 | 20/21 | 21/21 |
| L2no / L3o | D32 | 22/22 | **15/21** | 21/21 |
| L1 | D16n | 19/22 | 20/21 | 21/21 |
| L2no | D16n | 20/22 | **12/21** | 20/21 |

Without checker feedback, the merger mostly fails on **negative** answers. Positive and zero answers are almost unaffected. With feedback, as in L1, negative answers are mostly recovered.

Every training answer is positive. The likely explanation is that the merger learned to report an absolute difference, and the feedback, which lists the checked operand values, corrects the sign.

The finding has two consequences:
1. **L1 − L2no mixes two effects:** the deterministic carry check and the merge feedback. At D32 no carry was wrong, so the whole 5-question gap there comes from the feedback. No condition separates the two effects. The analysis specification now reports this descriptively.
2. **The learned verifier (L3o) has no merge feedback,** so it inherits the same sign weakness. That limits what H3b (L3o − L1) can show about verification on its own.

### 6.3 The learned carry verifier

| Panel | Correct carries wrongly flagged | Wrong carries caught | L2no → L3o (questions) |
|---|---:|---:|---:|
| D8 | 31/499 (6.2%) | 11/13 | 103 → 108 |
| D16 | 14/1,021 (1.4%) | 2/3 | 117 → 118 |
| U16a | 11/254 (4.3%) | 1/2 | 59 → 59 |
| U16b | 7/318 (2.2%) | 2/2 | 58 → 60 |
| D16n | 6/507 (1.2%) | 3/5 | 52 → 54 |
| D32 | 8/1,024 (0.8%) | 0/0 | 58 → 58 |

- **Gate B** (at most 10% of correct carries wrongly flagged) **passes everywhere.**
- **Wrong carries are rare:** 25 in total out of more than 3,600 hand-offs. The verifier therefore has little to fix. Its benefit is bounded by how good the chunk calls already are.
- **It costs about 1.7 times the input tokens of L2no** (D32: 11,019 against 6,531 per question) and 10–20% more GPU time.

### 6.4 The final evaluator

| Panel | L3o accuracy (no gate) | L4o learned: kept / accuracy of kept | L4do deterministic: kept / accuracy of kept |
|---|---:|---:|---:|
| D8 | 84.4% | 65.6% / 88.1% | 75.0% / 100% |
| D16 | 92.2% | 69.5% / 88.8% | 92.2% / 100% |
| U16a | 92.2% | 64.1% / 92.7% | 90.6% / 100% |
| U16b | 93.8% | 64.1% / 92.7% | 89.1% / 100% |
| D16n | 84.4% | 67.2% / 83.7% | 82.8% / 100% |
| D32 | 90.6% | 70.3% / 88.9% | 90.6% / 100% |

- **The learned evaluator rejects about a third of answers on every panel.** The answers it keeps are no more accurate than all answers together. On four of six panels (D16, U16b, D16n and D32) they are less accurate. It does not separate right answers from wrong ones.
- **Deterministic certification keeps every correct answer** whose carries and merge it can verify, and nothing wrong.
- H4 requires at least 90% kept and is expected to fail. The evaluator was not revised before the freeze.

### 6.5 Programs

- **Whole-question programs (B6) fail at every depth**, with 0–3 correct out of 64.
- **Chunk programs match text chunks** up to D16n (L0p 63 and L1p 62, against L1 60), then drop at D32 (L0p 56 and L1p 58, against L1 63).
- **The executed merge program (L1m) holds** at 59–62 on all four P4 panels.
- **Confirmation reverses the D16 picture:** on the 512-question D16 confirmation panel, L1p trails L1 by 4.9 points (H5, Section 7).
- **Program chunks are cheaper:** about 35% fewer output tokens than text chunks (D32: 1,056 against 1,598 per question).

### 6.6 Output caps

At D32, the whole-question baselines often hit the 4,096-token output cap: B1 22 of 64 calls, B2 37 of 128, B3 96 of 192. The capped outputs inspected were repetition loops or derailed traces. Uncapped answers have a median of about 1,160 output tokens and a maximum of 3,906. A complete trace fits within the cap, so the cap is not what makes these baselines fail. The caps were frozen unchanged.

### 6.7 Cost per question at D32

| Condition | Calls | Input tokens | Output tokens | GPU seconds (equal share of batch) | Correct |
|---|---:|---:|---:|---:|---:|
| B1 | 1.0 | 1,187 | 2,388 | 22.7 | 1 |
| B3 | 3.0 | 3,560 | 5,889 | 44.5 | 0 |
| B4 | 4.0 | 4,048 | 1,617 | 11.2 | 20 |
| L0 | 17.0 | 5,378 | 1,575 | 9.0 | 64 |
| L1 | 18.0 | 6,568 | 1,598 | 10.1 | 63 |
| L3o | 34.1 | 11,019 | 1,675 | 10.7 | 58 |
| L1p | 17.7 | 6,307 | 1,056 | 7.2 | 58 |

The chunked pipelines make many more calls. Those calls are short and batch well, so they use *less* GPU time per question than Direct. Direct's long, often looping outputs dominate its cost.

## 7. P5 confirmation results

The analysis specification was frozen on November 23, 2026, before any confirmation panel was opened. Seed 17's runs finished on November 24 (PST): D8 at 00:36, D16 at 10:13, D32 at 19:41, U16a at 21:29 and U16b at 23:15. Seed 2 finished at 06:40 and seed 3 at 09:15 on November 25; with seeds 2 and 3 only the conditions named in a hypothesis were run, on D8 and D16. Holm correction over H1–H6 ran as frozen for each seed. D32, U16a and U16b are descriptive (seed 17 only); no hypothesis is tested on them. All three runs were fetched and verified on November 25 (`runs/a6000/p5-confirm-s17-1`, `p5-confirm-seeds-1`, `p5-confirm-s3-1`).

**Confirmation rule (frozen):** a primary claim counts as confirmed only if the seed-2 and seed-3 adapters show an effect in the same direction. Every seed is reported.

### 7.1 Hypotheses after Holm correction, all three seeds

Holm correction runs within each family and seed: 8 tests in the ladder family, 2 in the execution family. Estimates are paired differences in points; "S" marks Holm p < 0.05.

| Test | Panel | Comparison | Seed 17 | Seed 2 | Seed 3 | Verdict |
|---|---|---|---|---|---|---|
| H1 | D8 | L2 − L1, noninferiority, margin −2 | −17.2 [−20.7, −13.9] | −41.0 [−45.3, −36.7] | −34.2 [−38.7, −29.9] | **Not supported on any seed.** Learned routing is far worse |
| H2a | D16 | L1 vs B1 Direct | +92.2 S | +92.6 S | +85.7 S | **Confirmed** |
| H2b | D16 | L1 vs B3 vote of 3 | +94.3 S | +93.9 S | +86.3 S | **Confirmed** |
| H2c | D16 | L1 vs B4 Flat | +38.9 S | +38.9 S | +63.3 S | **Confirmed** (margin somewhat overstated by the trace bug, Section 7.7) |
| H2d | D16 | L1 vs B6 whole program | +95.3 S | +94.5 S | +87.1 S | **Confirmed** |
| H3a | D8 | L3o vs L2no | +3.3 S (Holm p = 0.0009) | +1.8 S (Holm p = 0.047) | +4.9 S (Holm p = 1 × 10⁻⁶) | **Confirmed**, small |
| H3b | D8 | L3o − L1, noninferiority, margin −1 | −1.8 [−4.9, +1.4] | −1.0 [−3.3, +1.4] | +11.3 S [+7.6, +15.0] | **Not confirmed.** Seed 3 passes only because the trace bug handicapped its L1 |
| H4 | D8 | Learned gate: coverage ≥ 0.90 and kept answers more accurate than L3o | keeps 64.8%; 89.5% vs 89.1% | keeps 60.5%; 96.1% vs 93.6% | keeps 74.0%; 90.8% vs 91.4% | **Not supported on any seed** (coverage below 0.90) |
| H5 | D16 | L1p vs L1, two-sided | −4.9 S [−7.4, −2.3] | −35.2 S [−39.5, −30.9] | −32.6 S [−37.5, −27.7] | **Text chunks better on every seed;** the size for seeds 2 and 3 is mostly the program version of the trace bug (Section 7.7) |
| H6 | D8 | L1m vs L1 | +5.9 S [+3.1, +8.6] | +1.4 [−0.8, +3.7], Holm p = 0.31 | +14.6 S [+11.1, +18.2] | **Same direction, not reliably confirmed:** seed 2 shows no significant effect, and the trace bug inflates seeds 17 and 3 |

In short:
- **Confirmed (5):** chunking beats every whole-question baseline and the flat baseline at D16 (H2a–d), and the learned verifier beats no check (H3a).
- **Not supported on any seed (2):** learned routing (H1) and the learned final gate (H4).
- **Not confirmed (1):** learned verification as good as deterministic checking (H3b).
- **H5** finds text chunks better than program chunks on every seed. Its size is unreliable: seeds 2 and 3 were hit hard by the trace bug. With the fixes (exploratory, Section 7.7) it shrinks to −4.5, −5.1 and +2.5 points, so the direction is no longer the same on every seed.
- **H6** points the same way on every seed, but seed 2's effect is not significant and the bug inflates the others. In the exploratory re-runs with the fixes it shrinks to 1–3 points (Section 7.7).

**Accuracy of the hypothesis conditions, all seeds** (512 questions each):

| Condition | D8: seed 17 | D8: seed 2 | D8: seed 3 | | Condition | D16: seed 17 | D16: seed 2 | D16: seed 3 |
|---|---:|---:|---:|---|---|---:|---:|---:|
| L1 | 90.8% | 94.5% | 80.1% | | L1 | 95.3% | 94.5% | 87.5% |
| L2 | 73.6% | 53.5% | 45.9% | | B1 Direct | 3.1% | 2.0% | 1.8% |
| L2no | 85.7% | 91.8% | 86.5% | | B3 vote of 3 | 1.0% | 0.6% | 1.2% |
| L3o (= L4o) | 89.1% | 93.6% | 91.4% | | B4 Flat | 56.4% | 55.7% | 24.2% |
| L1m | 96.7% | 95.9% | 94.7% | | B6 whole program | 0.0% | 0.0% | 0.4% |
| | | | | | L1p | 90.4% | 59.4% | 54.9% |

- **Seeds differ most where the trace bug bites:** L1 at D8 for seed 3, L1p at D16 for seeds 2 and 3. The conditions it does not reach agree closely across seeds: L1m 94.7–96.7%, L3o 89.1–93.6%, Direct 1.8–3.1%.
- **Learned routing is worse for seeds 2 and 3** (L2 46–54% against 74% for seed 17), although all three were trained on the same frozen mixture. Routing depends strongly on the training seed; the cause has not been examined.
- **Seed 3's Flat (24.2%) is low for another reason:** most of its wrong answers have a wrong amount, and only 10 come from a re-solved merge with both amounts right.

**Seed 17 in detail**, with development indications:

| Test | Panel | Comparison | Estimate [95% CI]; gains and losses | Holm p | Seed 17 result | Development indication |
|---|---|---|---|---:|---|---|
| H1 | D8 | L2 − L1, noninferiority, margin −2 | −17.2 points [−20.7, −13.9]; 6 gains, 94 losses | 1.0 | **Not supported** | Fail, as predicted |
| H2a | D16 | L1 vs B1 Direct | +92.2 points [+89.8, +94.3]; 472 gains, 0 losses | < 10⁻¹⁰⁰ | **Supported** | Pass, as predicted |
| H2b | D16 | L1 vs B3 vote of 3 | +94.3 points [+92.2, +96.3]; 483 gains, 0 losses | < 10⁻¹⁰⁰ | **Supported** | Pass, as predicted |
| H2c | D16 | L1 vs B4 Flat | +38.9 points [+34.4, +43.4]; 205 gains, 6 losses | 4 × 10⁻⁵² | **Supported** | Pass, as predicted |
| H2d | D16 | L1 vs B6 whole program | +95.3 points [+93.4, +97.1]; 488 gains, 0 losses | < 10⁻¹⁰⁰ | **Supported** | Pass, as predicted |
| H3a | D8 | L3o vs L2no | +3.3 points [+1.8, +5.1]; 19 gains, 2 losses | 0.0009 | **Supported** | Pass, as predicted |
| H3b | D8 | L3o − L1, noninferiority, margin −1 | −1.8 points [−4.9, +1.4]; 29 gains, 38 losses | 1.0 | **Not supported** | Fail, as predicted, but much closer than development's −6.2 |
| H4 | D8 | Learned gate: kept-answer accuracy vs L3o | 64.8% kept; 89.5% of kept answers right vs 89.1% overall (+0.4 [−1.6, +2.4]) | 1.0 | **Not supported** (coverage below 0.90) | Fail, as predicted |
| H5 | D16 | L1p vs L1, two-sided | −4.9 points [−7.4, −2.3]; 10 gains, 35 losses | 0.0002 | **Significant difference, in favour of text chunks** | Mixed: L1p ahead on D16n (62 vs 60 of 64), behind on D32 (58 vs 63) |
| H6 | D8 | L1m vs L1 | +5.9 points [+3.1, +8.6]; 42 gains, 12 losses | 0.0001 | **Supported** | Not measured in development |

**Read H3b, H5, H6 and H2c with Section 7.7 in mind.** Two trace-reading bugs, found after these results, misled the feedback merger used by L1, L1p and Flat. The tables above stay as frozen and run. H1, H2a, H2b, H2d, H3a and H4 are hardly affected. In the exploratory re-runs with the fixes (Section 7.7), H6 shrinks to +1.2, +1.2 and +2.7 points, H3b fails on all three seeds, H2c's margin for seed 17 falls to 27.3 points, and H5 shrinks to −4.5, −5.1 and +2.5 points, so its direction is no longer the same on every seed.

Sections 7.2–7.6 give seed 17's full results on all five panels.

### 7.2 Accuracy on D8 (512 questions: 171 positive, 171 negative, 170 zero)

| Condition | Correct | % | Positive | Negative | Zero |
|---|---:|---:|---:|---:|---:|
| B1 Direct | 133 | 26.0 | 43 | 48 | 42 |
| B2 Review | 178 | 34.8 | 57 | 58 | 63 |
| B3 vote of 3 | 124 | 24.2 | 39 | 39 | 46 |
| B4 Flat | 364 | 71.1 | 123 | 116 | 125 |
| B5 symbolic | 512 | 100 | 171 | 171 | 170 |
| B6 whole program | 5 | 1.0 | 1 | 3 | 1 |
| L0 | 477 | 93.2 | 163 | 159 | 155 |
| L1 | 465 | 90.8 | 165 | 146 | 154 |
| L2 (learned routes) | 377 | 73.6 | 134 | 112 | 131 |
| L2no | 439 | 85.7 | 163 | 122 | 154 |
| L3o (= L4o = L4do) | 456 | 89.1 | 168 | 126 | 162 |
| L0p | 495 | 96.7 | 166 | 167 | 162 |
| L1p | 482 | 94.1 | 166 | 156 | 160 |
| L1m | 495 | 96.7 | 170 | 156 | 169 |

### 7.3 Accuracy on D16 (512 questions: 171 positive, 171 negative, 170 zero)

L2 was not run on D16; H1 is tested on D8 only.

| Condition | Correct | % | Positive | Negative | Zero |
|---|---:|---:|---:|---:|---:|
| B1 Direct | 16 | 3.1 | 5 | 2 | 9 |
| B2 Review | 43 | 8.4 | 11 | 12 | 20 |
| B3 vote of 3 | 5 | 1.0 | 2 | 0 | 3 |
| B4 Flat | 289 | 56.4 | 109 | 86 | 94 |
| B5 symbolic | 512 | 100 | 171 | 171 | 170 |
| B6 whole program | 0 | 0.0 | 0 | 0 | 0 |
| L0 | 487 | 95.1 | 164 | 164 | 159 |
| L1 | 488 | 95.3 | 169 | 154 | 165 |
| L2no | 441 | 86.1 | 164 | 118 | 159 |
| L3o (= L4o = L4do) | 447 | 87.3 | 166 | 120 | 161 |
| L0p | 473 | 92.4 | 159 | 156 | 158 |
| L1p | 463 | 90.4 | 159 | 144 | 160 |
| L1m | 495 | 96.7 | 171 | 156 | 168 |

### 7.4 Accuracy on D32, U16a and U16b (descriptive; 256 questions each: 86 positive, 85 negative, 85 zero)

| Condition | D32 | U16a | U16b | Negative answers right (D32 / U16a / U16b) |
|---|---:|---:|---:|---:|
| B1 Direct | 7 (2.7%) | 76 (29.7%) | 78 (30.5%) | 0 / 19 / 24 |
| B2 Review | 6 (2.3%) | 106 (41.4%) | 107 (41.8%) | 0 / 30 / 31 |
| B3 vote of 3 | 1 (0.4%) | 65 (25.4%) | 69 (27.0%) | 0 / 18 / 20 |
| B4 Flat | 71 (27.7%) | 177 (69.1%) | 158 (61.7%) | 22 / 54 / 45 |
| B5 symbolic | 256 (100%) | 256 (100%) | 256 (100%) | 85 / 85 / 85 |
| B6 whole program | 1 (0.4%) | 7 (2.7%) | 8 (3.1%) | 0 / 3 / 2 |
| L0 | 239 (93.4%) | 242 (94.5%) | 248 (96.9%) | 82 / 80 / 82 |
| L1 | 248 (96.9%) | 236 (92.2%) | 247 (96.5%) | 82 / 77 / 80 |
| L2no | 221 (86.3%) | 224 (87.5%) | 228 (89.1%) | 64 / 63 / 63 |
| L3o (= L4o = L4do) | 226 (88.3%) | 233 (91.0%) | 233 (91.0%) | 64 / 65 / 65 |
| L0p | 231 (90.2%) | 243 (94.9%) | 247 (96.5%) | 77 / 78 / 81 |
| L1p | 234 (91.4%) | 234 (91.4%) | 241 (94.1%) | 75 / 75 / 78 |
| L1m | 247 (96.5%) | 248 (96.9%) | 248 (96.9%) | 79 / 79 / 78 |

### 7.5 Other measurements

- **Depth breaks the whole-question methods and not the chunked ones.** From D8 to D16, Direct falls from 26.0% to 3.1%, Review from 34.8% to 8.4%, the vote of three from 24.2% to 1.0%, and Flat from 71.1% to 56.4%. L1 rises from 90.8% to 95.3%, L0 from 93.2% to 95.1%, and L1m stays at 96.7%. L1 also scored higher on D16 than on D8 in development. At D16 the vote of three hit the 4,096-token output cap in 295 of its 1,536 calls, and Direct in 49 of 512.
- **Executed merges are the most accurate pipeline on both panels.** L1m gets 96.7% on D8 and D16. At D8 its gain over L1 is mostly on negative and zero answers (H6). At D16 the gain is smaller: 7 questions (1.4 points), not tested.
- **Program chunks fall behind text chunks at D16.** At D8 they were ahead: L1p 94.1% and L0p 96.7%, against L1 90.8% and L0 93.2%. At D16 they are behind: L1p 90.4% and L0p 92.4%, against L1 95.3% and L0 95.1%. L1p's losses against L1 are spread over positive (159 against 169) and negative answers (144 against 154). Section 7.6 traces the cause: carried-in chunk programs that leave out the carry line and so do not run. Program chunks still use about 30% fewer output tokens (D16: 575 against 825 per question).
- **The learned verifier passes Gate B on both panels.** On D8 it wrongly flagged 84 of 2,010 correct carries (4.2%) and caught 30 of 38 wrong ones (79%). On D16 it wrongly flagged 72 of 4,071 (1.8%) and caught 13 of 25 (52%). At D16, L3o beats L2no by only 6 questions (447 against 441).
- **Merge feedback, not carry checking, explains most of L1's lead over the oracle-route conditions without feedback.** At D16, L1 beats L2no by 47 questions, and 36 of those are negative answers. L1 beats L3o by 41 questions; that comparison is descriptive at D16.
- **Learned routing** completed routes for 346 of 512 D8 questions (67.6%), the same as in development (66%).
- **Deterministic certification** kept 82.4% of answers on D8 and 85.9% on D16, all correct. The learned evaluator kept 64.8% and 69.7%. On D16 the answers it kept were *less* accurate than all answers together (86.8% against 87.3%).
- **Development and confirmation agree closely for L1:** 90.6% against 90.8% on D8, and 96.9% against 95.3% on D16.
- **Across all five panels (D32, U16a, U16b added):**
  - **Depth.** Direct falls from 26.0% (D8) to 3.1% (D16) and 2.7% (D32), and Flat from 71.1% to 56.4% and 27.7%. L1 goes from 90.8% to 95.3% and 96.9%. At D32 the whole-question baselines hit the output cap often: Direct in 89 of 256 calls, Review in 144 of 512, the vote of three in 345 of 768.
  - **The carry check helps at D32.** L0 (no carry check, executed merge) gets 93.4% against L1's 96.9%. All 17 of L0's wrong answers come from wrong amounts: 8 from first chunks, 6 from middle chunks and 3 from last chunks. L1 loses only 4 amounts, because its check repairs the inner ones. In development, L0 got 64/64 at D32, but 64 questions were too few to show this.
  - **Unequal branches (U16a, U16b) cause no special trouble.** The chunked conditions score 87–97%. L1's 92.2% on U16a is its lowest confirmation score; 14 of its 20 errors are merge errors with both amounts right, and 14 are in questions where the trace-reading bug of Section 7.7 dropped lines.
  - **Executed merges stay the most accurate:** L1m scores 96.5–96.9% on all five panels.
  - **Program chunks trail text chunks again at D32** (L1p 91.4% against L1 96.9%). The cause is the same as at D16 (Section 7.6).
  - **The learned verifier passes Gate B on all five panels.** It wrongly flags 1.3% of correct carries at D32 (51 of 4,079), 5.0% at U16a (51 of 1,010) and 1.9% at U16b (24 of 1,272). It catches 9 of 17, 11 of 14 and 7 of 8 wrong carries. L3o beats L2no by 5, 9 and 5 questions.
  - **Merge feedback still explains most of L1's lead over L2no.** At D32, L1 beats L2no by 27 questions, 18 of them negative answers (82 against 64 right).
  - **Final gates.** Deterministic certification keeps 87.5%, 84.4% and 85.9% of answers, all correct. The learned evaluator keeps 68.8%, 65.6% and 65.6%, and the answers it keeps are less accurate than all answers together (85.2% against 88.3%, 89.3% against 91.0%, 90.5% against 91.0%). That makes four of the five confirmation panels where its kept answers are less accurate.
  - **Development and confirmation agree for L1:** 98.4% against 96.9% at D32, 90.6% against 92.2% at U16a, and 95.3% against 96.5% at U16b.
  - **Cost at D32** matches development (Section 6.7): L1 uses 18 calls, 6,549 input and 1,597 output tokens and 9.9 GPU seconds per question; Direct uses 1 call, 1,182 input and 2,248 output tokens and 22.4 seconds.

### 7.6 Why program chunks fall behind at D16 (exploratory diagnosis)

This diagnosis was done after seeing the H5 result. It is exploratory and does not change H5, which stays as reported. Source: [`diagnose_program_chunks.py`](../experiments/1-ladder/analysis/diagnose_program_chunks.py) on seed 17's outputs. The detailed tables are for D8 and D16; the last table covers all five panels.

**The cause is a missing line, not worse reasoning.** Most failed chunk programs leave out the line that sets the carried-in amount, such as `ava = 23  # S1`. The next line then uses a variable that was never set, the program does not run, and the pipeline has no amount for that person. An example from D16, where the chunk starts from Ava's carried amount of 23:

```
layla = ava - 15  # S2
amelia = layla + 16  # S3
william = amelia + 3  # S4
natalie = william - 8  # S5
```

Every written line is correct. With Ava set to 23, the program returns the right amount, 19.

**Where the wrong answers come from:**

| Panel | Condition | Wrong answers | Merge wrong, both amounts right | An amount wrong | An amount missing (program did not run) |
|---|---|---:|---:|---:|---:|
| D8 | L1 text chunks | 47 | 39 | 8 | 0 |
| D8 | L1p program chunks | 30 | 20 | 1 | 9 |
| D16 | L1 text chunks | 24 | 17 | 7 | 0 |
| D16 | L1p program chunks | 49 | 17 | 7 | **25** |

At D16 the two conditions have the same merge errors and the same wrong amounts. The 25 missing amounts make up the whole gap.

**Own errors per chunk** (chunks that received a wrong carry are left out, so each error is the chunk's own):

| Panel | Chunk position | Text chunks (L1): wrong | Program chunks (L1p): wrong value / did not run |
|---|---|---:|---:|
| D8 | First | 31 of 1,024 (3.0%) | 4 / 2 of 1,024 (0.6%) |
| D8 | Last | 7 of 1,021 (0.7%) | 2 / 10 of 1,021 (1.2%) |
| D16 | First | 13 of 1,024 (1.3%) | 3 / 1 of 1,024 (0.4%) |
| D16 | Middle | 2 of 2,044 (0.1%) | 2 / 11 of 2,042 (0.6%) |
| D16 | Last | 10 of 1,022 (1.0%) | 8 / 14 of 1,012 (2.2%) |

- Of the 26 D16 programs that did not run, **22 have no carry line.** The other 4 show a flipped sign, an original ID written as a token, a misspelt name or an unclassified error.
- **Re-running the programs that did not run, with the carried amount set in advance,** gives the right value for 22 of the 26 missing amounts at D16 and for 8 of the 12 at D8.
- **On first chunks, programs make fewer errors than text** (0.4–0.6% against 1.3–3.0%). The carry check repairs most of the text errors, though: L1 loses only 2–3 people's amounts from first chunks.
- **Last chunks lose about the same in both formats** at D16 (8 wrong program values and 10 wrong text values), mostly from flipped signs. The deterministic carry check does not cover the last chunk in either pipeline.

**Why it hurts programs and not text chunks:**
- **Text lines restate the value they start from** ("S2: layla = ava 23 − 15 = 8"), so a text chunk needs no separate line defining Ava. A program does, or it stops with an error.
- **A program that does not run cannot be repaired.** The deterministic check can only replace a value that was reported, and there is no retry when a program fails to run.
- **Only carried-in chunks can drop this line,** so its rate per chunk is similar at both depths: 10 of 1,021 carried-in chunks at D8 (1.0%) and 22 of 3,054 at D16 (0.7%). D16 has three carried-in chunks per person against one at D8, so about three times as many amounts are lost.
- **The D8 lead came from the merge, not the chunks.** After program chunks, the merger made 20 errors at D8 against 39 after text chunks; most of L1's extra errors are on negative and zero answers. At D16 both have 17. The advantage disappeared just as the missing lines tripled. Why the merger did better after program chunks at D8 has not been found.

**A likely trigger, not tested.** Test prompts for carried-in chunks include the note "S1 carries the previous subproblem's generated amount for …". The chunk programs used in training never include it (`program_examples` in `ladder_data.py` builds them without it). The model may read the note as meaning that the amount is already defined.

**The same cause on every panel.** Missing amounts explain most of L1p's wrong answers wherever it trails L1, and most of them come out right once the carried amount is set:

| Panel | L1p wrong answers | Of which from a missing amount | Missing amounts | Right once the carried amount is set |
|---|---:|---:|---:|---:|
| D8 | 30 | 9 | 12 | 8 |
| D16 | 49 | 25 | 26 | 22 |
| D32 | 22 | 18 | 18 | 14 |
| U16a | 22 | 7 | 11 | 9 |
| U16b | 15 | 7 | 8 | 8 |

Across the five panels, 61 of the 75 missing amounts come out right. Of the other 14, 6 are first-chunk programs, which have no carried amount to set, and 8 still do not run.

**Possible fixes (exploratory):**
1. **Set the carried amount before running each program.** The interpreter already accepts it (`programs.render(..., bindings)`), so no retraining is needed. Upper bound: if the 22 recovered amounts also went through the merger correctly, L1p would reach about 485 of 512 at D16, against L1's 488.
2. **Ask again once when a program does not run,** like the learned verifier's retry.
3. **Train chunk programs on carried-in chunks with the note included.**

### 7.7 Dropped chunk lines mislead the feedback merger (exploratory diagnosis; bugs fixed November 25)

This was found while looking into why seed 3's L1 scored only 80.1% at D8, against 94.5% for seed 2 and 90.8% for seed 17. It is exploratory: the frozen P5 results stay as run. Source: [`diagnose_merge_feedback.py`](../experiments/1-ladder/analysis/diagnose_merge_feedback.py) on the logged generations of all three seeds.

**The bug.** The first chunk's prompt lists the original ID of each statement ("Original source IDs: S1=R6 S2=R2 …"). Some adapters copy that note into their line labels:

```
S1=R6: Jackson = 19 knives
S2=R2: Elijah = Jackson 19 + 6 = 25 knives
...
S5=R3: Isabella = Olivia 26 - 7 = 19 knives
Value: Isabella = 19 knives
```

Every line is right. But the code that joins chunk outputs into one trace, and the source check, read only labels of the form `S1:`, so lines labelled `S1=R6:` were dropped without warning. The carried amount still passed on, because it comes from the `Value:` line. What the merger saw for this person, though, was a trace that started from "Isabella 19", which nothing established. The source check told it "The cited statements do not establish James", and the merge instruction "Repair unsupported amounts from the original statements" led it to **re-solve the whole chain instead of subtracting two numbers.** Re-solving is the long single call that chunking exists to avoid, and it often went wrong: the comparison order flipped, or an arithmetic slip crept in. In this example the merger re-derived all nine lines and happened to get the answer right, but seed 3's L1 re-solved 111 of the 487 merges where both amounts were right, and 67 of those went wrong.

**Which conditions it reaches.** Conditions whose merger receives source-check notes on text-chunk traces: L1, L2 and Flat (B4), whose single chunk per person carries the same ID note. L1m also receives the notes, but its answer is computed from the two amounts, so it should be barely affected; the re-run checks this. Deterministic certification (L4do) reads the same traces, so it certified fewer answers; it still never accepted a wrong one. L0, L0p, L2no and L3o give the merger no notes. Program chunks (L1p) never carry the label, but have their own version of the bug (below). Development runs (P2–P4) used the same code, so their L1, L1p and Flat numbers carry the same handicap.

**How often, and what it cost.** "Wrong answers with a dropped, flagged trace" counts questions where at least one person's trace lost its labelled lines and the source check flagged it. "Re-solved and wrong" counts merges that rewrote the chain and got it wrong although both amounts were right; this also happens occasionally for other reasons (seed 2).

| Condition | Seed, panel | Chunk outputs labelled `S<n>=R<m>:` | Wrong answers | …with a dropped, flagged trace | Re-solved and wrong, both amounts right |
|---|---|---:|---:|---:|---:|
| L1 | 17, D8 | 45 of 2,048 (2.2%) | 47 | 26 | 32 |
| L1 | 2, D8 | 4 of 2,048 (0.2%) | 28 | 4 | 11 |
| L1 | 3, D8 | 118 of 2,046 (5.8%) | **102** | **80** | **67** |
| L1 | 17, D16 | 8 of 4,096 (0.2%) | 24 | 5 | 5 |
| L1 | 2, D16 | 2 of 4,096 (0.0%) | 28 | 4 | 5 |
| L1 | 3, D16 | 36 of 4,096 (0.9%) | 64 | 37 | 26 |
| L1 | 17, D32 | 2 of 4,096 (0.0%) | 8 | 3 | 2 |
| L1 | 17, U16a | 29 of 1,024 (2.8%) | 20 | 14 | 13 |
| L1 | 17, U16b | 19 of 1,280 (1.5%) | 9 | 5 | 5 |
| Flat | 17, D8 | 199 of 1,024 (19.4%) | 148 | 101 | 82 |
| Flat | 17, D16 | 116 of 1,024 (11.3%) | 223 | 130 | 64 |
| Flat | 2, D16 | 9 of 1,024 (0.9%) | 227 | 49 | 7 |
| Flat | 3, D16 | 32 of 1,024 (3.1%) | 388 | 291 | 10 |
| Flat | 17, U16a | 73 of 512 (14.3%) | 79 | 45 | 32 |
| Flat | 17, U16b | 82 of 512 (16.0%) | 98 | 59 | 31 |
| Flat | 17, D32 | 6 of 512 (1.2%) | 185 | 65 | 0 |

- **How often the label is copied depends on the adapter:** 0.2% of seed 2's D8 chunks, 2.2% of seed 17's and 5.8% of seed 3's. It is rare at D16 and D32 for L1 (0.0–0.2%), for reasons not examined, and most common in Flat's single long chunk.
- **The source check's false alarms come almost entirely from this.** In seed 3's D8 L1 traces, 134 correct amounts were flagged. Re-assembling the traces offline with the fixed code clears 114 of them, and all 24 flags on wrong amounts remain. For seed 17 it clears 45 of 82, and for Flat at D16, 99 of 109. Every flag on a wrong amount stays.
- **Seed 3's low L1 at D8 is mostly this bug.** 80 of its 102 wrong answers are in questions with a dropped, flagged trace. If all 80 came out right, L1 would reach about 490 of 512 (95.7%), level with seed 2. That is an upper bound; the re-run reached 471 (92.0%, below). The same adapter scores 86–95% in the conditions whose answers do not depend on the notes (L2no 86.5%, L3o 91.4%, L1m 94.7%).
- **It is not the cause of seed 3's other weaknesses.** Seed 3 also loses more first-chunk amounts that the carry check does not repair (21 at D8, against 3 for seed 17). Almost all labelled chunks have the right amount (116 of 117), so that is a separate cause: the first chunk skips to the last statements (explained below, "Why seed 3's program chunks lead at D16"). Seed 3's Flat at D16 (24.2%) is low mostly because of wrong amounts: its flagged traces are mostly flagged correctly, and only 10 wrong answers are re-solved merges with both amounts right.

**The program version.** Chunk programs show the same habit in their comments. Some first-chunk programs cite the original IDs from the note (`avery = 5  # R14`) instead of the local ones (`# S1`). The renderer reads only `# S<n>`, so it labels those lines `S999`, an invalid citation. The source check then flags the correct amount, and L1p's feedback merger re-solves the chain, exactly as above. An example from seed 3 at D16: all five lines of the first chunk program are right, but the trace the merger saw began with five `S999` lines and the note "The cited statements do not establish Natalie".

| Seed, panel | First-chunk programs citing `# R<n>` | L1p wrong answers | …with a dropped, flagged trace | Re-solved and wrong, both amounts right | Wrongly flagged correct amounts cleared offline by the fix |
|---|---:|---:|---:|---:|---:|
| 17, D8 | 28 of 1,024 (2.7%) | 30 | – | – | – |
| 17, D16 | 6 of 1,024 (0.6%) | 49 | 6 | 5 | 6 of 13 |
| 17, D32 | 0 of 512 (0.0%) | 22 | – | – | – |
| 2, D16 | 243 of 1,024 (23.7%) | **208** | **182** | **168** | 233 of 238 |
| 3, D16 | 373 of 1,024 (36.4%) | **231** | **224** | **215** | 364 of 372 |

- **This is the whole story behind seeds 2 and 3's H5 gap.** For seed 17, L1p's D16 deficit comes from chunk programs that leave out the carry line (Section 7.6), and this bug costs at most 6 answers. For seeds 2 and 3, the missing carry line costs 15 and 0 amounts, while this bug touches 182 and 224 of L1p's wrong answers.
- **The offline check confirms it:** rendering the same programs with `# R<n>` mapped to the local ID clears 233 of seed 2's 238 and 364 of seed 3's 372 wrongly flagged correct amounts. Every flag on a wrong amount stays.

**What it means for the frozen hypotheses:**
- **H6 (L1m beats L1 at D8) is probably overstated, perhaps entirely.** For seed 17, 32 of L1's 39 merge errors at D8 are re-solved chains; if the fix recovered them, L1 could reach about 497 of 512, against L1m's 495. Seed 3's +14.6 points rests largely on the 67 re-solved errors. Seed 2, the seed least affected, shows +1.4 points, not significant. *Re-run: H6 shrinks to +1.4, +1.2 and +2.7 points (below).*
- **H3b (L3o noninferior to L1) is skewed against L1,** which adds to the confound already noted in Section 10.2. Seed 3's "pass" (+11.3 points) comes mainly from this. *Re-run: seed 3's pass disappears (−0.6 points), and H3b fails on all three seeds (below).*
- **H2c (L1 beats Flat at D16) is overstated for seed 17** because Flat copies the label far more often. Even if Flat recovered all 64 of its re-solved errors, L1 would still lead by at least about 26 points. Seeds 2 and 3 are less affected (7 and 10 re-solved errors).
- **H5 (text against program chunks at D16) is overstated for seeds 2 and 3:** their −35 and −33 points come almost entirely from the program version. Seed 17's −4.9 points is barely affected.
- **Hardly affected:** H1 (L2 and L1 share the handicap, and the gaps are 17–41 points), H2a, H2b and H2d (the whole-question baselines use no chunk traces, and L1 lost at most 37 questions at D16, against margins of 86–95 points), H3a and H4 (L2no and L3o get no notes).
- **Section 6.2's reading of merge feedback** ("it explains most of L1's lead over L2no") still holds, but the feedback's real benefit is probably larger than measured, because the same feedback also caused these errors.

**The fixes** (November 25):
1. **Text chunks:** the trace assembler, the citation scan for the next chunk's provenance note and the source check now also accept labels of the form `S<n>=R<m>:` ([ladder_roles.py](../src/slm_decomposition/ladder_roles.py), [source_check.py](../src/slm_decomposition/source_check.py)). Test: `test_lines_labelled_with_the_original_id_note_still_count`, which fails on the old code. The provenance note change also alters some carried-in chunk prompts, so the re-runs measure the fixed pipeline as a whole, not only the merge.
2. **Program chunks:** before a chunk program is rendered, `# R<n>` comments are mapped to the chunk's local `# S<j>` (`local_comments` in [ladder_roles.py](../src/slm_decomposition/ladder_roles.py), called from [ladder.py](../src/slm_decomposition/ladder.py)). An original ID outside the chunk is left alone, so it is still marked invalid. Test: `test_chunk_programs_citing_original_ids_render_with_local_ids`.

All 25 tests pass.

**Exploratory re-runs with the fixes** (D8 and D16 confirmation panels, all three seeds, GPU 0). Their results are reported next to, not in place of, the frozen P5 results. Every run used the same 512 questions and the same three adapters as P5 (checked by SHA-256).

| Run | What it runs | Code | Status |
|---|---|---|---|
| `p5x-l1-fix-1` | L1 on D8 | Text fix | Done at 10:11, November 25; fetched and verified |
| `p5x-flat-fix-1` | Flat on D16, and L1m on D8 for a clean H6 comparison | Text fix | Done at 13:51; fetched and verified |
| `p5x-l1p-fix-1` | L1p on D16 | Both fixes | Done at 15:27; fetched and verified |
| `p5x-l1d16-fix-1` | L1 on D16, the comparison point for H2 and H5 | Both fixes | Done at 17:40; fetched and verified |

The first two runs used the text fix only. The program fix came later and touches only program chunks, so none of their conditions is affected.

#### Accuracy with the fixes

| Condition | Panel | Seed 17: frozen → fixed | Seed 2: frozen → fixed | Seed 3: frozen → fixed |
|---|---|---:|---:|---:|
| L1 | D8 | 90.8% → **95.3%** | 94.5% → **94.7%** | 80.1% → **92.0%** |
| L1m (executed merge) | D8 | 96.7% → **96.5%** | 95.9% → **95.9%** | 94.7% → **94.7%** |
| L1p (program chunks) | D16 | 90.4% → **91.6%** | 59.4% → **89.8%** | 54.9% → **94.7%** |
| B4 Flat | D16 | 56.4% → **68.8%** | 55.7% → **56.6%** | 24.2% → **25.0%** |
| L1 | D16 | 95.3% → **96.1%** | 94.5% → **94.9%** | 87.5% → **92.2%** |

How the bug's footprint changed ([`diagnose_merge_feedback.py`](../experiments/1-ladder/analysis/diagnose_merge_feedback.py) on the re-runs):

| Condition, panel | Seed | Questions fixed / newly wrong | Wrong answers left | Re-solved and wrong, both amounts right (frozen → fixed) | Correct amounts flagged (frozen → fixed) |
|---|---|---:|---:|---:|---:|
| L1, D8 | 17 | 23 / 0 | 24 | 32 → 9 | 82 → 37 |
| L1, D8 | 2 | 3 / 2 | 27 | 11 → 8 | 9 → 5 |
| L1, D8 | 3 | 66 / 5 | 41 | 67 → 0 | 134 → 19 |
| L1p, D16 | 17 | – | 43 | 5 → 0 | 13 → 7 |
| L1p, D16 | 2 | – | 52 | 168 → 5 | 238 → 7 |
| L1p, D16 | 3 | – | 27 | 215 → 0 | 372 → 10 |
| Flat, D16 | 17 | – | 160 | 64 → 1 | 109 → 10 |
| Flat, D16 | 2 | – | 222 | 7 → 2 | – → 3 |
| Flat, D16 | 3 | – | 384 | 10 → 6 | – → 15 |

- **The fixes recover what the offline diagnosis predicted.** For L1 at D8, the flags left on correct amounts match the offline re-assembly almost exactly (37 predicted and 37 found for seed 17; 20 and 19 for seed 3). Seed 3 recovers 66 answers of the at most 80 estimated. The few newly wrong answers are expected: the fix also changes the provenance note in some carried-in chunk prompts.
- **The program fix removes seeds 2 and 3's program-chunk collapse.** L1p rises by 30 and 40 points, to 89.8% and 94.7%. Re-solved merges almost disappear (168 → 5 and 215 → 0).
- **Flat improves only where the label was common.** Seed 17, whose Flat chunks carried the label 11% of the time, gains 12.4 points; seeds 2 and 3 gain about 1. Seed 3's Flat stays at 25%, because its amounts are wrong: 327 of its flags are on wrong amounts whose first-chunk lines are missing.
- **L1m is unchanged** (within one question), as expected: its answer is computed from the two amounts.
- **The seeds now agree on L1 at D8 within 3.3 points** (92.0–95.3%), against 14.4 points before. On L1p at D16 they agree within 4.9 points, against 35.5.
- **Seed 3 is still behind on L1 at D8, for two other reasons.** It gets more amounts wrong: 26 of 1,024 operands, against 11 for seed 17 and 8 for seed 2. This is the first-chunk shortcut explained below. It also gets more negative answers wrong: 31 of 171, against 13 and 18. Negative answers stay the main error on every seed (13, 18 and 31 of 24, 27 and 41 wrong answers).

#### The hypotheses re-tested with the fixes

[`retest_with_fixes.py`](../experiments/1-ladder/analysis/retest_with_fixes.py) replaces each condition that has a re-run with its fixed version and keeps every other condition as frozen. Holm is recomputed within each family and seed. L2 is not re-run; its merger was handicapped like L1's, so H1's gap is somewhat overstated. Every condition named in H2, H3b, H5 and H6 has been re-run with the fixes.

| Test | Comparison | Seed 17: frozen → fixed | Seed 2: frozen → fixed | Seed 3: frozen → fixed | Reading |
|---|---|---|---|---|---|
| H1 | L2 − L1 at D8, noninferiority, margin −2 | −17.2 → −21.7 | −41.0 → −41.2 | −34.2 → −46.1 | Still not supported on any seed |
| H2a, b, d | L1 vs Direct, vote of 3, whole program at D16 | +93.0, +95.1, +96.1 S | +93.0, +94.3, +94.9 S | +90.4, +91.0, +91.8 S | Still confirmed |
| H2c | L1 − Flat at D16 | +38.9 S → **+27.3 S** [+23.4, +31.4] | +38.9 S → +38.3 S | +63.3 S → +67.2 S | **Still confirmed.** Seed 17's margin shrinks to about the predicted lower bound of 26 points |
| H3a | L3o vs L2no at D8 | Unchanged (+3.3 S) | Unchanged (+1.8 S) | Unchanged (+4.9 S) | Still confirmed |
| H3b | L3o − L1 at D8, noninferiority, margin −1 | −1.8 → **−6.2** [−9.0, −3.7] | −1.0 → −1.2 [−3.3, +1.0] | +11.3 S → **−0.6** [−3.1, +2.0] | **Not supported on any seed.** Seed 3's pass was the bug |
| H4 | Learned gate at D8 | Unchanged | Unchanged | Unchanged | Still not supported |
| H5 | L1p − L1 at D16, two-sided | −4.9 S → **−4.5 S** [−6.8, −2.3] | −35.2 S → **−5.1 S** [−7.6, −2.7] | −32.6 S → **+2.5 S** [+0.6, +4.7], Holm p = 0.048 | **Small, and the direction depends on the seed.** Text chunks lead for seeds 17 and 2; program chunks lead, barely, for seed 3 |
| H6 | L1m − L1 at D8 | +5.9 S → **+1.2** [−1.0, +3.3], Holm p = 0.38 | +1.4 → +1.2 [−1.0, +3.5], Holm p = 0.39 | +14.6 S → **+2.7 S** [+0.4, +5.1], Holm p = 0.048 | **Shrinks to 1–3 points;** significant for seed 3 only. Not confirmed |

**What changes in the reading of P5:**
- **The executed merge's advantage over the neural merger was mostly the bug.** With correct traces, the neural merger with feedback comes within 1–3 points of L1m at D8. The executed merge is still ahead on every seed, but "code merges beat the neural merger by 6–15 points" no longer holds.
- **Text and program chunks differ by only a few points at D16, and not in a consistent direction.** Text chunks lead by 4.5 and 5.1 points for seeds 17 and 2; program chunks lead by 2.5 points for seed 3 (Holm p = 0.048). The reason is which chunk failure each seed has (below). Under the frozen rule a direction needs all three seeds, so neither format is shown to be better.
- **The learned verifier is not noninferior to the deterministic check on any seed.** The confound in Section 10.2 (L1 also gives the merger feedback) remains, so this measures the learned verifier together with the missing feedback.
- **Chunking still beats Flat by a wide margin** on every seed (27–67 points), and the whole-question methods by 90–96 points.
- **Most of the seed variance was the bug.** L1's spread across seeds falls from 14 to 3 points at D8 and from 8 to 4 at D16; L1p's falls from 36 to 5 points at D16.
- These are exploratory numbers on the confirmation panels, measured after their results were seen. They do not replace the frozen tests.

#### Why seed 3's program chunks lead at D16 (exploratory diagnosis)

With the fixes, text chunks beat program chunks at D16 for seeds 17 and 2, but program chunks win for seed 3 (+2.5 points). The merger is not the reason: it gets 12–19 questions wrong with both amounts right, in both formats and on every seed. The difference lies in which chunk failure each seed's adapter happens to have. Source: [`diagnose_text_vs_program.py`](../experiments/1-ladder/analysis/diagnose_text_vs_program.py) on the D16 re-runs (`p5x-l1d16-fix-1` and `p5x-l1p-fix-1`).

| Source of the wrong answer, D16 | Seed 17: text / program | Seed 2: text / program | Seed 3: text / program |
|---|---:|---:|---:|
| First chunk's amount wrong | 1 / 1 | 3 / 7 | **15 / 1** |
| A later chunk's amount wrong or missing | 6 / 30 | 5 / 27 | 6 / 9 |
| Merge wrong, both amounts right | 13 / 12 | 18 / 18 | 19 / 17 |
| **Total** | 20 / 43 | 26 / 52 | **40 / 27** |

Counting each chunk's own failures (only chunks that received the right carry) gives the same picture. Seed 3's first text chunks go wrong 15 times, against 2 and 3 for the other seeds. Its carried-in program chunks lose 3 amounts, against 25 and 29.

**Seed 3's text chunks take a shortcut in the first chunk.** A first chunk must start from the stated amount (S1) and work through four comparisons (S2–S5). In 13 of seed 3's 15 wrong first chunks it starts at S4 or S5 instead, and uses the difference in that comparison as the starting person's amount:

```
Prompt: S1: John has 14 televisions. ... S4: Ella has 8 televisions fewer than Ryan.
        S5: David has 2 televisions fewer than Ryan.      (David has 42)
Output: S4: Ryan = Ella 8 + 4 = 12 televisions
        S5: David = Ryan 12 - 2 = 10 televisions
        Value: David = 10 televisions
```

The other seeds rarely do this: 2 of their 5 wrong first chunks at D16 start at S5, and the other 3 stop early (for example, after S3). The same shortcut explains seed 3's first-chunk amounts that the carry check does not repair at D8 (above): in the D8 re-run, 15 of its 21 lost first-chunk amounts come from chunks that start at S4 or S5.

**The deterministic carry check cannot repair it.** It replaces a carry only when the chunk's own cited lines establish a different value ([`verified_carry_value`](../src/slm_decomposition/source_check.py)). Here nothing establishes Ella's amount, so there is no value to substitute. The wrong carry passes unchanged, and there is no retry. A program chunk cannot take this shortcut: `ryan = ella + 4` does not run while `ella` is undefined, and seed 3's programs almost never try it (1 case).

**Seed 3's program chunks also avoid the usual program failure.** For seeds 17 and 2, program chunks lose amounts because a carried-in chunk leaves out the line that sets the carried amount, so the program does not run (Section 7.6). Seed 3 does this 3 times, against 25 and 29.

**Reading.** H5's direction depends on which failure a training seed happens to have. Seeds 17 and 2 write clean text chunks but programs that drop the carry line; seed 3 writes clean programs but text chunks that skip to the end. Neither format is better in general. Both failures are ones code can detect and correct: a text chunk whose value the source check cannot establish can be retried, and a program can be run with the carried amount set in advance (Section 10.3, step 2).

### 7.8 P5 status and remaining work

| Part | Status |
|---|---|
| Seed 17, all five panels | Done at 23:15, November 24; fetched and verified November 25 |
| Seed 2, hypothesis conditions on D8 and D16 | Done at 06:40, November 25; fetched and verified (`p5-confirm-seeds-1`) |
| Seed 3, hypothesis conditions on D8 and D16 | Done at 09:15, November 25; fetched and verified (`p5-confirm-s3-1`) |
| Seed agreement and Holm results for seeds 2 and 3 | Done (Section 7.1) |
| Exploratory re-runs with the trace fixes | Done and reported (Section 7.7): L1 and L1m on D8; L1, L1p and Flat on D16 |
| A2 role-specific adapters; latency measurement | Not built yet; secondary analyses only |

If the true difference were zero, H1 and H3b would have power of only 0.25 and 0.14 at their margins. The margins were kept rather than loosened after seeing development data.

## 8. Limitations

- **Mostly development data:** settings were chosen on the development panels, and their counts are single seed-17 runs on 64–128 questions. The confirmation tests in Section 7 use three seeds, but the descriptive D32, U16a and U16b panels use seed 17 only.
- **One clean, synthetic grammar:** the symbolic solver gets 100%. Nothing here shows that the method works on varied natural language. See [../realworld/REAL_WORLD_APPLICATIONS.md](REAL_WORLD_APPLICATIONS.md).
- **All training answers are positive.** The negative-answer weakness in Section 6.2 comes partly from this design choice, not only from the components.
- **Oracle routes:** the verification and evaluation results assume the decomposition is given.
- **Two trace-reading bugs in every run up to P5** (Section 7.7): text lines labelled `S1=R6:` were dropped, and program comments citing `# R14` were marked invalid. Both misled the feedback merger. They affect L1, L2, L1p and Flat, and the certification rate of L4do. Fixed on November 25; the frozen results were not re-scored.
- **Different software stack:** the server uses PyTorch 2.7.1 and Transformers 5.22.2, not the repository's pinned versions. P1 shows the results agree within about 1 point, but not exactly.
- **Timing** is batch time split equally among the questions in a batch. Compare times only within a run.

## 9. Data and reproduction

- **Run outputs:** `runs/a6000/<run>/out/` (local only, not in git). This includes generations, outputs, manifests and `ladder_scores.json`.
- **Stage specifications:** `experiments/`.
- **Tables:** [`collect_results.py`](../experiments/1-ladder/analysis/collect_results.py) prints every scored run (`python experiments/1-ladder/analysis/collect_results.py`). [`diagnose_program_chunks.py`](../experiments/1-ladder/analysis/diagnose_program_chunks.py) produces Section 7.6 from one run folder and its references. [`diagnose_merge_feedback.py`](../experiments/1-ladder/analysis/diagnose_merge_feedback.py) produces Section 7.7 from one run folder, its inputs and references, and a condition (L1 by default). [`retest_with_fixes.py`](../experiments/1-ladder/analysis/retest_with_fixes.py) re-tests every hypothesis with the re-runs that exist (Section 7.7). [`diagnose_text_vs_program.py`](../experiments/1-ladder/analysis/diagnose_text_vs_program.py) compares where text and program chunks fail on one panel (Section 7.7). P1's study-panel tables come from [`../p1/compare_p1.py`](../experiments/1-ladder/analysis/compare_p1.py).

| Run | Phase | What it ran |
|---|---|---|
| `p1-environment-1` | P1 | Smoke test, A0 retraining, 1,024-question study panel |
| `p2-router-1` | P2 | A1 (first attempt); L1, L2−, L2 on D8 and D16 |
| `p2-a0-check-1` | P2 | A0 with L1 on D8 |
| `p2-router-2` | P2 | A1 (revision 1, seed 17); L1, L2−, L2 on D8 and D16 |
| `p2-seeds-1` | P2 | A1 seeds 2 and 3; L1 on D8 |
| `p3-verify-1` | P3 | L1, L2no, L3o, L4o, L4do on D8 and D16 |
| `p4-depth-1` | P4 | All baseline and oracle-route conditions on U16a, U16b, D16n and D32 |
| `p5-confirm-s17-1` | P5 | Seed 17 on all five confirmation panels (fetched November 25; Section 7) |
| `p5-confirm-seeds-1` | P5 | Seed 2 on the hypothesis conditions (fetched November 25; seed 3's steps were moved to `p5-confirm-s3-1`) |
| `p5-confirm-s3-1` | P5 | Seed 3 on the hypothesis conditions, on GPU 1 (fetched November 25) |
| `p5x-l1-fix-1` | Exploratory | L1 on D8 for seeds 17, 2 and 3 with the trace fix (fetched November 25; Section 7.7) |
| `p5x-flat-fix-1` | Exploratory | Flat on D16 and L1m on D8 for seeds 17, 2 and 3 with the trace fix (fetched November 25; Section 7.7) |
| `p5x-l1p-fix-1` | Exploratory | L1p on D16 for seeds 17, 2 and 3 with both trace fixes (fetched November 25; Section 7.7) |
| `p5x-l1d16-fix-1` | Exploratory | L1 on D16 for seeds 17, 2 and 3 with both trace fixes (fetched November 25; Section 7.7) |

## 10. Ladder: main findings and next steps (as of November 25)

This section draws together Sections 3–7.
- **Development findings** come from one seed on 64–128 questions per panel.
- **Confirmation findings** (Section 7) come from D8 and D16, Holm-corrected for each of seeds 17, 2 and 3; they are confirmed when all three seeds agree. D32, U16a and U16b are descriptive and seed 17 only.

Each finding below is labelled with the evidence behind it.

### 10.1 Where the method improves results, and why

| Finding | Evidence | Size | Why it works |
|---|---|---|---|
| **Short chunks beat answering the whole question** | **Confirmed on three seeds** at D16 (H2a, H2b, H2d, every Holm p < 10⁻¹⁰⁰); confirmation D8; development to D32 | D16: L1 95.3% vs Direct 3.1%, vote 1.0%, whole program 0.0%. D32 confirmation: L1 96.9% vs Direct 2.7% | Each chunk covers 4 updates, inside the depth A1 was trained on. Whole-question answers must carry 16–64 dependent steps in one generation. At depth they loop or derail (Section 6.6), so the cap is not what makes them fail. |
| **Splitting each operand into chunks beats one call per operand** | **Confirmed on three seeds** at D16 (H2c: +38.9, +38.9 and +63.3 points). With the trace fixes: +27.3, +38.3 and +67.2, all significant (exploratory, Section 7.7); confirmation D8; development to D32 | D16: L1 95.3% vs Flat 56.4% (205 gains, 6 losses). D8: 90.8% vs 71.1%. D32 confirmation: 96.9% vs 27.7% | The flat call still asks for 8–32 dependent updates at once. Chunking keeps every call short and passes only one number forward. Both conditions use the same merge, so this isolates splitting. |
| **Chunk accuracy does not decline with depth (16 to 64 total updates)** | Development; confirmation D8–D32 (descriptive) | Development: L0 and L1 stay at 58–64 of 64 from U16 to D32. Confirmation: L1 90.8%, 95.3% and 96.9% at D8, D16 and D32 | Every chunk call looks the same at any depth: one carried amount plus 4 statements. Depth adds chunks but does not change any single call. |
| **Executed merges beat the neural merger, but only slightly** | Confirmation D8 (H6: +5.9 and +14.6 points for seeds 17 and 3; +1.4, not significant, for seed 2); the other four confirmation panels (descriptive). **Not reliably confirmed.** Exploratory re-runs with the trace fixes: +1.2, +1.2 and +2.7 points, significant for seed 3 only (Section 7.7) | D8 with the fixes: L1m 96.5%, 95.9% and 94.7% vs L1 95.3%, 94.7% and 92.0%. L1m scores 96.5–96.9% on all five panels for seed 17 | Code computes the sign of the difference directly, while the neural merger still mishandles some negative answers (fixed L1: 13–31 of 171 negative answers wrong), because every training answer was positive. Most of the frozen gap came from the trace-reading bug: misled by a false source-check note, the neural merger re-solved the chain, which code never does. |
| **The learned carry verifier improves on no check** | **Confirmed on three seeds** at D8 (H3a: +3.3, +1.8 and +4.9 points); development, all panels | +3.3 points at D8 (19 gains, 2 losses), but only +1.2 at D16 and +2.0 at D32. It wrongly flags 0.8–6.2% of correct carries, and caught 79% of wrong ones at D8 and 52% at D16 | Chunk errors are local and stereotyped (a sign, a copied amount, a citation), the same kinds as the verifier's training errors. One retry with the flagged line usually fixes them. |
| **Program chunks beat text chunks at D8** | Confirmation D8 (descriptive) | D8: L0p 96.7%, L1p 94.1% vs L1 90.8%; about a third fewer output tokens. This does not hold at D16 (Section 10.2) | The interpreter removes arithmetic errors, so only direction, amount and citation errors remain. |
| **Deterministic certification is a reliable final gate** | All panels | It keeps 75–92% of answers in development and 82–88% in confirmation, and every kept answer is correct | It recomputes every cited line, so it accepts only answers it can fully verify. |

The common thread: **every improvement either keeps each model call at the length it was trained on, or hands exact work (arithmetic, sign, checking) to code.**

### 10.2 Where it does not improve results, and why

| Finding | Evidence | Size | Likely reasons |
|---|---|---|---|
| **The 4B model cannot learn routing** | Development; confirmation D8 (H1, not supported on any of three seeds: −17, −41 and −34 points) | 67.6% complete routes at D8 and 14% at D16. L2 is 17.2 points below L1 at D8 | (1) **Input shift:** router examples come from short training documents (about 6 statements), while test documents have 18 (D8) to 66 (D32) statements. (2) **Ambiguity:** every middle person appears in two statements, and the router must take the one leading further back. (3) **Compounding:** a D16 operand needs about 6 router calls, and one wrong call loses the operand. Even at 95% per call, two operands of 6 calls each succeed only about 54% of the time. (4) **Little data:** only 1,927 router examples. |
| **The learned final evaluator does not work** | All panels; confirmation D8 (H4, not supported on any of three seeds; coverage 61–74%) | It keeps 64–70% of answers, and these are no more accurate than all answers (kept answers less accurate than all answers on four of the five confirmation panels) | (1) **Judging a whole solution is itself a deep task,** the kind of long single call the method is built to avoid. (2) **Input shift:** training inputs were at most 364 tokens, while D32 solutions are about 2,350. (3) **Training errors differ from real errors:** the training errors were deliberate corruptions, not the model's own mistakes. |
| **The learned verifier is not noninferior to the deterministic checker** | Confirmation D8 (H3b, not confirmed); development. Exploratory re-run with the trace fix: fails on all three seeds (Section 7.7) | Seed 17 at D8: −1.8 points [−4.9, +1.4] against a −1 margin; with the fixed L1, −6.2, −1.2 and −0.6 points for seeds 17, 2 and 3 | (1) **Confounded comparison:** L1 also gives the merger checker feedback, and L3o does not. Part of the gap is the merge, not the check (Section 6.2). The trace-reading bug (Section 7.7) also handicapped L1's merge, which skews the comparison against L1. (2) The verifier sees only the incoming carry, not how it was computed, so an inherited error passes. (3) The retry's answer is not checked again. (4) H3b has power of only 0.14 if the true difference is zero. |
| **The verifier adds little at depth** | Development; confirmation | 0 to +2 questions per 64-question panel beyond D8; +6 of 512 at D16 and +5 of 256 at D32 in confirmation | Wrong carries are rare (25 of more than 3,600 in development), so the chunk calls leave little to catch. |
| **Program chunks fall behind text chunks at D16, but only slightly** | Confirmation D16 (H5, significant on all three seeds as frozen). With the trace fixes the direction differs by seed (exploratory, Section 7.7) | Seed 17: L1p 90.4% vs L1 95.3% (10 gains, 35 losses); L0p 92.4% vs L0 95.1%. Seeds 2 and 3: −35 and −33 points, almost entirely from the program version of the trace bug. With the trace fixes: −4.5 and −5.1 points for seeds 17 and 2, and +2.5 for seed 3, whose text chunks skip to the last statements in the first chunk (Section 7.7) | **For seed 17, a missing line, not worse reasoning** (Section 7.6, exploratory). In 22 of the 26 D16 programs that did not run, a carried-in chunk leaves out the line that sets the carried amount, so the program does not run. Text lines restate their starting value, so text chunks cannot fail this way. A program that does not run gives the carry check nothing to repair, and there is no retry. D16 has three carried-in chunks per person against one at D8, so three times as many amounts are lost. With the carried amount set in advance, 22 of the 26 lost amounts come out right. The same cause explains 18 of L1p's 22 wrong answers at D32. |
| **Whole-question programs fail** | Confirmation D8 and D16; development | 1.0% at D8, 0.0% at D16, and 0–3 of 64 elsewhere | Writing a program 16–64 lines long is itself a deep generation task, and its training data (512 examples) came from short chains. Programs help only when each one is short. |
| **The neural merger mishandles negative answers** | All panels | Without feedback, 60–81% of negative answers right at D8 and D16 (71% and 69% on the D8 and D16 confirmation panels), against about 95% of positive answers | Every training answer is positive. Feedback reduces the problem (L1), and executed merges remove it (L1m, L0p). |
| **A wrong checker note makes the neural merger re-solve the chain** | Confirmation, all panels (exploratory, Section 7.7) | Seed 3, D8: 111 of 487 merges with both amounts right were re-solved, and 67 went wrong. Flat at D16 (seed 17): 64. L1p at D16 (seeds 2 and 3): 168 and 215 | Two trace-reading bugs made the source check flag correct amounts. Told to "repair unsupported amounts", the merger re-derives the whole chain in one call, the deep generation the method avoids. Fixed on November 25. The lesson stands beyond the bug: **feedback to a model is only as good as the checker behind it, and a false alarm can do more harm than no check.** |
| **One training run is not reliable** | Development | Seeds span 105–119 of 128 with L1 at D8 | Small LoRA runs differ in initialization and data order, and the effect shows mostly on negative answers. |

The common thread: **learned components fail where their job is itself long or global** (finding a route across the whole document, judging a whole solution) **or where training data differs systematically from test data** (positive-only answers, short documents, synthetic errors).

### 10.3 Next steps, in priority order

The results above set the direction. Everything the 4B model did reliably was local (one chunk, one carry), and everything code did was reliable. Every global job given to the model (routing, judging a whole solution) failed. The next phase therefore stops asking the model to plan or judge. **The model translates fuzzy wording, one sentence at a time, into MathGAP's canonical statements; code does all decomposition, checking and correction.** Fuzzy wording is also what makes the model necessary: on the current panels the symbolic solver already scores 100%. The full design is Phase 2 (T0–T5) in [Section 13 of the experiment plan](LEARNED_PIPELINE_EXPERIMENT_PLAN.md#13-phase-2-verified-translation-on-fuzzy-text-added-november-25-2026).

| Priority | Step | Why | Cost | Settles |
|---|---|---|---|---|
| 1 | **Done (November 25): the exploratory re-runs with the trace fixes,** reported next to the frozen P5 results (Section 7.7) | H6 shrinks to 1–3 points; H3b fails on every seed; H2a–d hold; H5 shrinks to a few points with a seed-dependent direction | – | Executed merges help only slightly; text and program chunks are close at D16 |
| 2 | **Correction fixes for the ladder (exploratory):** set the carried amount before running each chunk program, and retry once when a program does not run. Retry a text chunk once when the source check cannot establish its value (the first-chunk shortcut, Section 7.7). Development panels only | Tests the "detect and correct" idea where the gain is already estimated (61 of 75 lost amounts recoverable, Section 7.6) and needs no new data. Each fix targets the failure that decides H5 for some seeds | Code change plus one development run (about 3 h) | Whether code-controlled correction closes the program-chunk gap |
| 3 | **Phase 2, T0 (no GPU):** fuzzy tiers F0–F2 with gold sentence alignments; translation format; deterministic checks (format, coverage, structure, units); **direction anchors**; repair controller; the parser baselines S0 and S1 | Builds the data and checks that Phase 2 depends on. Direction anchors check the model's translation against comparative words in the source, the way the carry check verifies a carry | About a week of code; no GPU | Whether gold translations pass every check and the anchor never contradicts gold |
| 4 | **Phase 2, T1: train the sentence translator (A3) and pass Gate 0** | The go/no-go test: can a 4B model trained on short chains translate fuzzy wording reliably one sentence at a time, unlike routing? | One training run (about 1.5 h) plus development runs | Gate 0: ≥ 99% of sentences right on F2 at D8, and ≥ 90% of D16 questions fully right after checks and repair |
| 5 | **Phase 2, T2–T3:** all conditions on F0–F2 from D8 to D32; choose retry or deterministic replacement for anchor conflicts; build and validate F3 (user-style passages); freeze the Phase 2 analysis | Measures how much each check and repair adds, and whether the anchors reach natural wording | About 15–25 GPU hours; F3 generation needs a decision on the rewriting model | The proposed hypotheses Q1–Q5 (plan, Section 13.10) |
| 6 | **Separate the carry check from the merge feedback.** One exploratory ladder condition: oracle routes, deterministic carry check, Compact merge without feedback | H3b and L1 − L2no each mix two effects (Section 6.2) | One development run (about 2–3 h) | Whether the learned verifier really trails the deterministic check, or only lacks feedback |
| 7 | **Build A2 and the latency measurement**, as the ladder plan specified | Completes P5's planned secondary analyses | One training run plus a short run; code for role-to-adapter mapping and latency replay | Whether one shared adapter hurts the individual roles |
| 8 | **Phase 2, T4–T5:** three-seed confirmation on F1–F3; CLUTRR as a second domain | Confirmation and outside validity | About 30–40 GPU hours plus CLUTRR setup | Whether verified translation holds across seeds and a second task |
| 9 | **Frontier-model comparison on cost and accuracy** at D16 and D32, on F2 and F3 | The case for small models rests on cost, latency and privacy. It should be measured, not assumed | API calls only | Whether the 4B pipeline is worth using in practice |

**Changed from the earlier list:**
- **Absorbed into Phase 2:** the paraphrased panel (now the fuzzy tiers); router alternatives (replaced by sentence translation plus code-run search); predicting deep-chain accuracy from per-step error rates (now a Phase 2 metric).
- **Dropped:** retraining the learned evaluator. Deterministic certification is the final gate (Phase 2 condition T4); learned checking is kept only as an exploratory local back-translation check.
- **Moved off the list (low priority):** sign-balanced merger training. Phase 2 executes the arithmetic, so the neural merger's sign weakness no longer affects its main pipeline.

**Rules:** none of steps 2–9 may change the frozen P5 analysis. Steps 2 and 6 are exploratory ladder runs on development panels. Phase 2 has its own development panels, gate and analysis spec, frozen before its confirmation run, and is reported separately from the ladder.

## 11. After the ladder: translation, reliability, step solving and one pipeline for all tasks (November 28 – December 2)

*Added November 28, 2026, 11:05 PST. This section belongs to the translation phase, not the ladder: after the Phase 2 pivot the model only translates each sentence into fixed-form facts, code solves the problem, and a verifier (V3) chooses among candidate translations. Designs, hypotheses and the earlier V, V3, V4 and V5 results are in the [experiment plan](LEARNED_PIPELINE_EXPERIMENT_PLAN.md), Sections 15–22, each frozen before its data existed. Both studies ran on a V100 cluster, with every condition of a study on the same hardware. Nothing learned was trained or fitted on our own data or our translators' outputs, except that each task's translators were trained on the task's public training split.*

**Terms used below.** Each step (one sentence) has candidate translations from two trained translators, Qwen3.5 0.8B and 4B.
- **S, K, L:** V3 scores a candidate as S × K × L. S is V0's lowest entailment score over the candidate's lines, where V0 is a public NLI model (DeBERTa-v3-large, used as released) reading the sentence and up to 3 earlier ones. K is the share of V0-supported lines, stated by any candidate, that this candidate states. L is the translator's own probability of the text. Code flags (format, names) remove candidates first.
- **C4:** the greedy pair, higher L wins.
- **C10:** V3 on the greedy pair.
- **N4, N8, N16:** V3 on the greedy translation plus 4, 8 or 16 seeded samples (T = 0.7, top-p 0.95) per translator, used only on *open* steps, where the two greedy translations disagree or V3 has doubts. **N4u, N8u, N16u:** the same pools on every step.
- **O2, O4, O8, O16:** oracles that pick a right candidate whenever the pool has one.

### 11.1 V6: more samples for V3 on CLUTRR (plan Section 21)

**Design.** In V4, N4 beat C10 on all three CLUTRR test sets (test2 86.8 vs 80.6; test 85.6 vs 79.2; release generalisation set 66.0 vs 61.1, all p < 1e-14). V6 asks whether more samples help further. The dev split (900 stories) picks one pool D among N4, N4u, N8, N8u, N16 and N16u: the highest dev accuracy, or the cheapest pool within 0.5 points of it. **H6:** D beats N4 on test3, 1,800 new stories generated like test2 (seed `clutrr|test3|0|k|i`), which no model had seen. Runs: `v6-test3-g1-1` … `g6-1` and `v6-test3-score-1`; `v6-dev-g1-1`, `g2-1` and `v6-dev-score-1` (dev reuses greedy and samples 1–4 of `v4-dev-1`).

**Dev chose N8u** (87.3%; N16u 87.8% was within 0.5 points, and N8u is cheaper).

**Accuracy on test3, % of 1,800 stories** (15,439 steps, 2,602 open):

| Samples per translator | Open steps only | Every step | Oracle (best possible choice) | Oracle − every step |
|---|---:|---:|---:|---:|
| 0 (greedy pair: C10) | 81.3 | – | 83.7 | – |
| 4 | 87.8 | 87.9 | 92.1 | 4.2 |
| 8 | 88.3 | **88.7** | 93.6 | 4.9 |
| 16 | 89.4 | 89.9 | 95.3 | 5.3 |

C4 (higher L on the greedy pair) gets 77.6.

**Tests (McNemar on stories; discordant counts are first only vs second only):**
- **H6 holds, narrowly:** N8u vs N4, 37 vs 21, p = 0.048 (+0.9 points).
- **H4 replicates a fourth time:** N4 vs C10, 138 vs 22, p = 1e-21 (+6.5 points).
- N8u vs C10: 162 vs 30, p = 4e-23.
- **The open-step gate costs nothing measurable:** N4u vs N4, 8 vs 5, p = 0.58; N8u vs N8, 12 vs 6, p = 0.24; N16u vs N16, 15 vs 6, p = 0.08.

**Early stopping** (thresholds chosen on dev for 70% coverage, applied unchanged to test3): C10 answers 71% at 90.1% accuracy, N4 70% at 92.4%, N8u 71% at 92.9%. 95% intervals of the gain over C10: N4 +0.9 to +3.7, N8u +1.2 to +4.3 points. AURC: C10 0.069, N4 0.049, N8u 0.042.

**Reading.**
- More samples keep helping on CLUTRR, with diminishing returns: +6.5 points for the first 4, then about +1 point per doubling.
- The oracle rises faster than V3 does (from 92.1 to 95.3 against 87.9 to 89.9). Bigger pools contain more right translations, but V3 finds a slightly smaller share of them.
- The gate can be kept: it samples on 17% of steps and loses nothing significant.

**Second test on CLUTRR's released test set (plan Section 23, pre-registered).** Because H6 passed only narrowly on test3, it was tested again on `test` (1,800 stories, 15,293 steps, 2,610 open). That set already had greedy translations and samples 1–4 of the same X2-2 translators from `v4-test-1`. Samples 5–16 were new (`v6-test-g1-1` … `g3-1`, `v6-test-score-1`, on the V100 cluster). D stayed N8u, the pool dev had already chosen, and dev reproduced that choice in the analysis.

| Samples per translator | Open steps only | Every step | Oracle | Oracle − every step |
|---|---:|---:|---:|---:|
| 0 (greedy pair: C10) | 79.2 | – | 81.1 | – |
| 4 | 85.6 | 85.9 | 89.9 | 4.1 |
| 8 | 87.2 | **87.4** | 92.2 | 4.8 |
| 16 | 87.8 | 88.1 | 93.8 | 5.7 |

C4 gets 75.2.

- **H6-T holds clearly:** N8u vs N4, 46 vs 14, p = 4.2e-5 (+1.8 points). Together with test3 (p = 0.048), 8 samples beat 4 on both test sets.
- **H4 replicates a fifth time:** N4 vs C10, 139 vs 24, p = 6.9e-21.
- N8u vs C10: 175 vs 28, p = 3.5e-27.
- **The open-step gate again costs nothing measurable:** N4u vs N4 8 vs 3 (p = 0.23), N8u vs N8 7 vs 4 (p = 0.55), N16u vs N16 10 vs 6 (p = 0.45).
- **Early stopping** at the dev thresholds for 70% coverage: C10 answers 69% at 89.7%, N4 69% at 91.9%, N8u 69% at 92.4%. 95% intervals of the gain over C10: N4 +0.7 to +3.5, N8u +1.1 to +4.2 points. AURC: C10 0.072, N4 0.054, N8u 0.048.
- The pattern matches test3: +6.4 points for the first 4 samples (N4 over C10), then +1.5 and +0.7 for the next two doublings (every step), with the oracle gap widening (4.1 → 5.7).

Source: `verify_scaling.py --dev dev --splits test` → `experiments/3-translation/results/verify_scaling_test_v100.json`.

**Third test, on the release's generalisation stories (A6000 server; plan Section 21, pre-registered secondary study).** The same choice and tests were run on a second machine, never pooled with the results above. The test set is `release-gen`: CLUTRR's 2,194 released generalisation stories (13,207 steps, 3,408 open), with CLUTRR's full rule store and the any-order solver (plan Section 19). On this set both greedy translations are wrong on 24% of steps (3,204), against 3.4% on test3. Samples 5–16 come from `v6-release-1`, on top of greedy and samples 1–4 from `v4-release-1`. The A6000 server's own dev (900 stories) chose the pool: **N16u** (88.7%; N8u's 87.9% is not within 0.5 points).

| Samples per translator | Open steps only | Every step | Oracle (step-exact) |
|---|---:|---:|---:|
| 0 (greedy pair: C10) | 61.1 | – | 59.5 |
| 4 | 66.0 | 66.1 | 64.7 |
| 8 | 67.7 | 68.0 | 66.0 |
| 16 | 68.3 | **68.3** | 67.0 |

C4 gets 57.6.

- **H6-P holds:** N16u vs N4, 87 vs 37, p = 8.3e-6 (+2.3 points).
- **H4 replicates a sixth time:** N4 vs C10, 148 vs 41, p = 2.1e-15 (+4.9 points).
- N16u vs C10: 211 vs 54, p = 4.2e-23 (+7.2 points).
- **The open-step gate again costs nothing measurable:** N4u vs N4 6 vs 3 (p = 0.51), N8u vs N8 10 vs 5 (p = 0.30), N16u vs N16 10 vs 11 (p = 1).
- **Early stopping** at the dev thresholds for 70% coverage: C10 answers 62% at 70.8%, N4 60% at 75.6%, N16u 62% at 75.5%. 95% intervals of the gain over C10: N4 +3.0 to +6.3, N16u +2.9 to +6.4 points. AURC: C10 0.272, N4 0.232, N16u 0.233.
- **The pattern repeats, but returns fall off faster:** +4.9 points for the first 4 samples, then +1.9 for 8 and +0.3 for 16 (every step). Here 16 samples add almost nothing over 8, although dev chose 16.
- **Here the oracle is not a ceiling.** It takes an exactly right translation at each step, or the 0.8B greedy when the pool has none. On this set many pools have none, and V3 often picks a translation that is not exactly right but still leads to the right answer, so V3 scores 1.3–2.0 points above the oracle. The likely cause is that steps can be wrong in ways that do not matter for the question. This has not been checked story by story.

Source: `verify_scaling.py --dev dev --splits release-gen` → `experiments/3-translation/results/verify_scaling_a6000.json`.

**Taken together:** more samples beat 4 on all three CLUTRR test sets and on both machines: test3 p = 0.048, `test` p = 4e-5, `release-gen` p = 8e-6.

### 11.2 ProofWriter NatLang: the recipe on a second task (plan Section 22)

**Task.** ProofWriter V2020.12.3 (CC BY), OWA/NatLang, also called ParaRules: theories that crowd workers rewrote in their own words, each crowd sentence mapped to the synthetic facts and rules it paraphrases. There are 8 names and 10 attributes, no negation, and every rule has the form "If someone is A (and B …) then they are C". Questions ("Charlie is kind.", "Charlie is not kind.") are read by code, and answers are True, False or Unknown under the open-world assumption. Splits: 1,681 / 240 / 482 theories (train / dev / test), with 28,010 / 4,004 / 8,008 questions. The gold lines reproduce every answer in all three splits, and no sentence appears in two splits.

**Method.** The translator rewrites each crowd sentence, with up to 3 earlier ones as context, as canonical lines (`Bob is kind.`, `If someone is kind and round then they are red.`) or `None`. Code chains the rules forward and answers every question. V3 and V4 are unchanged, except that the code flags check names only; the crowd wording of attributes is left to V0.

**Translators.** Trained on the train split's 16,619 sentences. The stop was chosen on dev answer accuracy (plan Section 13.14), and both sizes chose their last checkpoint:

| Translator | Checkpoints, dev answer accuracy % | Chosen |
|---|---|---|
| 0.8B | 100: 84.5 · 250: 92.8 · 500: 97.5 · 1000: **98.8** | 1000 updates |
| 4B | 25: 78.7 · 50: 88.9 · 100: 94.9 · 250: **96.0** | 250 updates |

Dev accuracy was still rising at the last checkpoint for both sizes, so longer training might have helped.

Runs: `p1-translate-1` (training, checkpoint choice, greedy and samples 1–4 on dev and test), `p1-score-1` (V0 and log-probabilities), `p1-baseline-1` (the frozen 4B, answering directly and step by step, on test).

**Accuracy on test, % of 8,008 questions** (482 theories, 4,764 steps, 1,226 open):

| Condition | Questions | All questions of a theory right |
|---|---:|---:|
| 0.8B translator alone (C0) | 95.6 | 82.8 |
| 4B translator alone (G4) | 94.8 | 79.5 |
| Higher L on the greedy pair (C4) | 96.2 | 84.4 |
| V3 on the greedy pair (C10) | 96.0 | 84.4 |
| V3 on greedy + 4 samples, open steps (N4) | 94.7 | 79.9 |
| Same, every step (N4u) | 94.7 | 79.9 |
| Oracle, greedy pair (O2) | 97.8 | 91.3 |
| Oracle, with samples (O4) | 98.6 | 94.4 |
| Frozen 4B, step by step | 68.9 | – |
| Frozen 4B, direct answer | 47.6 | – |

The translators get 95.7% (0.8B) and 94.9% (4B) of sentences exactly right. Answer accuracy falls with proof depth: the 0.8B translator alone gets 99.7% at depth 0, 92.7% at depth 2 and 78.9% at depth 4. One wrong rule breaks every question that depends on it.

**Tests (McNemar on questions; the theory-level test is reported beside it):**
- **H1-P is not supported:** C10 vs C4, 57 vs 71, p = 0.25. At theory level it is 14 vs 14.
- **H4-P fails in the opposite direction:** N4 vs C10, 9 vs 111, p = 2e-23. At theory level, 2 vs 24, p = 1e-5. **Adding samples makes V3 worse on ProofWriter.**
- **Translating beats the frozen 4B by a wide margin:** C10 vs step by step, 2,226 vs 52; C10 vs direct, 3,955 vs 77 (p ≈ 0 for both; N4 is similar).
- **The smaller translator is better:** C0 vs G4, 226 vs 160, p = 0.001.
- **The gate makes no difference:** N4u vs N4, 9 vs 9.

**Early stopping does not help here.** V3's and N4's scores sort right from wrong answers worse than L does. AURC: C4 0.034, C10 0.039, N4 0.050. At the dev threshold for 70% coverage, the gain over C4 is −1.2 to −0.3 points for C10 and −2.4 to −1.2 for N4 (95% intervals). C4's scores are tied in many steps, so its realised coverage misses the target (61% answered at the 70% threshold).

**Longer training (plan Section 30, exploratory; added November 29, 2026, 3:30 am PST).** Both translators were retrained on the full planned schedule of 2,078 updates with the same learning-rate schedule, so the early updates repeat the runs above. The checkpoint was chosen on dev answer accuracy, as before. Run `pwl-1` (V100 cluster), finished 3:12 am.

| Translator | Dev answer accuracy %, by update | Chosen | Test, before → after (8,008 questions) |
|---|---|---|---|
| 0.8B | 1000: **98.8** · 1500: 98.6 · 2078: 98.1 | 1000 (unchanged) | 95.6 → 95.6 (identical) |
| 4B | 250: 96.0 · 500: 96.6 · 1000: **98.0** · 1500: 97.3 · 2078: 96.3 | 1000 (was 250) | **94.8 → 96.9** (277 vs 114, p = 9e-17) |

- **The 4B was undertrained; the 0.8B was not.** Dev accuracy peaks at update 1,000 for both sizes and falls after it, so the full epoch is too long for both. The 0.8B's chosen checkpoint is the same one as before, and its translations are identical.
- **The retrained 4B is now the better translator.** Sentences exactly right: 97.1% (4B) vs 95.7% (0.8B). Questions: 96.9% vs 95.6%, 267 vs 170, p = 4e-6. This reverses "the smaller translator is better" above (C0 vs G4). Unparsable outputs: 3 theories for the 4B against 22 for the 0.8B.
- **The 4B alone now beats every earlier ProofWriter pipeline.** 96.9% of questions and 87.8% of theories with all questions right, against 96.2% and 84.4% for C4. Accuracy by proof depth: 100% at depth 0, 94.4% at depth 2, 90.2% at depth 3 (0.8B: 99.7%, 92.7%, 86.7%).
- **What follows.** Test has been used, so this is exploratory. The pair, sample pool and V3 with this 4B were then run under plan Section 33, and both sizes were retrained with two more seeds under Section 34 (both below).

Source: [`verify_long.py`](../experiments/3-translation/analysis/verify_long.py) → `verify_long_pw.json`.

**More training seeds (plan Section 34, exploratory; added November 29, 2026, 7:00 am PST).** Both translators were retrained with seeds 2 and 3 and stopped at update 1,000, the update chosen above (runs `pws-seed2-1`, `pws-seed3-1`, on the A6000 server). Seed 17 is the run above, on the V100 cluster. The same weights can translate about 2% of sentences differently on the two machines, so the spread across seeds mixes seed and hardware; each seed's 4B-against-0.8B comparison stays on one machine.

| Seed | Dev answer accuracy %, 0.8B by update | 4B by update | Test questions, 0.8B / 4B | Theories with every question right | Sentences right | 4B vs 0.8B (questions) |
|---|---|---|---|---|---|---|
| 17 | 1000: 98.8 | 1000: 98.0 | 95.6 / **96.9** | 82.8 / 87.8 | 95.7 / 97.1 | 267 vs 170, p = 4e-6 |
| 2 | 500: 96.8 · 1000: 98.6 | 250: 97.1 · 500: 97.1 · 1000: 97.6 | 96.3 / **98.9** | 85.1 / 94.6 | 96.1 / 98.3 | 239 vs 35, p = 2e-38 |
| 3 | 500: 97.8 · 1000: 98.9 | 250: 95.4 · 500: 97.4 · 1000: 97.4 | 95.6 / **97.1** | 83.0 / 87.6 | 95.9 / 97.2 | 266 vs 145, p = 2e-9 |

- **The 4B is the better ProofWriter translator on all three seeds**, by 1.3–2.6 points of questions. Section 34's condition for keeping the claim holds.
- **Every size and seed chose update 1,000.** For seeds 2 and 3 that is the last checkpoint trained; seed 3's 4B chose it over update 500 by one dev question.
- **The 0.8B varies little across seeds (95.6–96.3%), the 4B more (96.9–98.9%).** Seed 2's 4B is the best ProofWriter translator so far: 98.9% of questions and 94.6% of theories fully right. Theories with an unparsable sentence: 0.8B 22, 23 and 1; 4B 3, 10 and 0.

Source: [`verify_long.py`](../experiments/3-translation/analysis/verify_long.py) `--seeds` → `verify_long_pws.json`.

**The pipeline with the longer-trained 4B (plan Section 33, exploratory; added November 29, 2026, 7:00 am PST).** The pair, the sample pool and V3 were re-run with the seed-17 translators chosen above (both at update 1,000). Both translators' probability Lb = √(L₀.₈B × L₄B) (Section 11.5) was added as a ranker: **C4b** takes the higher Lb on disagreeing steps of the greedy pair, and **N4u-Lb** the highest Lb among greedy + 4 samples of both on every step; V3b is V3 with Lb in place of L. All conditions ran on the A6000 server (`pw2-dev-1`, `pw2-test-1`). There the 4B alone gets 96.7% of test questions, against 96.9% from the same weights on the V100 cluster; the 0.8B's result is identical (95.6%).

| Condition | Dev questions % | Test questions % | Test theories fully right % | Test vs G4 (questions) |
|---|---:|---:|---:|---|
| 0.8B translator alone (C0) | 98.8 | 95.6 | 82.8 | – |
| 4B translator alone (G4) | 98.0 | 96.7 | 87.1 | – |
| Higher L on the greedy pair (C4) | 99.6 | 96.3 | 86.1 | 143 vs 172, p = 0.12 |
| V3 on the greedy pair (C10) | **99.7** | 95.6 | 83.4 | 76 vs 162, p = 3e-8 |
| V3, 4 samples on open steps (N4) / every step (N4u) | 98.9 / 98.9 | 95.3 / 95.2 | 82.4 / 82.2 | – |
| Higher Lb on the greedy pair (C4b) | 99.2 | **97.1** | 88.0 | 159 vs 124, p = 0.043 |
| V3b on the greedy pair (C10b) | 99.2 | 95.8 | 84.0 | 76 vs 149, p = 1e-6 |
| Highest Lb, 4 samples, every step (N4u-Lb) | 98.7 | **97.1** | **88.6** | 160 vs 129, p = 0.077 |
| V3b on the same pool (N4u-V3b) | 98.2 | 95.5 | 83.2 | 78 vs 174, p = 1e-9 |
| Oracle, greedy pair / with samples (O2 / O4) | 99.7 / 99.8 | 98.9 / 99.2 | 94.6 / 96.5 | – |

- **The dev choice fails on test.** Dev picks C10 (99.7%), which is 1.1 points below the 4B alone on test (76 vs 162). Every condition is between 98.0% and 99.7% on dev, where the 0.8B also looks better than the 4B; dev cannot rank them.
- **With the stronger 4B, choosing by the translators' own probability no longer helps** (C4 vs G4, p = 0.12), and every condition that uses V0 (C10, N4, V3b) is worse than the 4B alone, as Section 11.3 found for the earlier 4B.
- **Both translators' probability gives the only gain, and it is small:** C4b +0.4 points (p = 0.043) and N4u-Lb +0.4 (p = 0.077), with the most theories fully right (88.6% against 87.1%). The oracles (98.9–99.2%) leave about 2 points that no ranker reaches.
- **Lb separates right from wrong candidates far better than the other scores:** AUROC on test Lb 0.910, L 0.696, S 0.686 (dev 0.977, 0.860, 0.807).
- **Lb also stops best.** AURC on test (lower is better): N4u-Lb 0.016, the 4B alone with its own L 0.019, C4b 0.019, C4 0.033, C10 0.039. At the dev threshold for 70% coverage, N4u-Lb answers 68% of test questions at 98.2%; the 4B alone answers 74% at 97.6%.
- **Reading.** On ProofWriter the better translator alone is now hard to beat; only the second translator's agreement adds anything, and V0 still costs accuracy. Test has been used, so none of this is confirmatory, and ProofWriter NatLang has no unused split.

Source: [`verify_pw2.py`](../experiments/3-translation/analysis/verify_pw2.py) → `verify_pw2_a6000.json`. The script was first checked on Section 22's dev data, where it reproduces Sections 11.2 and 11.5 exactly.

### 11.3 Why N4 loses on ProofWriter (exploratory diagnosis)

*Exploratory, done after the test results were seen. It does not change the frozen tests. Source: [`diagnose_pw_n4.py`](../experiments/3-translation/analysis/diagnose_pw_n4.py) → `diagnose_pw_n4.json`, every test step where N4 and C10 choose differently.*

**V0 judges rules badly, and a bigger pool gives its errors more chances to win.** N4 and C10 choose different translations on 116 test steps. N4 is wrong and C10 right on 62 of them; the reverse holds on 11.
- **56 of the 62 are rule sentences.** N4's choice has a wrong condition, a reversed rule or an added attribute (56 have both extra and missing lines; 5 miss a line; 1 adds one).
- **All 62 of N4's wrong picks are samples, none a greedy translation;** 44 come from the 4B translator.
- **V0 favours the wrong sample:** S has a median of 0.40 for N4's wrong pick against 0.02 for C10's right one, and is higher for the wrong pick in 59 of 62 steps. L favours the right translation in 61 of 62.

| Sentence | Right (C10) | Wrong (N4) |
|---|---|---|
| "Some cold people can be nice at times,and red at at other times." | If someone is cold and nice then they are red. | If someone is nice and cold and red then they are red. |
| "A person with big, round, kind face appears to be rough around the edges because they are naive." | If someone is big and kind and round then they are rough. | If someone is round and kind and rough and big then they are naive. |
| "Someone who is young at heart and age are very round." | If someone is young then they are round. | If someone is young and heart then they are round. |
| "Young people are so rough that they can hold their breath until they are blue." | If someone is rough and young then they are blue. | If someone is rough then they are young. |

The crowd writers added colour words ("naive", "heart", "ill") that are not part of the theory. V0 sees the word in the sentence, so a rule that includes it looks supported. V0 is also weak on which attributes are conditions and which is the result.

**A bigger pool lets V0's noise decide.** On open steps whose pool holds both a right and a wrong candidate, the share of steps where the top-ranked candidate is right:

| Ranked by | Greedy pair (270 steps) | Greedy + 4 samples each (377 steps) |
|---|---:|---:|
| V0 alone (S) | 65% | 55% |
| Translator probability alone (L) | 57% | 66% |
| V3's product (S × L) | 63% | 55% |

In the 62 steps, S spans 0.0004 to 0.99, while L spans only 0.70 to 1.00 (90% of values between 0.76 and 0.99), so S decides the product. The samples add many wrong but plausible rules. The more there are, the more often one of them gets V0's highest score. L ranks better as the pool grows, but has too little weight to matter.

**Completeness (K) is not the cause.** Recomputing N4 with K over the greedy pair only gives 94.8%, and with no K, 94.4%. Both are within 0.4 points of N4 as run (94.7%), and well below C10 (96.0%).

**This is the opposite of CLUTRR.** On CLUTRR test2, V0 chose the right candidate in 97% of decisive steps whose wrong candidate stated a false relation, against 56% for L (plan Section 16.1). Kinship sentences are what NLI models handle well, and crowd-paraphrased conditional rules are not. The same gap explains why H1-P is null: V0 adds little beyond L here.

### 11.4 Deterministic baselines and a rules-then-neural hybrid (exploratory)

*Added November 28, 2026, 12:30 PST. Built after the results above were known, so exploratory; plan Section 26.1. The hybrid's confirmatory test on fresh stories, frozen as plan Section 27, has passed: 94.4% against 87.6% for N8u (Section 11.9).*

**Rules only.** [`rulebased.py`](../src/slm_decomposition/rulebased.py) turns each sentence into the same canonical lines with no learned part, and the same code solvers answer.
- **CLUTRR:** a gazetteer of the 600 names in the training stories, with their genders (CLUTRR draws every name from one pool), and a kinship lexicon with common synonyms. Patterns cover:
  - possessives ("Ann's son Bob", "Bob, Ann's son");
  - pronoun owners ("her son Bob", resolved to the latest name of that gender);
  - copulas ("Bob is the son of Ann");
  - "has a son named Bob";
  - marriage;
  - coordinated names ("her brothers Lorenzo and Alvin");
  - "His name is X".
- **ProofWriter:** the 8 names and 10 attributes. A sentence that names someone (or says he or she) states facts; a sentence without a name states one rule, whose conclusion is the last attribute mentioned.
- **How they were written:** from training sentences, with two rounds of error review on training stories, then frozen before any test split was run. About an hour of work; 18 KB of code; 0.1 ms per story on one CPU core.

| Set | Rules | Neural-symbolic | Rules, then N8u when the rules give no answer |
|---|---|---|---|
| CLUTRR dev (900 stories) | 83.9% | N8u 87.3% | 94.4% |
| CLUTRR test3 (1,800) | 86.0% (97.3% of sentences) | N16u 89.9%, N8u 88.7%, C10 81.3% | **95.6%** (with N4: 95.5%) |
| CLUTRR test / test2 | 85.0% / 84.2% | N4 85.6% / 86.8% | not computed |
| ProofWriter test (8,008 questions) | **99.5%** (99.7% of sentences) | C4 96.2% | not needed |

- **The rules abstain instead of guessing.** On test3 they answer 86.1% of stories and are right on 1,548 of those 1,549 (dev: 84.1% answered, 99.7% right). Their errors are almost all stories with no answer, where a phrasing no rule covers breaks the chain. Accuracy falls with chain length, from 97.5% at k = 2 to 75% at k = 20.
- **Rules and models fail on different stories.** On test3 the rules are right on 126 stories N8u gets wrong, and N8u on 174 the rules get wrong; one or the other is right on 95.7%. The hybrid sends a story to N8u only when the rules give no answer. That is 13.9% of stories and 17.9% of sentences, so it costs about 4.6 s per story on a V100 against 26 s for N8u alone.
- **Trained parts only.** Using only the code flags and the translators' own probability over greedy + 8 samples (no external model), the pipeline gets 81.3% on test3. That is 7.4 points below N8u, so on CLUTRR most of V3's gain comes from the public NLI model. Section 11.8 refines this: the NLI model's value comes mainly through completeness (K), and CLUTRR's task-code flags add about 4 points of their own.
- **Why the rules do so well here.** Both datasets have closed vocabularies: a fixed name pool, 20 kinship words, and on ProofWriter 8 names and 10 attributes. Real text would cut the rules' coverage, and the neural path is built for that case. On CLUTRR, a name outside the gazetteer is invisible to the rules.
- **Where to find the numbers:** [`report_numbers.py`](../experiments/3-translation/analysis/report_numbers.py) → `report_numbers.json`. The interactive comparison of rules, neural-symbolic, trained-parts and hybrid pipelines (accuracy, storage, time, flexibility, reproduction steps) reuses these numbers.

### 11.5 Cross-scoring and a verifier trained on ProofWriter (exploratory, dev only)

*Added November 28, 2026, 3:30 pm PST. Plan Section 26, run `vx-dev-1`. Dev only: no test result was computed, so none of the rules below has been tested.*

**What was tried.** Two ways to give V3 a better judge of a translation, prompted by Section 11.3.
- **Cross-scoring (no training).**
  - Each translator also scores the other's candidates.
  - Lb = sqrt(L_0.8B × L_4B) is the geometric mean of both translators' probabilities for a candidate; L uses only its author's.
  - V3b is V3 with Lb in place of L.
- **A ProofWriter verifier (Vpw).**
  - **Model:** Qwen3.5-0.8B with a LoRA adapter (1.08 M trainable parameters).
  - **Training:** Section 15's recipe (`configs/verify.yaml`, seed 17, one epoch: 2,938 updates, 94 minutes on one V100).
  - **Question it answers:** "Does the text state this fact or rule, with the same conditions and the same conclusion?"
  - **Training pairs:** 23,500, built from ProofWriter's public NatLang training split (`verify pw-pairs` → `data/verify/pw-train.json.gz`).
    - Stated (11,559): a gold line of the sentence, or of an earlier sentence in the premise.
    - Not stated (11,941): edited rules (a condition added, dropped or swapped, the conclusion changed, condition and conclusion reversed) and edited facts (another attribute or another name).
  - **Exceptions to the usual rules:** no translator output was used, but training a verifier on task data relaxes option (b), for this study only. The edit kinds were chosen from the errors seen on test (Section 11.3), another reason the study is exploratory.
  - **Scores built on it:** Sp and Kp are V3's S and K computed from Vpw's scores instead of V0's; Vp = Sp × Kp × L.

**The verifier learns the task it was built for.** On 2,914 held-out pairs built the same way from dev, the final checkpoint has AUROC 0.998 and is right on 98.8% at a 0.5 threshold. At 1,000 and 2,000 updates it was right on 97.2% and 98.6%. Its weakest kinds are added and dropped conditions, 96.7% each.

**Rankers on dev.** "Top right" is Section 25's check: the share of open steps where the pool holds both a right and a wrong candidate and the ranker's top choice is right. It is shown for the greedy pair and for greedy + 4 samples per translator (CLUTRR 657 / 913 steps, ProofWriter 94 / 160). "Accuracy" is answer accuracy when the ranker chooses from greedy + 4 samples at every step.

| Ranker | CLUTRR top right (pair / samples) | CLUTRR accuracy | ProofWriter top right (pair / samples) | ProofWriter accuracy |
|---|---|---|---|---|
| L (author's probability) | 80% / 77% | 76.6% | 94% / 91% | 98.9% |
| **Lb (both translators)** | 89% / 83% | 81.7% | 95% / **96%** | **99.3%** |
| V3 (S × K × L) | 94% / 91% | 85.2% | 81% / 65% | 97.3% |
| **V3b (S × K × Lb)** | **95% / 92%** | **85.9%** | 86% / 69% | 97.8% |
| Vp (Sp × Kp × L) | — | — | **98%** / 92% | 98.9% |
| Sp × Kp | — | — | 96% / 85% | 98.0% |
| 0.8B translator alone | | 66.4% | | 98.8% |

How well each score separates right from wrong candidates (AUROC):

| Task | S (V0) | Sp (Vpw) | L | Lb |
|---|---|---|---|---|
| CLUTRR dev | 0.792 | — | 0.827 | **0.910** |
| ProofWriter dev | 0.737 | 0.823 | 0.842 | **0.963** |

- **Cross-scoring gives the best single score on both tasks.**
  - **Separating right from wrong:** Lb does it better than the external NLI model and better than the author's own probability.
  - **On ProofWriter:** Lb alone is the only ranker that gains from samples: 99.3% against 98.9% for L and 98.8% for the 0.8B translator alone. That is 17 of 4,004 questions (240 theories) more than L, so it is a hint, not a result.
  - **On CLUTRR:** V3b is ahead of V3 on every readout, but by little (85.9% against 85.2% with samples, 6 of 900 stories).
  - **Cost:** it needs no training and no external model, only one extra scoring pass per candidate by the other translator (a forward pass, no decoding).
- **The verifier transfers only partly to real translations.**
  - **On real candidates:** Sp separates right from wrong candidates better than V0 (0.823 against 0.737), but worse than L or Lb.
  - **Inside V3:** Vp turns V3's ProofWriter loss (97.3%) into a tie with L (98.9%), and does not beat L or Lb.
  - **Why:** it is near perfect on the edits it was trained on (0.998) but not on real candidates, which suggests the translators' actual mistakes differ from those edits.
  - **Bottom line:** on this evidence, training a verifier on the task's own data is not worth its cost while cross-scoring is available.
- **What would need a test.** Two rules are worth a frozen plan section and data nobody has seen:
  - V3b in place of V3 on CLUTRR;
  - Lb alone on ProofWriter, with Section 25's check choosing between V3-type and L-type rankers on dev.

  ProofWriter NatLang has no unused split, so its test would need new data.

**Reproduction:**

```
python experiments/3-translation/analysis/verify_cross.py \
    --clutrr RUNS/v6-dev-score-1/out/dev --clutrr RUNS/vx-dev-1/out/clutrr-dev \
    --proofwriter RUNS/p1-translate-1/out/dev --proofwriter RUNS/p1-score-1/out/dev \
    --proofwriter RUNS/vx-dev-1/out/pw-dev \
    --pairs update-1000=RUNS/vx-dev-1/out/vpw-pairs/update-1000/pw-dev.json \
    --pairs update-2000=RUNS/vx-dev-1/out/vpw-pairs/update-2000/pw-dev.json \
    --pairs final=RUNS/vx-dev-1/out/vpw-pairs/final/pw-dev.json \
    --output experiments/3-translation/results/verify_cross_v100.json
```

### 11.6 Are V3's and V4's gains robust to the translators' training seed? (plan Section 24, pre-registered)

**Design.** Every CLUTRR result above uses one training run of each translator (X2-2, seed 17). Both translators were retrained with seeds 2 and 3, using X2-2's recipe and CLUTRR's own training stories (`s-seed2-1`, `s-seed3-1`, on the V100 cluster). The 4B stop was chosen on dev by X2-2's rule: the earliest checkpoint with the best accuracy on stories with k ≥ 10. Each seed's translators produced greedy translations and samples 1–4 on test3 (1,800 stories). They were then scored with V0 and their own log-probabilities. The tests were fixed before any seed-2 or seed-3 translator was trained. **H1-S:** C10 beats C4. **H4-S:** N4 beats C10. Both use McNemar on stories, Holm over the four tests. A hypothesis counts as robust if it holds on both new seeds. Seed 17 is shown beside them; its tests were made in Section 11.1.

**Accuracy on test3 (1,800 stories):**

| Training seed | C4 (L, greedy pair) | C10 (V3, greedy pair) | N4 (V3, 4 samples on open steps) | N4u (every step) | O2 / O4 (oracle) | 0.8B alone | 4B alone (stop) |
|---|---|---|---|---|---|---|---|
| 17 (X2-2) | 77.6% | 81.3% | 87.8% | 87.9% | 83.7% / 92.1% | 69.3% | 66.4% (update 100) |
| 2 | 75.3% | 82.3% | 88.5% | 89.4% | 83.6% / 92.4% | 59.2% | 72.1% (update 250) |
| 3 | 80.7% | 85.5% | 90.8% | 90.8% | 86.2% / 93.3% | 66.8% | 78.5% (update 250) |

**Tests** (stories right under the first condition only vs the second only):

| Test | Seed 17 (reported) | Seed 2 | Seed 3 | Verdict |
|---|---|---|---|---|
| H1-S: C10 vs C4 | 92 vs 25, p = 3.4e-10 | 140 vs 15, Holm p = 5.3e-26 | 107 vs 20, Holm p = 1.5e-15 | **Robust to the training seed** |
| H4-S: N4 vs C10 | 138 vs 22, p = 9.8e-22 | 139 vs 27, Holm p = 6.8e-19 | 115 vs 19, Holm p = 1.2e-17 | **Robust to the training seed** |
| N4u vs N4 (secondary) | 8 vs 5, p = 0.58 | 17 vs 0, p = 1.5e-5 | 2 vs 2, p = 1 | N4u better for seed 2 only |
| 0.8B vs 4B alone (secondary) | 274 vs 221, p = 0.019 | 148 vs 380, p = 1.5e-24 | 129 vs 339, p = 8.1e-23 | **Direction depends on the seed** |

**Findings:**

- **Both of V3's gains hold for every seed.** The combined score beats translator confidence on the greedy pair by 3.7–7.0 points, and 4 samples on open steps add 5.3–6.5 points more.
- **The pipeline varies much less across seeds than the translators alone.** N4 lies within 87.8–90.8% (3.0 points). The 0.8B alone ranges over 10.1 points (59.2–69.3%), and the 4B alone over 12.1 (66.4–78.5%). Choosing among checked candidates absorbs most of the translators' seed variance.
- **"The 0.8B translator matches or beats the 4B" was a seed-17 result.** For seeds 2 and 3, the 4B is 12–13 points ahead. Part of this is the stopping point. For seed 17, X2-2's dev rule chose update 100, because updates 100 and 250 tied on k ≥ 10 (47.0%). For seeds 2 and 3 the rule chose update 250, the last checkpoint: dev k ≥ 10 rose from 28.8% to 47.0% (seed 2) and from 28.8% to 63.8% (seed 3) between updates 100 and 250. So the new 4B translators trained 2.5 times as long. Single-translator comparisons need several seeds, and the 4B's schedule may be too short.
- **Seed 17, used for every other CLUTRR result, is the weakest of the three on C10 and N4.** The headline numbers in Sections 11.1 and 11.4 are therefore not flattering.
- **Sampling only open steps loses nothing for seeds 17 and 3, but costs 0.9 points for seed 2** (17 stories to 0). For seed 2, the open-step gate misses some steps where both greedy translations agree, are wrong and raise no doubt.
- **Limits.** One new seed pair per seed, on one task (CLUTRR) and one test set. Translators trained on the V100 cluster (seeds 2, 3) and on the A6000 server (seed 17) are not compared by test. ProofWriter was not retrained.

**Training the 4B longer (plan Section 29, exploratory; added November 29, 2026, 7:00 am PST).** For each seed, the 4B was retrained on its full planned schedule of 660 updates. The learning-rate schedule is unchanged, so updates 1–250 repeat the runs above. The stop was chosen by the same dev rule. The new 4B's greedy text and samples 1–4 on test3 replace the earlier 4B's; the 0.8B's are unchanged. Runs `l4-seed17-1`, `l4-seed2-1` and `l4-seed3-1`, on the V100 cluster; seed 17's earlier 4B was trained on the A6000 server, so its comparison also changes machine.

Dev answer accuracy, all stories / k ≥ 10, by update:

| Seed | 100 | 250 | 400 | 500 | 660 | Chosen |
|---|---|---|---|---|---|---|
| 17 | 61.8 / 43.8 | 58.4 / 39.2 | 77.4 / 64.8 | 79.7 / 67.2 | **81.4 / 68.8** | 660 (was 100) |
| 2 | 48.3 / 28.7 | 66.1 / 47.0 | 61.2 / 40.2 | **83.9 / 72.0** | 80.8 / 67.8 | 500 (was 250) |
| 3 | 50.0 / 28.7 | 78.2 / 63.7 | 83.2 / 71.2 | 82.0 / 68.8 | **83.8 / 71.8** | 660 (was 250) |

test3 accuracy, earlier 4B → new 4B (1,800 stories):

| Seed | 4B alone | C4 | C10 | N4 | N4u | O4 (oracle) |
|---|---|---|---|---|---|---|
| 17 | 66.4 → **82.1** | 77.6 → 82.3 | 81.3 → 86.8 | 87.8 → **91.9** | 87.9 → 92.1 | 92.1 → 94.3 |
| 2 | 72.1 → **85.3** | 75.3 → 81.1 | 82.3 → 88.2 | 88.5 → **92.8** | 89.4 → 93.1 | 92.4 → 94.6 |
| 3 | 78.5 → **84.6** | 80.7 → 83.1 | 85.5 → 87.9 | 90.8 → **93.3** | 90.8 → 93.4 | 93.3 → 95.1 |

New against earlier (McNemar on stories): 4B alone 376 vs 93, 278 vs 41, 192 vs 82 (p = 2e-41, 2e-44, 2e-11); C10 159 vs 60, 137 vs 31, 101 vs 57 (p = 2e-11, 4e-17, 6e-4); N4 115 vs 40, 96 vs 18, 60 vs 16 (p = 1e-9, 5e-14, 4e-7), for seeds 17, 2 and 3.

- **The 4B was undertrained on every seed.** Dev accuracy on k ≥ 10 rose from 39–64% at update 250 to 68.8–72.0% at the chosen stop, at or near the end of the epoch. Alone on test3, the 4B gains 6–16 points and is now 13–26 points ahead of the 0.8B (59.2–69.3%).
- **The pipeline gains too.** N4 rises by 2.5–4.3 points to 91.9–93.3%, the best neural CLUTRR results on test3 so far (N8u with the earlier 4B: 88.7%). C10 rises by 2.4–5.9 points.
- **The seed spread shrinks further.** N4 now spans 1.4 points (91.9–93.3%, was 3.0), and the 4B alone 3.2 points (82.1–85.3%, was 12.1). Seed 17 is no longer the weak seed; its earlier 4B had stopped at update 100.
- **Reading.** The rule that larger models train fewer updates (plan Section 13.14) cost the CLUTRR 4B 6–16 points alone and 2.5–4.3 points inside N4. test3 has been used, so this is exploratory: adopting the full schedule, and re-running the hybrid with it, needs a fresh test set and a new frozen plan section.

Source: [`verify_long.py`](../experiments/3-translation/analysis/verify_long.py) `--l4` → `verify_long_l4.json`.

**Reproduction:**

```
python experiments/3-translation/analysis/verify_seeds.py \
    --seed 17=RUNS/v6-test3-g1-1/out/test3 ... --seed 17=RUNS/v6-test3-g6-1/out/test3 \
    --seed 17=RUNS/v6-test3-score-1/out/test3 \
    --seed 2=RUNS/s-seed2-1/out/test3 --seed 3=RUNS/s-seed3-1/out/test3 \
    --new 2 3 --output experiments/3-translation/results/verify_seeds_v100.json
```

### 11.7 Where the 0.8B translator fails (exploratory, descriptive)

*Added November 28, 2026, 10:30 pm PST. This section uses greedy translations whose test sets were already spent on their own tests: CLUTRR test3 for training seeds 17, 2 and 3, and ProofWriter test. Nothing here chose or changed a rule, and fresh set 4 was not looked at. Error kinds come from a code heuristic, described in the script.*

**CLUTRR: wrong on 7.0%, 9.1% and 8.2% of the 15,439 sentences (seeds 17, 2, 3). The number of people a sentence names matters most.**

| Names in the sentence | Share of sentences | 0.8B wrong (seeds 17 / 2 / 3) |
|---|---:|---:|
| 0 | 4% | 0% / 0% / 0% |
| 1 | 8% | 20.8% / 21.1% / 19.1% |
| 2 | 75% | 1.8% / 3.7% / 2.5% |
| 3 or more | 13% | 30.9% / 35.2% / 36.2% |

- **Sentences naming one person, or three or more, are 21% of sentences but 81%, 69% and 77% of the errors.** Pronouns, position in the story and sentence length matter much less (for example, 5.8% vs 7.7% for the first sentence vs the fourth onward, seed 17).
- **What goes wrong.** Seed 17 counts from its 1,087 wrong sentences; seeds 2 and 3 follow the same order except where noted.
  - *A false relation between two people of the sentence (521):* mostly a relation attached to the wrong person. "Gus took his son Wallace and daughter Mattie" became "Mattie is Wallace's daughter".
  - *A relation left out (342):* "Grant felt lonely when his wife Katie was gone to see her mother Myra" lost Katie–Myra.
  - *Wrong gender (85; 159 for seed 3):* this happens to the person whose gender the sentence does not state. "Katharine, Bell's daughter" became "Bell is Katharine's father". In CLUTRR that gender comes only from the name.
  - *A wrong or garbled person (76):* "Luther is Luther's father", "Ttie".
  - *"None" (57; 410 for seed 2):* the relation needs an earlier sentence, as in "Lucy was giving the girl some tips". Seed 2's 0.8B does this far more often, which explains why it scores only 59.2% alone (Section 11.6).
- **Grandparent relations are hardest per sentence** (15–23% of sentences that contain them, seed 17) but rare (about 150 sentences each).
- **The 4B is also wrong on 48%, 34% and 35% of these sentences.** That caps what the greedy pair can offer, and it is one reason samples help (Section 11.1).
- **Errors add up over a story.** The share of stories with at least one wrong 0.8B sentence rises from 14% at k = 2–5 to 39% at 6–10, 54% at 11–15 and 76% at 16–20 (seed 17).

**ProofWriter: wrong on 4.3% of 4,764 sentences, but only 44 distinct sentences.** The test set reuses crowd sentences across theories: 761 distinct sentences, 10 of which account for 131 of the 204 errors.

- **Short facts are never wrong:** sentences with one or two attributes have 0 errors out of 871. With three or more attributes: 5.9%.
- **Rules are wrong more often than facts** (5.0% against 3.0%), and so are long sentences (8.1% above 15 words, against 1.8% below 10).

| Kind (seed 17) | Wrong sentences | Distinct sentences | Example |
|---|---:|---:|---|
| Rule: a condition read as the conclusion | 66 | 7 | "A nice but rough person will also be green and cold" (gold: if nice, green and rough then cold) |
| Rule: condition added from the writer's colour | 32 | 3 | "rough and tumble yet gentle and kind" adds "gentle" |
| Fact: attribute missed | 28 | 14 | "Rough and cold that is what they say about Blue Bob" misses "blue" |
| Rule: condition dropped | 26 | 9 | "Young people who are nice and look round…" drops "young" |
| Fact: attribute added | 26 | 11 | "got wet in the rain" adds "wet" |
| Unparsable | 23 | 4 | "…then they are green and cold" (two conclusions) |
| Rule: wrong conclusion | 3 | 1 | "Interesting that all round people are cold" |

- **The largest kind is partly the labels, not the translator.** In most of its 7 sentences, the crowd writer put two attributes after the verb ("will also be green and cold"; "they can be rough but kind"). The gold rule makes one of them a condition. One label reverses the plain reading: "People turn green when they are feeling blue" has the gold "if green then blue". The 0.8B's readings are defensible, so its true error rate is somewhat below 4.3%. The labels were not corrected; every ProofWriter number in this report uses them as released.
- **The 4B is also wrong on 43% of these sentences.**

**Reading.**
- **The two tasks fail in different ways, and that matches where V3 works.**
  - *CLUTRR:* the errors are false or missing relations between people. The entailment model is good at catching false relations (Section 11.1), and completeness (K) catches missing ones.
  - *ProofWriter:* the errors are about which attribute is a condition and which is the conclusion, plus crowd colour words. The entailment model is weak at exactly that (Section 11.3).
- **Untested ideas.**
  - *CLUTRR:* send samples to sentences that name one person, or three or more, rather than to all disagreements.
  - *CLUTRR:* add more three-person sentences to the translators' training data.
  - *ProofWriter:* count the questionable labels before reading more into its small differences.
  - Either rule change would need its own plan section and data nobody has seen.

Source: [`diagnose_translator_errors.py`](../experiments/3-translation/analysis/diagnose_translator_errors.py) → `diagnose_translator_errors.json`:

```
python experiments/3-translation/analysis/diagnose_translator_errors.py \
    --clutrr 17=RUNS/v6-test3-g1-1/out/test3/greedy --clutrr 2=RUNS/s-seed2-1/out/test3/greedy \
    --clutrr 3=RUNS/s-seed3-1/out/test3/greedy --proofwriter RUNS/p1-translate-1/out/test/greedy \
    --output experiments/3-translation/results/diagnose_translator_errors.json
```

**Can the pipeline point at its own error? (exploratory; plan Section 32.4, R1)**

*Added November 28, 2026, 11:35 pm PST.* The answer is computed by code from the chosen translations, so every answer has a derivation, and every sentence in it has a step score. The story's lowest-scoring sentence is its *flagged* sentence. For now this uses all sentences: restricting to the answer's path needs a solver change. Test3, with each condition's dev threshold for 70% coverage:

| | C10 | N4 | N8u |
|---|---:|---:|---:|
| Wrong answers (of 1,800) | 336 | 220 | 204 |
| Traceable to a wrong chosen sentence | 336 | 220 | 204 |
| Flagged sentence is a wrong one: lowest / one of the two lowest | 67% / 82% | 56% / 77% | 60% / 80% |
| Chance (a random sentence of the story; about 11.5 sentences) | 15% | 13% | 14% |
| Replacing only the flagged sentence with its gold translation makes the answer right | 160 (48%) | 102 (46%) | 100 (49%) |
| Wrong answers the threshold stops on / lets through | 209 / 127 | 124 / 96 | 113 / 91 |

- **Every wrong answer is traceable.** Each contains at least one mistranslated sentence; none comes from the solver.
- **The flag points at a wrong sentence four to five times more often than chance.**
- **Correcting one flagged sentence fixes about half the wrong answers.** This stands in for the effort a person would need to repair the system's output.
- **The weak point is confident errors.** 91 of N8u's 204 wrong answers pass the threshold. A reliable system must also explain these, not only the ones it stops on.
- **Next.** Plan Section 32.4 turns this into a frozen test on fresh stories:
  - pointing at the error on the answer's path;
  - one-fix repair;
  - faithfulness by intervention, compared with the frozen 4B's chain-of-thought;
  - explanation correctness against CLUTRR's gold chains;
  - per-node calibration.

Source: [`check_derivation.py`](../experiments/3-translation/analysis/check_derivation.py) → `check_derivation_test3.json`.

### 11.8 What each signal is worth: the risk–coverage ledger (plan Section 32.3, R0; exploratory)

*Added November 28, 2026, 11:50 pm PST.* All four test sets were used before, so this is exploratory.

**Setup.** The candidates and solvers are those of Sections 11.1–11.2. V3's step score is re-ranked with one signal removed at a time, and once with only the **General** signals (translator probability L and the parse check; plan Section 32.2):
- **Task code:** CLUTRR's name, one-direction and story-consistency flags; ProofWriter's name flags.
- **K:** completeness. It still uses V0 to decide which facts are supported.
- **S:** V0's entailment score.
- **L:** the translator's own probability.

Two pools are re-ranked: the greedy pair, and the sample pool dev chose on every sentence (N8u on test3 and `test`, N16u on release-gen, N4u on ProofWriter). Thresholds come from each server's dev set. Intervals are 95% bootstraps over stories (ProofWriter: theories), 10,000 replicates.

**Change in accuracy when a signal is removed (sample pool; percentage points; \* = the 95% interval excludes zero):**

| Signal removed | Kind | test3 (N8u) | test (N8u) | release-gen (N16u) | ProofWriter (N4u) |
|---|---|---:|---:|---:|---:|
| Task-code flags | Task code | −3.8\* | −4.1\* | −3.8\* | 0.0 |
| K | External model + code | −1.9\* | −1.7\* | −0.7 | −0.5\* |
| S | External model | +0.3 | −0.4 | −0.7 | +1.1\* |
| L | General | −0.6\* | −0.2 | −0.1 | 0.0 |
| All but the General signals | – | **−10.7\*** | **−12.3\*** | **−11.3\*** | **+1.5\*** |
| *V3 accuracy, for reference* | | *88.7* | *87.4* | *68.3* | *94.7* |

**How well each ranker stops (AURC, lower is better; sample pool):**

| Arm | test3 | test | release-gen | ProofWriter |
|---|---:|---:|---:|---:|
| V3 (all signals) | 0.042 | 0.048 | 0.233 | 0.050 |
| Without S | **0.034** | **0.047** | 0.248 | **0.024** |
| Without K | 0.066 | 0.072 | 0.256 | 0.057 |
| Without task code | 0.061 | 0.068 | 0.259 | 0.050 |
| General only | 0.109 | 0.123 | 0.338 | 0.035 |

**Where the dev threshold for 95% accuracy lands on test** (coverage / accuracy answered):
- V3: test3 60% / 94.8%, `test` 59% / 94.2%.
- General only: test3 12% / 94.1%, `test` 11% / 96.0%.

On the greedy pair the pattern is the same but smaller: removing the task code costs 1.2–1.4 points, removing K 0.7–1.6, and the General-only arm 5.5–6.2 points on CLUTRR.

**Reading.**
- **On CLUTRR, the General signals alone are far from enough.** They lose 11–12 points with samples, and coverage at the 95%-accuracy threshold falls from about 60% to about 12%. Today's CLUTRR reliability comes from the external model and task code together.
- **The CLUTRR-specific flags are the largest single piece with samples** (about 4 points). Which flag earns them is the next question, and whether a task-independent version would do, for example story consistency over typed facts.
- **V0 helps through completeness, not through its own score.** Removing S changes CLUTRR accuracy by less than the noise, and stops better on test3 (AURC 0.034 vs 0.042). Removing K costs about 2 points. This revises Section 11.4's "most of V3's gain comes from the public NLI model": that comparison removed S and K together. The model is needed, but as the judge of which facts are supported, not as a minimum entailment score.
- **ProofWriter is the reverse.** The task flags never fire beyond the parse check. Removing S helps (+1.1 points; AURC halves). The General-only arm is at least as good as V3, as Sections 11.3 and 11.5 found.
- **Both-translator probability (Lb) is now the deciding piece for a general system.** On dev it separated right from wrong candidates far better than L (AUROC 0.910 vs 0.827 on CLUTRR; Section 11.5). On test4 (Section 11.9) the ordering held (AUROC 0.909 vs 0.823), and ranking by Lb instead of L gained 5.6 points with no outside model, closing more than half of L's gap to V3. The ledger's Lb rows below confirm this on three CLUTRR sets.
- **Caveat.** Accuracy "@70%" is each arm at its own dev threshold, and coverage does not always carry over: on ProofWriter, the arm without S answers 57–59% of questions, not 79%. Compare how well arms stop by AURC.

**Both translators' probability in the ledger (plan Section 35, exploratory; added November 29, 2026, 7:00 am PST).** Every candidate of CLUTRR dev, test3 and `test` was scored by both translators (`vxe-dev-1`, `vxe-test3-1`, `vxe-test-1`, on the V100 cluster, like the candidates), as test4 had been (Section 11.9). Two arms were added: **General only, Lb** (Lb with only the parse check) and **V3 with Lb** (S × K × Lb, all flags). test4 is a fourth set here; its V3 and V3-with-Lb rows reproduce Section 11.9's N8u-V3 (87.6%) and N8u-V3b (88.0%), which checks the code.

Accuracy on the sample pool (N8u), with the difference from V3 in points (\* = the 95% interval excludes zero):

| Arm | Kind | test3 | test | test4 |
|---|---|---:|---:|---:|
| V3 | General + external model + task code | 88.7 | 87.4 | 87.6 |
| V3 with Lb | General + external model + task code | 89.2 (+0.6\*) | 88.1 (+0.7\*) | 88.0 (+0.4\*) |
| General only, Lb | General (two translators) | 83.1 (−5.6\*) | 81.2 (−6.2\*) | 82.2 (−5.4\*) |
| General only, L | General | 78.0 (−10.7\*) | 75.1 (−12.3\*) | 75.5 (−12.1\*) |

How well each arm stops: AURC; then coverage / accuracy answered at the dev threshold for 95% accuracy:

| Arm | test3 | test | test4 |
|---|---|---|---|
| V3 | 0.042; 60% / 94.8% | 0.048; 59% / 94.2% | 0.049; 59% / 93.9% |
| V3 with Lb | **0.036**; 62% / 95.2% | **0.044**; 60% / 94.6% | **0.046**; 61% / 93.8% |
| General only, Lb | 0.060; 54% / 95.3% | 0.076; 53% / 93.0% | 0.066; 52% / 95.0% |
| General only, L | 0.109; 12% / 94.1% | 0.123; 11% / 96.0% | 0.118; 12% / 94.2% |

AUROC, right against wrong candidates (S / L / Lb): test3 0.788 / 0.832 / 0.917; `test` 0.795 / 0.817 / 0.899; test4 0.791 / 0.823 / 0.909.

On the greedy pair, General only with Lb loses 2.2–2.6 points to V3 (with L: 5.5–6.2), and V3 with Lb changes V3 by −0.1 to +0.6.

- **Lb halves the General-only gap on every CLUTRR set,** from 11–12 points to 5–6. Coverage at the 95%-accuracy threshold rises from about 12% to about 53%, close to V3's 60%. With no outside model and no task code, ranking by the two translators answers about half of the stories at about 95%.
- **V3 with Lb beats V3 on all three sets,** by 0.4–0.7 points (every interval excludes zero), and stops a little better (lower AURC on all three). Small, but consistent.
- **The remaining 5–6 points come from the outside model and the task code.** On test4, CLUTRR's code flags alone add 1.4 points on top of Lb (Section 11.9's Lb ranking with flags, 83.6%, against 82.2% here).
- **Caveat.** Every set has been used, so this is exploratory.

Source: [`r0_ledger.py`](../experiments/3-translation/analysis/r0_ledger.py) → `r0_ledger.json` (every arm, both pools, both thresholds and the bootstrap intervals); with `--cross`, `r0_ledger_cross.json` (the Lb arms on test3, `test` and test4).

### 11.9 Fresh stories (test4): the hybrid and both-translator scoring (plan Sections 27 and 28, pre-registered)

*Added November 29, 2026, 1:50 am PST. Both tests were frozen before test4 was built (Section 27, 12:20 pm) or scored (Section 28, 5:40 pm, November 28). test4 is 1,800 new CLUTRR stories built like test2 and test3 (k = 2–20, 200 per length) that no model or rule had seen. Everything ran on the V100 cluster: translations by `v8-test4-g1..g3-1`, scoring by `v8-test4-score-1` (finished 12:01 am), cross-scoring by `vx-test4-1` (finished 12:42 am). McNemar, two-sided, Holm within each section.*

**HY (Section 27): rules first, then N8u when the rules give no answer.**

| Pipeline | test4 accuracy | test3, for comparison (Section 11.4, exploratory) |
|---|---|---|
| **Hybrid (rules, then N8u)** | **94.4%** | 95.6% |
| Hybrid with N4 | 93.9% | 95.5% |
| N8u | 87.6% | 88.7% |
| N4 | 86.4% | – |
| Rules alone | 83.8% | 86.0% |
| C10 (greedy pair) | 80.0% | 81.3% |

- **HY1 (primary) holds:** the hybrid beats N8u. 129 stories are right only with the hybrid and 6 only with N8u; p = 3.6e-31 (Holm 3.6e-31).
- **HY2 holds:** the hybrid beats the rules alone, 192 vs 0, p = 3.2e-58 (Holm 6.4e-58). The fallback never turns a rules answer wrong, by construction, so every difference is a story the rules left unanswered.
- **HY3 holds:** when the rules answer (1,514 stories, 84.1%), they are right on 1,508 (99.6%; Wilson 95% interval 99.1–99.8%, above the 98% floor). On test3 it was 1,548 of 1,549.
- **The fallback does the hard stories.** It runs on 15.9% of stories (19.7% of sentences). N8u is right on 192 of those 286 (67%), against 87.6% on all stories: the phrasings the rules miss are also hard for the translators.
- **Cost:** by the same sentence-share estimate as Section 11.4, about 5 s of V100 time per story, against 26 s for N8u on every story. Not separately timed.
- **8 samples beat 4 again** (secondary, H6): 40 vs 19, p = 0.009. That is the fourth CLUTRR test set where it holds (Section 11.1).
- **By chain length** (200 stories each):

| k | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid | 99.5 | 98.5 | 96.5 | 95.5 | 94.5 | 95.0 | 93.0 | 84.0 | 93.5 |
| N8u | 99.0 | 97.0 | 94.5 | 89.0 | 88.5 | 85.5 | 85.5 | 74.0 | 75.5 |
| Rules | 93.5 | 95.0 | 85.0 | 85.5 | 85.0 | 87.0 | 76.5 | 66.5 | 80.0 |

  The hybrid's lead over N8u grows with length, from 0.5 points at k = 2 to 18 at k = 20. k = 16 is the hardest length for all three; 200 stories per length gives intervals of about ±3–5 points, so the dip at 16 against 20 may be noise.

**VT (Section 28): ranking with both translators' probability.** Pool: greedy + 8 samples of each translator on every step; code flags first, as in V3.

| Ranking | Outside model? | test4 accuracy |
|---|---|---|
| V3b = S × K × Lb | yes (V0) | **88.0%** |
| V3 = S × K × L (Section 27's N8u) | yes (V0) | 87.6% |
| Lb alone | no | 83.6% |
| L alone | no | 78.0% |
| Hybrid, fallback V3b / V3 | yes | 94.5% / 94.4% |

- **HX1 (primary) holds, by a small margin:** V3b beats V3, 8 vs 1 discordant stories, p = 0.039 (Holm 0.039). The plan expected it might not reach significance (dev: a net 6 of 900). The gain is 0.4 points.
- **HX2 holds clearly:** Lb alone beats L alone, 141 vs 41, p = 4.8e-14 (Holm 9.5e-14), a gain of 5.6 points with no outside model.
- **Separating right from wrong candidates (AUROC):** Lb 0.909, L 0.823, S 0.791. Dev gave 0.910, 0.827 and 0.792, so the ordering carries over unchanged to fresh stories.
- **V0 still adds 4 points beyond Lb.** S × K × Lb beats Lb alone by 4.4 points. Without V0, Lb closes 5.6 of the 9.6 points between L alone and V3. Both rankings without V0 keep the CLUTRR code flags, so in Section 32.2's ledger they are "General + Task code", not General only.
- **The second translator adds nothing to the hybrid** (1 vs 0 discordant). The rules already take the stories where the ranking matters least.

**Reading.**
- **Section 11.4's exploratory hybrid result holds on fresh stories.** Rules that abstain, followed by the neural pipeline, beat the neural pipeline by 6.8 points and the rules by 10.6, at about a fifth of the neural pipeline's GPU time. On a closed-vocabulary task this is the strongest system so far.
- **Lb is the best general signal measured so far,** and its dev advantage carried over intact. It is the natural replacement for L in Section 32's general-only arm and in the R2 cascade. On CLUTRR the outside entailment model still adds about 4 points on top of it.

Sources: [`verify_hybrid.py`](../experiments/3-translation/analysis/verify_hybrid.py) → `verify_hybrid_test4.json` (the script checks the frozen rule and solver hashes first); [`verify_cross_test.py`](../experiments/3-translation/analysis/verify_cross_test.py) → `verify_cross_test4.json`.

### 11.10 The full-schedule CLUTRR 4B on fresh stories (test5) (plan Sections 36 and 36.1, pre-registered)

*Added November 29, 2026, 1:05 pm PST; training seeds 2 and 3 added at 4:36 pm and 7:56 pm. Seed 17 first, seeds 2 and 3 below. Frozen at 7:05 am, before test5 was built: 1,800 new CLUTRR stories (k = 2–20, 200 per length) built like test2–test4 that no model or rule had seen. Two pairs of translators, both with the same X2-2 0.8B: the **new 4B** is Section 11.6's full-schedule choice (update 660), the **earlier 4B** is the X2-2 4B used in every earlier CLUTRR test (update 100). Everything ran on the V100 cluster (12 jobs, all finished by 12:57 pm); the two pairs were scored in separate runs. McNemar, two-sided, Holm over HF1–HF3.*

| Pipeline | New 4B | Earlier 4B | test4, earlier 4B (Section 11.9) |
|---|---|---|---|
| **Hybrid (rules, then N8u)** | **94.8%** | 94.4% | 94.4% |
| N8u (V3, greedy + 8 samples of both translators) | 92.1% | 86.7% | 87.6% |
| V3b (V3 with Lb) | 92.1% | 87.2% | 88.0% |
| Lb alone, after the flags | 88.2% | 83.1% | 83.6% |
| C10 (greedy pair) | 87.3% | 79.4% | 80.0% |
| General only, Lb (no outside model, no task code) | 86.7% | 81.8% | – |
| Rules alone | 84.1% | 84.1% | 83.8% |
| L alone, after the flags | 83.8% | 76.9% | 78.0% |
| General only, L | 82.6% | 75.1% | – |
| 4B alone (greedy) | 82.0% | 65.8% | – |

- **HF1 (primary) holds:** N8u with the new 4B beats N8u with the earlier 4B by 5.4 points. 122 stories are right only with the new 4B and 25 only with the earlier one; p = 1.6e-16 (Holm 4.8e-16). The plan expected about 3 points (Section 11.6 found +2.5 to +4.3 on test3).
- **HF2 does not hold:** the hybrid gains 0.4 points with the new 4B as its fallback (21 vs 13, p = 0.23). The plan expected this might not reach significance: the rules answer 84% of stories, so the fallback decides only 284.
- **HF3 holds:** the hybrid still beats N8u with the new 4B, 53 vs 3, p = 8.1e-13 (Holm 1.6e-12). Its lead shrinks from 7.7 points to 2.7.
- **The rules again pass the 98% floor (HY3):** they answer 1,516 stories (84.2%) and are right on 1,513 (99.8%; Wilson 95% interval 99.4–99.9%).
- **Secondary.** The 4B alone gains 16.2 points (381 vs 89) and C10 7.9 (192 vs 50), as on test3. With the new pair, Lb no longer adds anything inside V3 (V3b vs V3: 1 vs 1, against 8 vs 1 on test4), but still beats L alone by 4.4 points (110 vs 31, p = 1.4e-11).
- **Separating right from wrong candidates (AUROC), new pair / earlier pair:** S 0.837 / 0.793, L 0.798 / 0.827, Lb 0.899 / 0.911. The new 4B's own probability separates less well, although its candidates are right more often; Lb stays the best signal with either pair.
- **Without the outside model**, the new pair's General-only arm with Lb (86.7%) equals the earlier pair's full V3 pipeline (86.7%).
- **By chain length** (200 stories each):

| k | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid, new 4B | 98.5 | 99.0 | 96.0 | 98.0 | 95.5 | 93.0 | 90.0 | 95.5 | 88.0 |
| Hybrid, earlier 4B | 98.5 | 99.0 | 96.5 | 97.0 | 95.0 | 94.0 | 90.5 | 93.5 | 85.5 |
| N8u, new 4B | 98.0 | 98.0 | 95.0 | 96.0 | 94.0 | 88.5 | 89.0 | 89.5 | 80.5 |
| N8u, earlier 4B | 96.0 | 95.5 | 91.5 | 88.5 | 88.5 | 85.5 | 85.0 | 78.0 | 71.5 |
| Rules | 93.0 | 92.5 | 92.5 | 86.0 | 85.5 | 82.5 | 77.5 | 77.5 | 69.5 |

  The new 4B helps N8u most on long chains (+11.5 points at k = 16, +9 at k = 20). The hybrid's differences are within ±2.5 points at every length, about the size of the noise with 200 stories.

**Risk–coverage** (thresholds from CLUTRR dev with the same pair; coverage / accuracy on test5):

| Ranking | Pair | Accuracy | AURC | At the dev 70%-coverage threshold | At the dev 95%-accuracy threshold |
|---|---|---|---|---|---|
| N8u (V3) | new | 92.1% | **0.030** | 69% / 96.0% | **93% / 94.7%** |
| N8u (V3) | earlier | 86.7% | 0.052 | 70% / 92.0% | 59% / 93.6% |
| V3b | new | 92.1% | 0.028 | 69% / 96.0% | 93% / 94.8% |
| General only, Lb | new | 86.7% | 0.052 | 69% / 93.3% | 60% / 94.7% |
| General only, Lb | earlier | 81.8% | 0.076 | 70% / 89.2% | 51% / 94.3% |
| General only, L | new | 82.6% | 0.093 | 67% / 88.2% | 20% / 93.8% |
| General only, L | earlier | 75.1% | 0.123 | 70% / 84.5% | 12% / 93.7% |

  With the new 4B, the pipeline answers 93% of fresh stories at the dev 95% threshold, against 59% with the earlier 4B. In both, the test accuracy at that threshold falls short of 95% by 0.3–1.4 points.

**Training seeds 2 and 3 (plan Section 36.1).** The same test with the translators trained with seeds 2 and 3 (Section 11.6): each seed's 0.8B, its **earlier 4B** at update 250 and its **new 4B** chosen on dev (seed 2 update 500, seed 3 update 660). Seed 2's 9 runs finished on the V100 cluster at 4:06 pm, seed 3's at 5:21 pm. As planned, seeds 2 and 3 have no dev candidates with 8 samples, so they have no risk–coverage readout.

| Pipeline (accuracy, %) | Seed 17: new / earlier 4B | Seed 2: new / earlier 4B | Seed 3: new / earlier 4B |
|---|---|---|---|
| **Hybrid (rules, then N8u)** | **94.8** / 94.4 | **95.2** / 94.3 | **95.5** / 94.9 |
| N8u | 92.1 / 86.7 | 92.6 / 89.1 | 92.3 / 89.8 |
| V3b | 92.1 / 87.2 | 92.7 / 89.2 | 92.5 / 89.8 |
| Lb alone, after the flags | 88.2 / 83.1 | 88.9 / 84.1 | 88.2 / 86.2 |
| General only, Lb | 86.7 / 81.8 | 87.7 / 83.2 | 87.3 / 86.2 |
| C10 | 87.3 / 79.4 | 86.9 / 81.0 | 88.4 / 84.4 |
| 4B alone (greedy) | 82.0 / 65.8 | 83.9 / 70.5 | 84.9 / 76.9 |
| L alone, after the flags | 83.8 / 76.9 | 81.5 / 77.7 | 84.4 / 81.4 |
| General only, L | 82.6 / 75.1 | 78.3 / 74.4 | 83.4 / 79.7 |

| Test | Seed 17 | Seed 2 | Seed 3 | Robust to the seed (holds on all three)? |
|---|---|---|---|---|
| HF1: N8u, new vs earlier 4B | **Holds:** +5.4 points, 122 vs 25, Holm p = 4.8e-16 | **Holds:** +3.4, 78 vs 16, Holm p = 1.2e-10 | **Holds:** +2.5, 56 vs 10, Holm p = 1.4e-8 | **Yes** |
| HF2: hybrid, new vs earlier 4B | Does not hold: +0.4, 21 vs 13, p = 0.23 | **Holds:** +0.9, 19 vs 2, Holm p = 2.2e-4 | **Holds:** +0.6, 13 vs 2, Holm p = 0.0074 | **No** (same direction on all three) |
| HF3: hybrid vs N8u, new 4B | **Holds:** 53 vs 3, Holm p = 1.6e-12 | **Holds:** 51 vs 3, Holm p = 8.8e-12 | **Holds:** 60 vs 3, Holm p = 2.7e-14 | **Yes** |

- The rules are the same for every seed, so HY3 (1,513 of 1,516 right) and the fallback share (15.8%) do not change.
- Secondary: the 4B alone gains 16.2, 13.4 and 8.0 points (381 vs 89, 286 vs 45, 213 vs 69), C10 7.9, 5.9 and 4.0 (192 vs 50, 143 vs 37, 118 vs 46). With the new pair, V3b and V3 tie on every seed (1 vs 1, 4 vs 2, 3 vs 0). Lb beats L after the flags on every seed, by 4.4, 7.4 and 3.8 points (110 vs 31, 157 vs 23, 105 vs 38; p ≤ 2e-8).
- Separating right from wrong candidates (AUROC), new pair / earlier pair:

| Signal | Seed 17 | Seed 2 | Seed 3 |
|---|---|---|---|
| S (entailment model) | 0.837 / 0.793 | 0.708 / 0.682 | 0.861 / 0.842 |
| L (author's probability) | 0.798 / 0.827 | 0.792 / 0.818 | 0.798 / 0.825 |
| Lb (both translators) | 0.899 / 0.911 | 0.917 / 0.920 | 0.906 / 0.920 |

- At k = 20, N8u rises from 71.5 to 80.5 (seed 17), 74.0 to 82.5 (seed 2) and 75.5 to 83.0 (seed 3); the hybrid from 85.5 to 88.0, 84.5 to 89.0 and 87.0 to 89.5.

**Reading.**
- **The full training schedule improves the neural pipeline on fresh stories, on all three seeds (HF1 is robust):** +5.4, +3.4 and +2.5 points. The gain is largest where the earlier 4B was weakest (65.8%, 70.5% and 76.9% alone; seed 17's earlier 4B stopped at update 100, the others at 250). With the new 4B, N8u is 92.1–92.6% on every seed, a spread of 0.5 points against 3.1 with the earlier 4B. At k = 20 it gains 7.5–9 points.
- **The hybrid gains a little on every seed, but HF2 is not robust:** +0.4 (not significant), +0.9 and +0.6 points. The rules answer 84% of stories at 99.8%, so the hybrid's accuracy is set mostly by them. With the new 4B it scores 94.8–95.5%.
- **Rules first stays ahead of N8u on every seed (HF3 is robust):** by 2.7, 2.6 and 3.2 points with the new 4B, against 7.7, 5.2 and 5.1 with the earlier one.
- **Lb adds nothing inside V3 with the new 4B, on any seed** (1 vs 1, 4 vs 2, 3 vs 0), and 0.1 and 0.0 points with seeds 2 and 3's earlier 4B. Its earlier gain of 0.4–0.7 points inside V3 was found only with seed 17's earlier 4B. Without the outside model it still beats L by 4–7 points on every seed, and it is the steadiest right-from-wrong signal across seeds (AUROC 0.90–0.92, against 0.71–0.86 for S).

Source: [`verify_f5.py`](../experiments/3-translation/analysis/verify_f5.py) → `verify_f5_test5.json` (seed 17), `verify_f5_test5_seed2.json` and `verify_f5_test5_seed3.json`. It was checked on test4 before test5 was read, and it checks the frozen rule and solver hashes first.

### 11.11 Reading and next steps (as of November 29)

- **The full-schedule CLUTRR 4B is the better translator for the neural pipeline on fresh stories, on all three training seeds (Section 11.10; HF1 robust).** N8u rises by 5.4, 3.4 and 2.5 points, to 92.1–92.6%; for seed 17 it answers 93% of stories at the dev 95% threshold, against 59%. The rules-first hybrid gains 0.4–0.9 points, significant for two seeds of three (HF2 not robust), and still leads N8u by 2.6–3.2 points on every seed (HF3 robust), at 94.8–95.5%.
- **Rules first, then the neural pipeline, is confirmed on fresh stories (Section 11.9).** 94.4% on test4 against 87.6% for N8u and 83.8% for the rules alone. When the rules answer, they are right 99.6% of the time. Both-translator probability (Lb) also held up: the best right-from-wrong signal on fresh stories (AUROC 0.909), +5.6 points over L with no outside model, and a small but significant gain inside V3 (+0.4). In the ledger it halves the General-only gap on three CLUTRR sets, from 11–12 points to 5–6 (Section 11.8).
- **More samples beat 4 on all four CLUTRR test sets (Sections 11.1 and 11.9).** On test3 the margin was narrow (p = 0.048). It is clear on the released test (46 vs 14, p = 4e-5), on the release's generalisation stories on the A6000 server (16 samples, 87 vs 37, p = 8e-6) and on test4 (40 vs 19, p = 0.009). Most of the gain comes from the first 4 samples (+4.9 to +6.5 points), and each doubling after that adds less.
- **On CLUTRR, the gains come from the method, not from one training run (Section 11.6).** C10 > C4 and N4 > C10 hold for all three translator seeds, and N4 varies by 3 points across seeds while the single translators vary by 10–12. Which translator size is better depended on the seed and the stopping point. Trained on its full schedule, the 4B leads on every seed and N4 reaches 91.9–93.3% (Section 11.6, exploratory).
- **V3 helps when its checker is better than the translator at spotting the translator's errors.** On CLUTRR it is, and more samples keep helping (V4, V6). On ProofWriter the trained translators are already right on about 95% of sentences, V0 is weaker than their own probability on rules, and more samples hurt. The recipe is not task-independent: the checker has to be measured on the errors the translator actually makes.
- **The ProofWriter result stands as frozen.** Any changed rule, such as giving L more weight or relying on L for rule sentences, would need a new plan section, chosen on dev and tested on data nobody has looked at. ProofWriter NatLang has no unused split.
- **A dev check gives the right advice on both tasks (exploratory, plan Section 25).** On dev open steps whose pool holds both a right and a wrong candidate, compare how often the top candidate by V3's score and by L alone is right, and add samples only if V3 is at least as good. CLUTRR dev: V3 91% vs L 77% with samples (94% vs 80% on the greedy pair), so add samples. ProofWriter dev: V3 65% vs L 91% with samples (81% vs 94% on the pair), so do not. Source: [`check_samples.py`](../experiments/3-translation/analysis/check_samples.py) → `check_samples_v100.json`. Both test results were known when the check was run, so it should be frozen before it is used on a new task.
- **Direction from here (plan Section 32, November 28).** The headline claim becomes **reliability**: right more often, knows when to stop, and points at what to check. Verification is the means.
  - **Measure:** every study reports risk–coverage, with a ledger labelling each signal as general, external model, task code or task rules, and a general-only arm.
  - **R1:** answers with a checked derivation (Section 11.7).
  - **R2:** escalating from rules to samples before abstaining, to cut cost.
  - **On CLUTRR and ProofWriter, the hand-written rules set the reliability bar** (86% of test3 answered at 99.9% accuracy). Claims for the learned parts need text that rules cannot cover, starting with medical calculations.
- **Translation itself works on ProofWriter:** 95.6% of questions with the 0.8B translator alone, against 68.9% for the frozen 4B reasoning step by step. Training the 4B translator to update 1,000 instead of 250 raises it to 96.9%, above every earlier ProofWriter pipeline (Section 11.2, exploratory). The 0.8B was already at its best checkpoint. The 4B leads on three training seeds (96.9–98.9%). With it, only both translators' probability improves on the 4B alone (+0.4 points), and V3 and samples lower accuracy.

**Reproduction** (`RUNS` is the local folder of fetched runs):

```
python experiments/3-translation/analysis/verify_scaling.py \
    --dir dev=RUNS/v6-dev-g1-1/out/dev --dir dev=RUNS/v6-dev-g2-1/out/dev \
    --dir dev=RUNS/v6-dev-score-1/out/dev \
    --dir test3=RUNS/v6-test3-g1-1/out/test3 ... --dir test3=RUNS/v6-test3-g6-1/out/test3 \
    --dir test3=RUNS/v6-test3-score-1/out/test3 \
    --dev dev --splits test3 --output experiments/3-translation/results/verify_scaling_v100.json
python experiments/3-translation/analysis/verify_scaling.py \
    --dir dev=RUNS/v4-release-1/out/dev --dir dev=RUNS/v6-release-1/out/dev \
    --dir release-gen=RUNS/v4-release-1/out/release-gen --dir release-gen=RUNS/v6-release-1/out/release-gen \
    --dev dev --splits release-gen --output experiments/3-translation/results/verify_scaling_a6000.json
python experiments/3-translation/analysis/verify_pw.py \
    --dir dev=RUNS/p1-translate-1/out/dev --dir dev=RUNS/p1-score-1/out/dev \
    --dir test=RUNS/p1-translate-1/out/test --dir test=RUNS/p1-score-1/out/test \
    --baseline cot=RUNS/p1-baseline-1/out/baseline-4b/cot-1 ... --baseline cot=.../cot-4 \
    --baseline direct=RUNS/p1-baseline-1/out/baseline-4b/direct-1 \
    --output experiments/3-translation/results/verify_pw_v100.json
python experiments/3-translation/analysis/diagnose_pw_n4.py --dir test=RUNS/p1-translate-1/out/test \
    --dir test=RUNS/p1-score-1/out/test --output experiments/3-translation/results/diagnose_pw_n4.json
```

### 11.12 Where things stand (December 2, 2026, 4:10 pm PST)

Twenty-five studies have finished since the evening of November 28, and none is running. The latest are U1 (one 0.8B translator and one 0.8B step solver across five task families), U2 (which signal predicts failure) and two MuSiQue development runs on paragraph retrieval and hop controls (Sections 11.23–11.24). Before them came C1-dev (11.18), TR1 (11.19), D0 on MuSiQue (11.20), B1 on translated graphs, pre-registered, where all four tests hold (11.21), and C1S (11.22). The last two were G1, the neural half of the review of graphs built from translated facts (V100 cluster, all ten jobs fetched by 10:09 pm on November 30; Section 11.17), and the step-solving readiness stage B0 (A6000 server, first GPU; its last run fetched at 1:00 am on December 1; Section 11.14), which restarted at 7 am on November 30 after its first runs exposed a gap in the training data. Each was written into the plan before its results existed; the pre-registered ones fixed their tests in advance.

| Study | Plan section | Kind | Status | Results expected (PST) | What it decides |
|---|---|---|---|---|---|
| 8 and 16 samples on CLUTRR's release sets (A6000 server) | 21 | Pre-registered replication | **Done** (8:45 pm, November 28): H6-P holds, 16 samples beat 4 (p = 8e-6); Section 11.1 | – | Whether more samples help on CLUTRR's release generalisation stories, on a second machine |
| Rules first, then the neural pipeline, on fresh set 4 (HY) | 27 | Pre-registered | **Done** (12:02 am): HY1, HY2 and HY3 hold; hybrid 94.4% vs N8u 87.6%; Section 11.9 | – | Whether the hybrid beats N8u and the rules alone, and whether the rules are at least 98% right when they answer |
| Cross-scoring on fresh set 4 (VT) | 28 | Pre-registered | **Done** (12:43 am): HX1 holds narrowly (+0.4, p = 0.039), HX2 clearly (+5.6, p = 5e-14); Section 11.9 | – | Whether both translators' probability helps V3 (HX1) and beats the author's probability with no outside model (HX2) |
| The CLUTRR 4B on its full schedule, seeds 17, 2 and 3 (L4) | 29 | Exploratory | **Done** (4:20, 4:40 and 4:56 am): the 4B alone gains 6–16 points on test3 and N4 2.5–4.3, to 91.9–93.3%; Section 11.6 | – | Whether the 4B was undertrained at 250 of 660 updates (Section 11.6), alone and inside the pipeline |
| The ProofWriter translators on their full schedule (PWL) | 30 | Exploratory | **Done** (3:12 am): the 4B improves from 94.8% to 96.9% at update 1,000; the 0.8B is unchanged; Section 11.2 | – | Whether longer training raises ProofWriter accuracy (Section 11.2 found both translators still improving) |
| The ProofWriter pipeline with the longer-trained 4B (PW2) | 33 | Exploratory | **Done** (4:04 and 4:19 am): only Lb beats the 4B alone (+0.4); V3 and samples are worse; the dev choice (C10) fails on test; Section 11.2 | – | Whether choosing between translators, V3 or Lb still helps when one translator is clearly better |
| ProofWriter translators with seeds 2 and 3 (PWS) | 34 | Exploratory | **Done** (5:25 and 5:41 am): the 4B is better on all three seeds (96.9–98.9% against 95.6–96.3%); Section 11.2 | – | Whether "the 4B is the better ProofWriter translator" holds beyond one seed |
| Both translators' scores on CLUTRR dev, test3 and test (VXE) | 35 | Exploratory | **Done** (4:24, 5:10 and 5:15 am): General only with Lb loses 5–6 points to V3, against 11–12 with L; V3 with Lb gains 0.4–0.7; Section 11.8 | – | Whether Lb closes the General-only gap in the ledger on every CLUTRR set |
| The full-schedule CLUTRR 4B on fresh set 5, seed 17 (F5) | 36 | Pre-registered | **Done** (12:57 pm): HF1 holds (N8u +5.4 points, to 92.1%), HF2 does not (hybrid +0.4), HF3 holds (hybrid 94.8% vs N8u 92.1%); Section 11.10 | – | Whether the new 4B improves N8u and the hybrid on unseen stories, and whether the hybrid still beats N8u with it |
| F5 with training seeds 2 and 3 | 36.1 | Pre-registered | **Done** (4:06 and 5:21 pm): HF1, HF2 and HF3 hold for both seeds. Over three seeds HF1 and HF3 are robust; HF2 is not (it failed for seed 17); Section 11.10 | – | Whether HF1–HF3 hold for all three training seeds |
| R1 and R2 on fresh set 6: answers with a checked derivation, and sampling only where unsure | 37 | Pre-registered | **Done** (12:02 pm, November 30; the test scoring job started at 10:58 am, hours early, after its limit was cut to 1 hour 15 minutes): HR1, HR2, HR3 and HR4 all hold. The least confident path sentence is the wrong one in 60% of N8u's wrong answers (14% by chance); one fix repairs 55%; the cascade is within 0.1 point of N16u (92.6% vs 92.7%) at 23% of the generations, and within 0.2 with rules first (94.9% vs 95.1%) at 26%; Section 11.16 | – | Whether the derivation points at the wrong sentence (HR1) and one fix repairs at least 35% of wrong answers (HR2); whether sampling only where unsure matches sampling everywhere at under half the cost (HR3, HR4) |
| MedCalc reliability: a pool of samples, a ranking signal and abstention (MA) | 38 | Pre-registered | **Done** (dev 10:40 pm, test 2:34 am): HM1 and HM2 do not hold. MA\* (the pool ranked by S×Lb, chosen on dev) 77.8% vs C4 78.5% (47 vs 55 items, p = 0.49); AURC 0.066 vs 0.063; Section 11.13 | – | Whether a pool of samples beats the greedy pair's 78.5% (HM1), and whether its score tells when to stop better than the translators' own confidence (HM2), on text that rules cannot cover |
| A small model solves step by step, and each step is checked (SB, Stage B0) | 39 (draft) | Development only | **Done** (first runs from 11:04 pm; halted at 6:45 am after four of seven; all seven rerun from 7 am with a fixed training mixture on the A6000 server's first GPU, the last fetched at 1:00 am on December 1). Qwen3.5 0.8B, 2B and 4B, frozen with worked examples and trained, on dev at steps of 1, 2 and 4 updates. Trained with LoRA, every size is at the ceiling at its chosen stop: 0.8B 100%, 100%, 98.4% (update 800); 2B 100%, 100%, 99.2% (update 900); 4B 100%, 100%, 99.2% (update 800). The 0.8B trained in full reaches 60.2–62.5%. Frozen: 0.8B 1.6% at every k; 2B 84.4%, 2.3%, 9.4%; 4B 8.6%, 70.3%, 46.1%. The dev rule picks the frozen 2B at k = 1 (84.4%) as the bar for B1; Section 11.14 | – | Readiness (at least 95% of step outputs parse), each trained solver's checkpoint, and the dev choices (step size, the frozen bar, the step signal) before Section 39 is frozen and its test panels are built |
| How the trained 0.8B and 2B hold up on harder chains (SBD, SBD3), and whether the step checks rank answers where there are errors (SBD2, SBD3) | 39 (exploratory notes) | Exploratory, development only | **Done** (SBD: four jobs, fetched 12:53 pm–1:09 pm; SBD2: four jobs, run from about 2:27 to 3:04 pm; SBD3: six jobs, fetched 6:32–6:58 pm; all on the V100 cluster). SBD and SBD3: the trained 0.8B and 2B stay at 93.8–100% on 32-update, unequal and new-name chains. SBD2 and SBD3: on solvers that err (earlier checkpoints, the full fine-tune), the weakest step's probability cuts the ranking error (AURC) of the final step alone by 27–82%; the code check does best; the model's own review is near random for the 0.8B and better than random but never best for the 2B. The V100 cluster gives the A6000's answers on 93–100% of questions; Section 11.14 | – | How hard B1's test panels must be to leave errors for HS2 and HS3, and which step signal dev rule 4 is likely to pick |
| The graph built from translated facts, and its review (G0, G1) | 40, 40.1 | Exploratory, development only | **Done.** G0 (CPU, 4:34 pm): code checks catch all 98 structural errors in graphs built from T1a's translations, with 1 false alarm in 1,105 correct graphs, but only 10 of 715 value errors, nearly all one comparison's direction flipped. G1 (V100 cluster, ten jobs, fetched 7:45–10:09 pm): the other translators' probability separates wrong comparison sentences from right ones with AUROC 0.95–0.99 and points at the wrong sentence in 50–90% of wrong graphs (5–6% by chance). Repair when both other translators prefer the flip raises the 2B from 52.8% to 60.5% and the 4B from 45.0% to 63.0%, but lowers the 0.8B (the best translator, 75.5%); Section 11.17 | – | Whether the graph's values can be reviewed neuro-symbolically well enough to start C1 |
| The step solver on graphs built from translated facts (C1-dev) | 41 | Exploratory, development only | **Done** (A6000 server, both GPUs, 1:31–8:57 am; two checks on the V100 cluster). At one update per call the trained 0.8B and 2B solvers add no errors: on the 0.8B translator's graphs they score 83.8%, against 83.6% for code on the same graphs (100% on gold facts). The frozen 2B scores 74.1% (87.8% on gold facts). Ranking by P × P\_other gives AURC 0.093 against 0.244 at random on F1 and F2; Section 11.18 | – | How much is lost when the graph is built from translation instead of supplied, whether the solver adds its own errors, and whether the weakest step or sentence points at the cause |
| Re-translating the sentences the translators disagree on (TR1) | 42 | Exploratory, development only | **Done** (A6000 server, second GPU, 9:30–11:45 am). The best chooser, the 0.8B's own probability, gains 1.1 points (75.5% to 76.6%); choosers that include the 2B and 4B fall to 50–60%. Not adopted under B1's rule; Section 11.19 | – | Whether re-translation repairs the flipped comparisons before B1 |
| B1 on translated graphs: the step solver's test on fresh panels | 43 | Pre-registered | **Done** (A6000 server, second GPU, 11:55 am–3:49 pm): all four tests hold. Trained 0.8B 69.8% vs frozen 2B 61.8% (HB1) and trained 4B 69.7% (HB2); AURC 0.141 vs 0.251 for the final step (HB3); pointing 40.5% vs 3.4% (HB4); Section 11.21 | – | HB1–HB4 |
| D0: frozen models on MuSiQue multi-hop questions | 44 | Exploratory, development only | **Done** (V100 cluster, by 1:52 pm): exact match directly / reasoning first / hop by hop: 0.8B 16.4 / 20.2 / 24.6%, 2B 28.2 / 36.4 / 36.4%, 4B 34.0 / 46.0 / 40.2%; Section 11.20 | – | The headroom of hop-by-hop answering, and whether the weakest hop points at errors where no code check exists |
| C1S: the step solver's training seeds | 45 | Exploratory, development only | **Done** (V100 cluster, 1:00–3:15 pm): own loss at k = 1 of 0.0%, 0.2% and 0.6–0.8% for seeds 17, 2 and 3; Section 11.22 | – | Whether the trained solver adds no errors for seeds 2 and 3 too |
| U1: one translator and one step solver across five task families | 46, 47 | Exploratory, development only | **Done** (trained on the A6000 server December 1; evaluated on the V100 cluster December 2): unified vs task-specific translators MathGAP −29.5, CLUTRR +0.9, ProofWriter −2.2, MedCalc −2.0 points; the uncapped MathGAP mixture changes nothing; learned kinship execution −30.7 against code; MuSiQue 34.6% vs frozen 0.8B 20.2% and frozen 4B 46.0%; Sections 11.23–11.24 | – | Whether one small pipeline transfers across task types (Gates 1 and 2) |
| U2: which signal predicts failure | 46, 47 | Exploratory, development only | **Done** (V100 cluster, December 2): two-seed cross-scoring has the higher AUROC at every boundary (MuSiQue reads 0.845 against 0.699–0.703 for the 0.8B verifiers) and the better ranking on CLUTRR, MedCalc and MuSiQue; the verifiers rank better only on MathGAP (AURC 0.192 vs 0.219) and point at errors half as often; Section 11.23 | – | Gate 3 |
| MuSiQue development runs: paragraph retrieval and hop controls | 47 | Exploratory, development only | **Done** (A6000 server and V100 cluster, December 2): all paragraphs 39.4% vs top ten 38.0% (frozen 4B 45.6% on the same GPU); gold decomposition +5.6 points, gold bridge answers +11.8 (56.2%), guaranteed support +1.0 (57.2%); Section 11.23 | – | Why the unified pipeline trails the frozen 4B on MuSiQue |

**How results arrive.** A script on the Mac checks the servers every 5 minutes, fetches each finished run with verification, runs its analysis where one exists and removes the server copy. The analyses write `verify_scaling_a6000.json` (Section 11.1), `verify_hybrid_test4.json` and `verify_cross_test4.json` (Section 11.9), `verify_long_pw.json` and `verify_long_l4.json` (Sections 11.2 and 11.6). SBD's analysis, `verify_sbd.py`, was checked on the A6000 copy of D16-dev (it reproduces 100%, 100% and 98.4%) and writes `verify_sbd.json`. The PW2, PWS and VXE analyses were written after those runs were fetched, and checked on earlier data first: `verify_pw2_a6000.json`, `verify_long_pws.json` (Section 11.2) and `r0_ledger_cross.json` (Section 11.8). F5's analysis was written and checked on test4 before its runs started, and writes `verify_f5_test5.json` (Section 11.10) and, for seeds 2 and 3, `verify_f5_test5_seed2.json` and `verify_f5_test5_seed3.json`.

### 11.13 MedCalc reliability: a pool of samples and abstention (plan Section 38, MA; pre-registered)

Each MedCalc translator (the X2-2 0.8B and 4B) drew 8 samples per calculator parameter besides its greedy answer: 18 candidates per step. Each candidate was scored by its author's probability (L), both translators' probability (Lb), the public DeBERTa model (S), and the share of the pool giving the same value (vote). Dev chose the ranker: **MA\*** = the pool ranked by S×Lb (dev 79.0%), and **General only** = the pool ranked by vote (dev 78.8%). The comparison is with C4, the greedy pair ranked by L (dev 77.9%). MedCalc has no unseen test set; the official test (1,100 items) is the test here, and only the greedy pair had been scored on it before.

| Arm (test, 1,100 items) | Accuracy | AURC | Dev 70% coverage threshold: answered / accuracy | Dev 95% accuracy threshold: answered / accuracy | ECE |
|---|---|---|---|---|---|
| 0.8B alone | 74.5% | 0.076 | 70.2% / 87.3% | 51.5% / 94.9% | 0.187 |
| 4B alone | 77.5% | 0.071 | 72.4% / 87.1% | 54.2% / 95.3% | 0.144 |
| C4 (greedy pair, L) | 78.5% | 0.063 | 69.8% / 89.2% | 50.5% / 97.1% | 0.172 |
| C9 (greedy pair, S×L) | 78.5% | 0.069 | 68.3% / 89.1% | 53.1% / 95.0% | 0.148 |
| Pool, L | 78.6% | 0.063 | 69.8% / 89.2% | 50.5% / 97.1% | 0.171 |
| Pool, Lb | **79.8%** | **0.055** | 72.3% / 90.3% | 54.3% / 96.8% | 0.096 |
| Pool, S×L | 77.1% | 0.074 | 70.4% / 87.9% | 52.2% / 95.1% | 0.114 |
| **MA\*** (pool, S×Lb) | 77.8% | 0.066 | 69.4% / 89.0% | 51.5% / 96.3% | 0.136 |
| **General only** (pool, vote) | 79.4% | 0.065 | 74.9% / 88.6% | 47.4% / 96.9% | **0.027** |
| Pool oracle (a right candidate wherever one exists) | 88.5% | – | – | – | – |

- **HM1 does not hold.** MA\* 77.8% vs C4 78.5%: MA\* alone is right on 47 items, C4 alone on 55 (p = 0.49; Holm 0.98).
- **HM2 does not hold.** MA\*'s AURC is 0.003 higher than C4's (lower 97.5% bound −0.012; one-sided p = 0.77; Holm 0.98).
- **Secondary (McNemar).** General only vs C4: 21 vs 12 items (p = 0.16). MA\* vs General only: 39 vs 56 (p = 0.10). MA\* vs the 4B alone: 73 vs 70 (p = 0.87).
- **Descriptive.** The pool holds a right value for 92% of steps (the greedy pair: 85%), and a right answer for 88.5% of items (the pair: 83.2%), so the pool has room the rankers do not reach. AUROC over all test candidates: Lb 0.878, L 0.852, S 0.722. The public model (S) helps on CLUTRR but not on clinical notes, and it pulled MA\* below the plain both-translator ranking. Vote gives the best-calibrated confidence (ECE 0.027). By category, MA\* is near perfect on dates (100%) and physical measures (99%) and on lab tests 90%, but weak on risk scores (53%), severity scores (53%) and dosage (5%, 40 items); C4 is within a few points on each.
- **Reading.** On MedCalc, sampling widens the pool, but no pre-registered ranker turns it into a significant gain. The best test arm, the pool ranked by Lb (79.8%, AURC 0.055), was not dev's choice (dev 78.5%), so it is a lead for a new test, not a result. Outside model scores, which carry CLUTRR, do not carry over to clinical notes.

Analysis: `experiments/3-translation/analysis/verify_ma.py`; output `verify_ma_test.json`.

### 11.14 A small model solves step by step: what the first B0 runs found (plan Section 39; development only)

B0 is the readiness stage before Section 39's test: on the ladder's dev panels (two-chain MathGAP questions, with each chain's structure supplied), a Qwen3.5 model works out each chain in steps of k = 1, 2 or 4 updates, carrying the value from step to step, and a final merge step does the comparison. The first four of seven runs finished between 1:25 and 7 am on November 30. Numbers are on D16-dev (128 questions).

| Solver | Answers right (k = 1 / 2 / 4) | Steps right (k = 1) | Note |
|---|---|---|---|
| 0.8B frozen, 3 worked examples | 0.8% / 1.6% / 1.6% | 30% (78% locally right, from the value carried in) | follows the format (100% of steps parse) |
| 0.8B LoRA, final weights | 68.8% / 68.0% / 68.0% | 100% | the stop screen picks the final weights (mean 68.2%) |
| 0.8B all weights, update 800 | 21.9% / 22.7% / 22.7% | 85% | far behind LoRA |

- **The gap.** The trained 0.8B answered 43 of 43 positive questions and 42 of 42 zero questions, but only 3 of 43 negative ones. On negative answers it wrote the comparison correctly (`Compare: Ella 64 - Mason 90 = -26 ovens`) and then dropped the sign (`Answer: 26`).
- **The cause.** Every training question from the generator has a positive answer, while the ladder's panels (and the test panels Section 39 will build) are a third each positive, zero and negative. All 1,536 training targets that end in an answer were positive, and so were the frozen arms' worked examples.
- **The fix.** Half the training questions (246 of 512, chosen by hash) now ask the comparison with the two people swapped, so the gold answer is negative. The node examples are unchanged, and the mixture keeps 7,727 examples and 966 updates. The frozen arms' worked examples now show both signs. All of it is still gold data.
- **The fix works (first rerun checkpoint, 7:38 am).** At update 100 of 966, answers right on D16-dev by answer sign:

| Solver, checkpoint | k | Positive | Zero | Negative | All |
|---|---|---|---|---|---|
| 0.8B LoRA, rerun, update 100 | 1 | 43/43 | 41/42 | **40/43** | **96.9%** |
| 0.8B LoRA, rerun, update 100 | 2 | 21/43 | 30/42 | 27/43 | 60.9% |
| 0.8B LoRA, rerun, update 100 | 4 | 19/43 | 21/42 | 17/43 | 44.5% |
| 0.8B LoRA, first round, update 100 | 1 | 43/43 | 42/42 | 0/43 | 66.4% |
| 0.8B LoRA, first round, update 100 | 2 | 22/43 | 32/42 | 0/43 | 42.2% |
| 0.8B LoRA, first round, update 100 | 4 | 17/43 | 25/42 | 0/43 | 32.8% |
| 2B LoRA, first round, final weights | 1 | 43/43 | 42/42 | 7/43 | 71.9% |
| 2B LoRA, first round, final weights | 2 | 43/43 | 42/42 | 7/43 | 71.9% |
| 2B LoRA, first round, final weights | 4 | 39/43 | 36/42 | 6/43 | 63.3% |

  Negative questions are now answered as often as the others. Steps of 2 and 4 updates are weak this early in training in both rounds; the first round's 0.8B reached about 68% at every k by its final weights, capped by the negative questions. The first round's 2B had the same gap. This is one checkpoint of one run, read from the server copy before the run finished; the stop rule uses all checkpoints once the run is fetched.
- **Every checkpoint of the rerun's 0.8B LoRA** (fetched 9:21 am; D16-dev, 128 questions; the structure supplied; question accuracy, with the share of chain nodes right in brackets):

| Update | k = 1 | k = 2 | k = 4 | Mean over k (rule 1) | Negative questions right (k = 1 / 2 / 4) |
|---|---|---|---|---|---|
| 100 | 96.9% (99.6) | 60.9% (88.2) | 44.5% (81.6) | 67.4% | 40 / 27 / 17 of 43 |
| 200 | 99.2% (100) | 96.9% (99.8) | 71.1% (93.5) | 89.1% | 42 / 42 / 28 |
| 300 | 100% (100) | 82.8% (95.6) | 86.7% (95.8) | 89.8% | 43 / 38 / 37 |
| 400 | 100% (100) | 89.8% (97.4) | 83.6% (95.1) | 91.1% | 43 / 40 / 38 |
| 500 | 100% (100) | 99.2% (99.7) | 91.4% (98.2) | 96.9% | 43 / 43 / 42 |
| 600 | 100% (100) | 98.4% (99.6) | 87.5% (96.8) | 95.3% | 43 / 43 / 40 |
| 700 | 100% (100) | 99.2% (99.7) | 94.5% (98.8) | 97.9% | 43 / 43 / 42 |
| **800 (chosen)** | **100% (100)** | **100% (100)** | **98.4% (99.7)** | **99.5%** | 43 / 43 / 42 |
| 900 | 100% (100) | 100% (100) | 98.4% (99.7) | 99.5% | 43 / 43 / 42 |
| final (966) | 100% (100) | 100% (100) | 98.4% (99.7) | 99.5% | 43 / 43 / 43 |
| *First round, final* | *68.8%* | *68.0%* | *68.0%* | *68.2%* | *3 / 3 / 3* |

  Rule 1 picks update 800 (best mean; 900 and the final weights tie, and ties go to the earlier checkpoint). One update per call is solved from update 300 on; two and four updates per call need longer training. Rule 2 (k\*, ties to the larger k) is applied in the dev-full run with every arm; on this screen, k = 1 and k = 2 tie at 100%.
- **A caution for B1.** At its chosen stop the trained 0.8B gets 382 of 384 question-and-k cases right on D16-dev. If the D16-B test panel is as easy, HS1 (trained 0.8B vs the frozen bar) stays informative, but HS2 (0.8B vs 4B, non-inferiority) and especially HS3 (whether checking every step ranks answers better than the final step alone) would have almost no errors to work with. Before Section 39 is frozen, the test design should be reviewed for this: for example longer or harder chains, or the structure not supplied (Stage C1).
- **The rerun's 0.8B trained in full** (all weights, learning rate 1e-5; fetched 11:13 am; D16-dev, question accuracy):

| Update | k = 1 | k = 2 | k = 4 | Mean over k (rule 1) | Negative questions right (k = 1 / 2 / 4) |
|---|---|---|---|---|---|
| 200 | 35.2% | 44.5% | 27.3% | 35.7% | 14 / 17 / 15 of 43 |
| 400 | 46.9% | 42.2% | 39.1% | 42.7% | 20 / 17 / 14 |
| 600 | 49.2% | 50.8% | 51.6% | 50.5% | 27 / 29 / 30 |
| 800 | 53.1% | 56.2% | 57.8% | 55.7% | 24 / 25 / 26 |
| **final (966, chosen)** | **60.2%** | **60.9%** | **62.5%** | **61.2%** | 25 / 24 / 25 |
| *First round, update 800* | *21.9%* | *22.7%* | *22.7%* | | |

  The fix helps here too (from about 22% to 61%), and the signs are now balanced (at k = 1: 23 positive, 29 zero and 25 negative questions right), so the shortfall is no longer the sign. It is arithmetic late in the chain: at k = 1, 97.9% of steps are right given the value carried in, but small slips accumulate, so 77% of chains end on the right amount, and in 41 of the 51 wrong answers the first wrong step is at position 10–16 of 16. Accuracy was still rising at the last checkpoint, so this run is probably undertrained at this learning rate rather than at a ceiling. Trained in full on the same data and schedule, the 0.8B is far behind LoRA (61% against 99.5%); this argues for LoRA in B1 and against fine-tuning the 2B in full (still an open decision).
- **The rerun's 0.8B frozen** (three worked examples showing both signs; done 12:39 pm): 1.6% of D16-dev answers right at k = 1, 2 and 4, and 5.5%, 3.9% and 1.6% on D8-dev. It follows the format, and at k = 1 gets 78% of steps right given the value carried in, but only 8% of chains end on the right amount. Its whole-question arms are no better (direct answer 1.6%, 4-sample vote 1.6%, worked solution 2.3%, program 0.8%, with 30% of programs not running). The frozen bar for B1 will come from the 2B or 4B.
- **The rerun's 2B LoRA** (fetched 3:04 pm; D16-dev, question accuracy):

| Update | k = 1 | k = 2 | k = 4 | Mean over k (rule 1) |
|---|---|---|---|---|
| 100 | 96.1% | 95.3% | 85.9% | 92.4% |
| 200 | 99.2% | 99.2% | 96.1% | 98.2% |
| 300 | 100% | 100% | 90.6% | 96.9% |
| 400 | 100% | 100% | 95.3% | 98.4% |
| 500 | 100% | 100% | 93.0% | 97.7% |
| 600 | 100% | 99.2% | 83.6% | 94.3% |
| 700 | 100% | 99.2% | 99.2% | 99.5% |
| 800 | 100% | 99.2% | 96.9% | 98.7% |
| **900 (chosen)** | **100%** | **100%** | **99.2%** | **99.7%** |
| final (966) | 99.2% | 100% | 99.2% | 99.5% |
| *0.8B LoRA, update 800 (chosen)* | *100%* | *100%* | *98.4%* | *99.5%* |

  Rule 1 picks update 900. The 2B learns faster than the 0.8B (a mean of 92.4% at update 100, against 67.4%), and it answers negative questions from the first checkpoint (39 of 43 at k = 1), but four updates per call swing between checkpoints (83.6–99.2% from update 300 on). At the chosen stops the two sizes cannot be told apart on this panel: 383 of 384 question-and-k cases right for the 2B and 382 for the 0.8B. This is the ceiling problem again, now for HS2 (0.8B against the 4B).
- **The rerun's 2B frozen** (three worked examples showing both signs; done 5:15 pm; question accuracy):

| Arm | D16-dev | D8-dev |
|---|---|---|
| Step by step, k = 1 | **84.4%** | 94.5% |
| Step by step, k = 2 | 2.3% | 14.8% |
| Step by step, k = 4 | 9.4% | 32.0% |
| Worked solution | 4.7% | 14.1% |
| Direct answer | 2.3% | 6.2% |
| Vote of 4 samples | 2.3% | 6.2% |
| Program | 0.8% | 0.0% |

  Frozen, the 2B solves one update per call well (the frozen 0.8B got 1.6%), but collapses when asked for two or four at once and on every whole-question arm. At k = 1 its misses are mostly negative answers: 43 of 43 positive, 41 of 42 zero, 24 of 43 negative, the same sign weakness the trained models had before the training fix. The 4B frozen did not beat it (below), so under dev rule 3 the frozen bar for B1 is the 2B at k = 1, 84.4% on D16-dev, and HS1 (trained 0.8B vs the frozen bar) is a real comparison rather than a formality.
- **The rerun's 4B LoRA** (fetched 8:48 pm; D16-dev, question accuracy):

| Update | k = 1 | k = 2 | k = 4 | Mean over k (rule 1) |
|---|---|---|---|---|
| 100 | 100% | 100% | 86.7% | 95.6% |
| 200 | 100% | 100% | 93.8% | 97.9% |
| 300 | 100% | 99.2% | 97.7% | 99.0% |
| 400 | 100% | 100% | 95.3% | 98.4% |
| 500 | 100% | 100% | 94.5% | 98.2% |
| 600 | 100% | 99.2% | 96.9% | 98.7% |
| 700 | 100% | 100% | 97.7% | 99.2% |
| **800 (chosen)** | **100%** | **100%** | **99.2%** | **99.7%** |
| 900 | 100% | 100% | 98.4% | 99.5% |
| final (966) | 100% | 100% | 99.2% | 99.7% |

  Rule 1 picks update 800 (it ties the final weights; ties go to the earlier checkpoint). The 4B solves one and two updates per call from the first checkpoint, and answers every negative question at k = 1 and 2 from update 100. At the chosen stops the three sizes are indistinguishable on this panel (382, 383 and 383 of 384 question-and-k cases right for the 0.8B, 2B and 4B), so HS2 (0.8B against the 4B) needs harder panels.
- **The rerun's 4B frozen** (three worked examples showing both signs; fetched 1:00 am on December 1; question accuracy):

| Arm | D16-dev | D8-dev | 2B frozen, D16-dev |
|---|---|---|---|
| Step by step, k = 1 | 8.6% | 25.8% | 84.4% |
| Step by step, k = 2 | **70.3%** | **85.9%** | 2.3% |
| Step by step, k = 4 | 46.1% | 78.1% | 9.4% |
| Worked solution | 22.7% | 48.4% | 4.7% |
| Direct answer | 0.8% | 6.2% | 2.3% |
| Vote of 4 samples | 3.1% | 14.1% | 2.3% |
| Program | 1.6% | 0.8% | 0.8% |

  The 4B is the opposite of the 2B: weak at one update per call, best at two. The k = 1 failure is a format slip, not arithmetic. In 105 of its 117 wrong D16-dev answers, the first wrong step computes the new amount correctly (`S1: Sophia = John 4 + 51 = 55`) and then writes the `Value:` line for the person carried in (`Value: John = 51`), so the chain stops moving. At k = 2 and 4 this slip almost never happens (1 answer each), and the misses are wrong values (19 and 51) or a wrong merge (18 and 17). Dev rule 3 takes the frozen arm with the highest D16-dev accuracy, so F\* is the 2B at k = 1 (84.4%) over the 4B at k = 2 (70.3%). A code check would catch the 4B's slip (the step's own line disagrees with its `Value:` line), so a frozen 4B read leniently, or given a check, could score higher; under the frozen rule it is reported as run. The frozen 4B costs about twice the 2B's time per question (17.4 s against 7.7 s at k = 1 on D16-dev).
- **SBD: a difficulty probe on the V100 cluster (done; fetched 12:53 pm–1:09 pm; exploratory, development only).** Because the trained 0.8B leaves almost no errors on D16-dev, four one-hour jobs tested the same weights (the rerun's LoRA at update 800) on harder dev panels before B1's panels are designed. Each used one V100. The probe was written into plan Section 39 at 10:25 am, before any of its data existed, and has no test or decision rule. Question accuracy:

| Panel (questions) | What it changes | k = 1 | k = 2 | k = 4 |
|---|---|---|---|---|
| D16-dev (128) | nothing (reproduction) | 100% | 99.2% | 97.7% |
| D16n-dev (64) | names not seen in training | 100% | 100% | 98.4% |
| D32-dev (64) | 32 updates per chain | 100% | 100% | 93.8% |
| U16a-dev (64) | unequal chains, 4 + 12 updates | 100% | 98.4% | 96.9% |
| U16b-dev (64) | unequal chains, 2 + 14 updates | 100% | 100% | 98.4% |

  On D16-dev the V100 cluster gives the A6000's answer on 100%, 99.2% and 99.2% of questions at k = 1, 2 and 4 (the V100s compute in float32, as they cannot run bfloat16). Twice the chain length, unequal chains and new names leave the trained 0.8B at 93.8–100%: every miss is at k = 2 or 4, and at k = 1 it makes no error at all. Harder panels of this kind will not leave HS2 and HS3 enough errors. The one panel with several errors, D32-dev at k = 4 (4 of 64 wrong), was also run with every step signal (`sbd-signals-1`). Ranking error (AURC; lower is better, and a random ranking scores the error rate, 0.062) is 0.088 for the final step alone, 0.055 for the weakest step's probability (P), 0.057 for a second sample (A), 0.012 for the model's own review (R) and 0.002 for the code checks (C). Four errors are too few to read much into.
- **SBD2: do the step checks rank answers where errors exist? (V100 cluster, run from about 2:27 to 3:04 pm; exploratory, development only).** SBD left too few errors, so SBD2 (written into plan Section 39 at 12:55 pm, before its data) ran the same signals on solvers that do err on D16-dev: the rerun's 0.8B LoRA at updates 100 and 300, and its full fine-tune (final weights). Each answer is ranked by its weakest step under each signal. The table gives AURC (the mean error rate over all coverage levels; lower is better); a random ranking scores the error rate, shown as "Random".

| Solver, k | Accuracy | Random | Final step only | P | A | R | C | P×C |
|---|---|---|---|---|---|---|---|---|
| Update 100, k = 1 | 96.1% | 0.039 | 0.034 | 0.014 | – | – | 0.001 | 0.002 |
| Update 100, k = 2 | 60.9% | 0.391 | 0.352 | 0.205 | 0.208 | 0.426 | 0.098 | 0.094 |
| Update 100, k = 4 | 46.1% | 0.539 | 0.566 | 0.415 | 0.424 | 0.574 | 0.200 | 0.195 |
| Update 300, k = 2 | 83.6% | 0.164 | 0.206 | 0.046 | 0.044 | 0.168 | 0.017 | 0.018 |
| Update 300, k = 4 | 87.5% | 0.125 | 0.159 | 0.028 | 0.028 | 0.106 | 0.009 | 0.009 |
| Full fine-tune, k = 1 | 60.2% | 0.398 | 0.480 | 0.195 | 0.187 | 0.404 | 0.099 | 0.100 |
| Full fine-tune, k = 2 | 61.7% | 0.383 | 0.466 | 0.214 | 0.202 | 0.378 | 0.097 | 0.094 |
| Full fine-tune, k = 4 | 62.5% | 0.375 | 0.457 | 0.220 | 0.209 | 0.371 | 0.090 | 0.089 |

  A and R were not run at k = 1 for update 100; update 300 answers every question at k = 1, so it has nothing to rank there.
  - **Checking every step ranks answers better than the final step alone.** With P the AURC is 27–82% lower than final-only in all eight rows, and with C 65–97% lower.
  - **The final step alone is worse than random in six of eight rows** (and on D32-dev in SBD). It is the merge step, which sees only the two carried amounts, so its confidence says how sure the model is of one subtraction, not whether the chains were right. HS3's comparator is weak by construction, which the B1 review should note.
  - **A second sample adds nothing over P.** A and P are within 0.012 of each other in every row, and A costs a second generation per step.
  - **The model's own review (R) is near random** on D16-dev: within 0.035 of the error rate in every row, and worse than random in four. On D32-dev it was second-best, but on four errors.
  - **The code check (C) is best, and adding P to it changes little** (P×C within 0.005 of C). C exists only because each step here is arithmetic that code can recompute; where code cannot check a step, P is the signal to use.
  - **Reproduction.** The V100 cluster gives the A6000's answer on 93.0–100% of questions (lowest at update 100, k = 4, where the solver is least sure), and the A6000 stop screens of the same weights give close AURCs (update 100, k = 2: P 0.202 and C 0.098 on the A6000, against 0.205 and 0.098 here).
  - **Pointing (computed December 1 from the same outputs; `pointing_sbd.py` → `pointing_sbd.json`).** Among wrong answers, the step with the lowest P is a step that is wrong given the value carried in for 48–89% of them (0.8B; 68–81% for the 2B at k = 4), against 5–18% by chance. The code check flags a wrong step in every wrong answer, and the first step it flags is always a wrong one, because it recomputes each step's arithmetic.
  - **Reading.** Development panels and deliberately weak solvers only, so this is not a claim. It suggests that dev rule 4 will pick P over A and R, that HS3 would likely hold wherever there are errors, and that B1's problem is producing errors, not detecting them. It does not show higher accuracy: ranking decides which answers to keep, and turning a flag into a better answer needs another step (for example re-solving the flagged step), which no study has tested yet.
- **SBD3: the trained 2B on the same probes (V100 cluster, fetched 6:32–6:58 pm; exploratory, development only; written into plan Section 39 at 4:24 pm, before its data).**
  - *Part A, the chosen 2B (update 900) on SBD's panels*, question accuracy at k = 1 / 2 / 4, with the 0.8B's SBD numbers in brackets:

| Panel | 2B | 0.8B (SBD) |
|---|---|---|
| D16-dev | 100 / 100 / 98.4 | (100 / 99.2 / 97.7) |
| D16n-dev, new names | 100 / 100 / 98.4 | (100 / 100 / 98.4) |
| D32-dev, 32 updates | 100 / 98.4 / 96.9 | (100 / 100 / 93.8) |
| U16a-dev, 4 + 12 | 100 / 100 / 96.9 | (100 / 98.4 / 96.9) |
| U16b-dev, 2 + 14 | 100 / 100 / 100 | (100 / 100 / 98.4) |

  The 2B is also at the ceiling, so panels of this kind cannot separate the sizes (HS2). On D16-dev the V100 cluster gives the A6000's answers on 100%, 100% and 99.2% of questions.
  - *Part C, earlier 2B checkpoints with every signal* (D16-dev; AURC, lower is better; Random is the error rate):

| Solver, k | Accuracy | Random | Final step only | P | A | R | C | P×C |
|---|---|---|---|---|---|---|---|---|
| Update 100, k = 1 | 96.1% | 0.039 | 0.025 | 0.005 | – | – | 0.001 | 0.001 |
| Update 100, k = 2 | 95.3% | 0.047 | 0.039 | 0.010 | 0.011 | 0.063 | 0.002 | 0.001 |
| Update 100, k = 4 | 85.2% | 0.148 | 0.202 | 0.088 | 0.077 | 0.128 | 0.014 | 0.013 |
| Update 600, k = 4 | 82.8% | 0.172 | 0.258 | 0.123 | 0.123 | 0.117 | 0.018 | 0.017 |

  SBD2's pattern holds for the 2B. Path-minimum P cuts final-only AURC by 52–80%; the code check is best; A adds nothing over P; final-only is worse than random wherever errors are plentiful. One difference: the 2B's own review (R) is better than random at k = 4 (0.128 against 0.148, and 0.117 against 0.172, where it matches P), whereas the 0.8B's was near random. R is still never the best signal: its AURC is 6 to 30 times C's, so the decision to leave it out of the design stands.
- **Cost per question** (D16-dev, A6000 server, GPU-seconds per question inside batches of 16):
  - trained 0.8B, 2B and 4B at one update per call: 2.0, 2.2 and 3.3 s (33 calls, about 960 output tokens), all at 100%;
  - frozen 2B answering the whole question: 3.7 s, at 2.3%;
  - frozen 2B and 4B step by step: 7.7 and 17.4 s. These are not comparable with the trained runs, because the frozen runs also made a second sample and a self-review call at every step, and their prompts carry worked examples.
- **What reran.** All seven B0 runs (0.8B, 2B and 4B, each trained with LoRA and frozen, plus the 0.8B trained in full) restarted at 7 am on the A6000 server's first GPU, one after another, and all seven are done (the last fetched at 1:00 am on December 1; the stop screens are in `experiments/4-step-solving/results/sb_stop.json`). The first runs are kept as the record of the gap and feed no decision; the 2B LoRA run of the first round finished just after the halt and is kept for the same reason.
- **Already clear.** Trained step by step with LoRA, the 0.8B, 2B and 4B get essentially every chain step right on 16-update chains and stay there on 32-update, unequal and new-name chains (SBD, SBD3), so panels of this kind cannot separate the sizes and leave the step checks almost nothing to rank. Where errors do exist, the weakest step's probability ranks them far better than the final step alone (SBD2, SBD3). The frozen bar is no longer near zero: the frozen 2B answers 84.4% at one update per call and is F\* under dev rule 3 (the frozen 4B's best is 70.3%, at two updates per call), so B1's trained-vs-frozen test (HS1) has a real opponent.

### 11.15 Design reading: model, code or both for each part, and the smallest neural setup so far (November 30, 2026)

The framework: translate a long-chain problem into structured steps; build a graph of the steps and the values they pass on; solve each child problem; check each step and component; merge; and gate the answer (flag or drop it when confidence is low), pointing at the node or edge that caused it. This section is a recommendation drawn from the results above, not a tested design.

| Part | Choice | Why, and the evidence |
|---|---|---|
| 1. Translate the text into structured steps | **Model**, with rules first where the text is regular | Code cannot read free text: MedCalc's clinical notes have no rule translator. Where text follows patterns, rules first with the neural pipeline as fallback beat the neural pipeline alone on unseen CLUTRR stories (94.4–95.5% vs 87.6–92.6%; Sections 11.9, 11.10), and the rules are about 99.6% right when they answer. |
| 2. Build the graph | **Code** | Once the facts are structured, the graph follows mechanically (shared people or quantities are the edges). A model would only add errors. Deciding that two names are the same person belongs to translation. On MathGAP's loosely worded passages, code checks catch every structural error of the built graph (98 of 98), but almost none of the value errors, which are flipped comparison directions (Section 11.17). |
| 3. Solve each child problem | **Both** | Code executes formal steps (arithmetic, kinship composition) exactly. Steps with no formal operation (clinical judgement) need a model. A trained small model also solves formal steps reliably and gives each step a confidence: B0's trained 0.8B answers 100% at k = 1, the frozen 0.8B about 1% (Section 11.14). |
| 4. Check each step and component | **Both** | Code checks consistency (arithmetic, units, types, allowed values) and separates wrong steps best: on the frozen 0.8B's D16-dev steps, AUROC 0.91 for the code check, 0.93 combined with the model's probability, 0.78 for the probability alone. Only a model can judge whether a fact is supported by the text (both translators' probability, sample agreement, an inference model). Neither kind suffices alone: on CLUTRR the general signals alone fall 11–12 points short, 5–6 with both translators' probability (Section 11.8); on MedCalc the public inference model did not help and both translators' probability was the best signal (AUROC 0.878; Section 11.13). On the built graph's comparison sentences, the other translators' probability finds flipped directions with AUROC 0.95–0.99 (Section 11.17). |
| 5. Merge the child results | **Code** | A formal operation over checked values. The trained model's merge was about 98% right (Section 11.14's k = 1 breakdown at update 100), so code removes a 2% error source at no cost. A model only if the combining rule is not formal. |
| 6. Gate the answer | **Code**, over model and code scores | A fixed, auditable rule: the weakest step's score against a threshold set on dev. The scores going in are mostly from models. Dev thresholds held on fresh stories (fresh set 5: 93% answered at 94.7% with the full pipeline; Section 11.10). |
| 7. Point at the cause in the graph | **Both** | A failing code check names its node exactly. Otherwise the least confident step points at the error: CLUTRR 61–64% of wrong answers against 15–16% by chance (Section 11.7 and plan Section 37's exploratory runs); MedCalc 61% against 33% (an exploratory figure whose source table could not be re-located on December 2; treat it as unverified). Spreading blame along the graph is code; the repair is a model (re-sampling the flagged step fixed 50–55% of wrong answers on CLUTRR). |

**In short.** Only a model can read free text, judge whether a fact is supported by the text, and solve steps with no formal operation. Only code should build the graph, merge and apply the gating rule. Solving, checking and blame work best with both. In a production system every formal step would go to code; our study deliberately has a model solve, because the question is whether a small model can, and its bar is a frozen model given the same structure (plan Section 39), not code.

**The smallest neural setup that has given reliable results so far** ("reliable": near 95% accuracy on the answers kept, at a share answered that dev predicts):

| Neural part | Smallest that worked | Not enough |
|---|---|---|
| Translation | A **0.8B with LoRA**, trained to its full schedule: ProofWriter 95.6% alone; CLUTRR within a few points of the 4B | A frozen model (frozen 4B step by step: CLUTRR 40.8%, ProofWriter 68.9%). Stopping early (the CLUTRR 4B at 250 of 660 updates lost 6–16 points; Section 11.6) |
| Step solving | A **0.8B with LoRA**, about 800 updates on about 7,700 gold examples from 512 parents: D16-dev 100% at k = 1 and 98.4% at k = 4, structure supplied | Frozen 0.8B with worked examples (about 1%); all weights at our settings (22%); training data missing one answer type (capped at 68%) |
| Confidence for checking | A **second opinion**: a code check where one exists; otherwise **both translators' probability** (0.8B and 4B scoring each other), the best general signal on all three tasks. On CLUTRR fresh set 5 it raises the share answered at about 95% from about 20% (L, 93.8%) to about 60% (Lb, 94.7%) | The author's probability alone. An outside inference model helped CLUTRR but not MedCalc |
| Gating | A **dev set of a few hundred items** to fix thresholds; they held on fresh data | – |

**Not needed for the minimum.** Sampling (8 vs 4 samples gained 0.9 points on CLUTRR, hurt on ProofWriter, and gave no significant gain on MedCalc); a 4B as the main model (about 1–3 points on harder text: MedCalc 77.5% vs 74.5%, ProofWriter 96.9–98.9% vs 95.6–96.3%; its main value so far is as the second opinion); an outside inference model (task-dependent).

**The minimal recipe.** A 0.8B translator with LoRA (rules first where the text is regular); a 0.8B step solver with LoRA, trained on gold data covering every answer type the test can contain; a second scorer (code checks, otherwise a second translator); and the weakest step's confidence against a dev-fixed threshold.

**Not yet known.** (1) Solving was shown with the structure supplied. On MathGAP's dev panels, building the graph from translations (C1-dev, Section 11.18) costs only what the translation gets wrong: the trained solver adds no errors at one update per call; untested on other tasks. (2) Free text caps accuracy: MedCalc's best is about 78–80% at full coverage, about 97% only on about half the items. (3) CLUTRR and ProofWriter are generated text; MedCalc is the only real-world task. (4) The step solver's test (B1) has not run, and D16-dev is now too easy to show whether step checks tell when to stop (Section 11.14). (5) Repairing a flagged graph edge raised the 2B and 4B translators' graphs but lowered the 0.8B's (Section 11.17), so repair is not yet part of the recipe; flagging is.

### 11.16 R1 and R2 on fresh set 6: answers with a checked derivation, and sampling only where unsure (plan Section 37, pre-registered)

*Results November 30, 2026, 12:02 pm PST.* Fresh set 6 (1,800 new CLUTRR stories, built like test2–test5 and checked against every earlier set) was first read by a model after Section 37 was frozen. Translators: the X2-2 0.8B and the full-schedule 4B (seed 17), as in Section 11.10. Every answer is computed by code from the chosen translations, so it comes with the sentences it was derived from (its *path*); each sentence has a score.

**Tests** (one-sided bootstrap lower bounds, 10,000 replicates, 97.5% within each pair of tests):

| Test | Pre-registered bar | Result on test6 | Holds |
|---|---|---|---|
| HR1: N8u's least confident path sentence is a wrong translation, among wrong answers | at least 30 points above chance | 60% against 14% by chance: +45 points (lower bound +37) | **yes** |
| HR2: fixing only that sentence makes N8u's answer right | at least 35% of wrong answers | 55% (77 of 141; lower bound 46%) | **yes** |
| HR3: the cascade against N16u, full coverage | difference above −0.5 points, at most 50% of the generations | 92.6% vs 92.7%: −0.1 (lower bound −0.28; McNemar 0 vs 2, p = 0.5), 23% of the generations | **yes** |
| HR4: the same with rules first for both | as HR3 | 94.9% vs 95.1%: −0.1 (lower bound −0.28), 26% of the generations | **yes** |

The expectations stated before the data were met: HR1 and HR2 held with lower bounds close to the exploratory ones (37 points and 46%, against 39–40 and 43–47%), HR4 held, and HR3, uncertain beforehand (test3 would have failed it), held.

**Every arm** (accuracy at full coverage; AURC; coverage and accuracy at the threshold chosen on dev for 95% accuracy; translator generations per story):

| Arm | Accuracy | AURC | At the dev 95% threshold | Generations | Rules first: accuracy | Rules first: at the dev 95% threshold | Rules first: generations |
|---|---:|---:|---|---:|---:|---|---:|
| C10 (greedy pair) | 86.7% | 0.044 | 56% at 95.5% | 17.0 | 93.2% | 98.5% at 94.3% | 3.2 |
| N4u | 92.1% | 0.029 | 90% at 95.4% | 85.0 | 94.7% | 99.4% at 95.0% | 15.8 |
| N8u | 92.2% | 0.031 | 94% at 94.5% | 152.9 | 94.9% | 99.6% at 95.0% | 28.4 |
| N16u | 92.7% | 0.030 | 96% at 94.2% | 288.8 | 95.1% | 100% at 95.1% | 53.6 |
| **Cascade** | **92.6%** | 0.031 | 95% at 94.2% | **67.8** | **94.9%** | 99.8% at 95.0% | **13.9** |
| General only, Lb (descriptive) | 87.1% | 0.043 | 63% at 95.6% | 288.8 | 93.1% | 96.7% at 95.2% | 53.6 |

The rules answer 85.3% of stories and are right on 99.9% of those. The cascade settles 81% of sentences with the greedy pair and sends 19% to the full pool of 16 samples per translator.

**R1's other readouts (descriptive, N8u unless noted).**
- **Faithfulness by intervention.** Replacing a path sentence with a candidate that has different relations changes the answer in 48% of cases (often the new relation composes to the same answer); replacing a sentence off the path never changes it (23 of 23).
- **Explanations of right answers.** In 93% of right answers every path sentence is a right translation; path precision and recall against the gold translations' path are both 99.6–99.7%.
- **Calibration of the chosen sentences** (expected calibration error): the 0.8B's own probability L 0.004, both translators' Lb 0.018, the entailment score S 0.052, V3 0.076. V3 ranks sentences best but its values are not probabilities.
- **The path minimum ranks answers as well as the minimum over all sentences** (the same coverage and accuracy at both thresholds, to within 0.1 point), and no wrong answer that passed a threshold had a below-threshold sentence off its path.
- The same readouts hold for N4u, N16u and the cascade: pointing 56–60% (chance 14–15%), one-fix repair 52–55%.

**Reading.**
- **The pipeline can show its work and say where it is likely wrong.** On unseen stories, the least confident sentence of a wrong answer's derivation is the mistranslated one 4 times more often than chance, and correcting that one sentence repairs more than half of the wrong answers. This is what a person checking the output would need.
- **Sampling only where unsure costs almost nothing.** The cascade matches sampling everywhere 16 times (0 vs 2 stories differ in the full pool's favour) with under a quarter of the translator generations. Rules first, then the cascade, answers 94.9% of stories at about 14 generations per story, a quarter of rules first with N16u (53.6) and half of rules first with N8u (28.4).
- **What is still open.** Confident errors: about 94 of N8u's 141 wrong answers pass the dev 95% threshold, so pointing only helps once a wrong answer is caught. The comparison with the frozen 4B's chain-of-thought explanations (readouts 1–2) was not run. The choice of operating point (32.9.1) stays open.

Source: [`verify_r12.py`](../experiments/3-translation/analysis/verify_r12.py) → `verify_r12_test6.json`.

### 11.17 The graph built from translated facts, and its review (plan Section 40; G0 and G1; exploratory, development only)

So far the step solver has been given each problem's true structure. In the full system, code builds that structure, the graph, from the translator's facts: people and quantities are the nodes, and each stated comparison is an edge with a signed difference. The graph is also meant to be the final verification layer and the explanation layer. G0 and G1 measure whether the built graph is right, and which of its errors a review catches. Here the review is neuro-symbolic: code checks plus model probabilities, never a model reviewing its own work. Both were written into the plan before their data (Section 40 at 4:32 pm and Section 40.1 at 4:58 pm on November 30). The panels are MathGAP passages from Part 2's T1a sweep: D8, D16 and D32 chains, in template wording (F0) and two looser wordings (F1, F2), dev only. Code: [`experiments/5-graph-construction/`](../experiments/5-graph-construction/README.md).

**G0: code builds the graph and checks it (CPU, 4:34 pm).** The code checks are K1 (every line parses), K2 (names and numbers occur in the text), K3 (both queried people are reachable from an anchor) and K4 (the question's unit forms exactly two anchored paths). On template wording the built graph is exact for 959 of 960 passages. On F1 and F2 together (640 passages per translator size):

| Translator | Exact (flagged) | Wrong off the answer's path | Wrong value (flagged) | Wrong structure (flagged) |
|---|---|---|---|---|
| 0.8B | 485 (1) | 0 | 112 (1) | 43 (43) |
| 2B | 336 (0) | 1 | 270 (1) | 33 (33) |
| 4B | 284 (0) | 1 (1) | 333 (8) | 22 (22) |

Code catches every structural error (98 of 98) with 1 false alarm in 1,105 exact graphs, but only 10 of 715 value errors. The value errors are nearly all one comparison's direction flipped by wordings such as "X would need N more to match Y". Gold graphs fail no check.

**G1: the neural half of the review (V100 cluster, ten jobs, fetched 7:45–10:09 pm).** For each comparison sentence of the F1 and F2 panels, the candidates are the three translators' translations plus one copy per comparison line with that line's direction flipped by code (40,335 texts). Four frozen scorers give each candidate its mean token log-probability: the trained T1a translators at 0.8B, 2B and 4B, and the untuned 4B with T1a's eight worked examples (ICL). Nothing is trained. Signals for each sentence of a translator's graph:
- P\_own, P\_other, P\_icl: the probability of the translation under its own translator, the other two translators (mean), or the ICL 4B.
- M\_own, M\_other, M\_icl, M\_min: the margin of the translation over its best direction flip under the same scorers, and the smallest of the three.
- Agree: whether the translators agree on the sentence.

A passage is ranked by its weakest sentence on the answer's path. Repair rules flip a line when (r1) the ICL 4B prefers the flip, (r2) both other trained translators prefer it, or (r3) at least 3 of the 4 scorers prefer it. Every candidate was scored (no missing scores).

| Translator (graphs right) | Best signal, AUROC on wrong sentences | Ranking error (AURC), best vs random | Points at the wrong sentence (chance) | r1 | r2 | r3 |
|---|---|---|---|---|---|---|
| 0.8B (75.5%) | P\_own 0.948; P\_other 0.949 | 0.065 (P\_own, after the code checks) vs 0.245 | 74% with P\_own, 50% with P\_other (5%) | 48.9% | 62.8% | 72.8% |
| 2B (52.8%) | P\_other 0.979 | 0.192 (P\_other, after the code checks) vs 0.472 | 78% with P\_other (5%) | 45.9% | **60.5%** | 58.9% |
| 4B (45.0%) | P\_other 0.993 | 0.220 (M\_other, after the code checks) vs 0.550 | 90% with P\_other, 93% with M\_other (6%) | 49.2% | **63.0%** | 60.9% |

The repair columns give the share of graphs right after the rule (before: 75.5%, 52.8% and 45.0%). Under r2, 63 of the 2B's graphs are repaired and 14 damaged; 127 of the 4B's are repaired and 12 damaged. For the 0.8B, r2 repairs 13 and damages 94.

- **Neural review finds the value errors code misses.** Every signal separates wrong comparison sentences from right ones far better than chance (AUROC 0.78–0.99), and the best one points at the actual wrong sentence in 74–93% of wrong graphs, against 5–6% by chance.
- **A second opinion is the dependable signal.** The other translators' probability (P\_other, M\_other) is the best signal for the 2B and 4B and close to the best for the 0.8B. A translator's own probability is mixed: the best for the 0.8B, the weakest for the 4B (AUROC 0.777). The untuned 4B with worked examples is weaker than the other trained translators at every size.
- **Code checks and neural signals are complementary.** Adding the code checks lowers every signal's ranking error (for example the 0.8B's M\_own from 0.099 to 0.071), because they remove the structural errors that the probabilities score less sharply.
- **Repair helps only when the reviewers translate better than the translator under review.** It raises the 2B by 7.7 points and the 4B by 18.0 (r2), but every rule lowers the 0.8B, the best translator, because the weaker models "correct" its right sentences. Repair by the ICL 4B alone (r1) hurts at every size.
- **The best graph is still the 0.8B's.** The 4B with repair (63.0%) stays below the 0.8B without it (75.5%). The practical design is therefore the 0.8B translator with neural review used to rank and flag graphs, not to rewrite them; repair needs a reviewer stronger than the translator.
- **Reading.** Development panels, loosely worded passages from one generator, and rules chosen with the results in view, so none of this is a claim. It supports starting C1 with code building the graph, code checks for structure, and other translators' probabilities for each edge's direction.

Source: [`graph_g0.py`](../experiments/5-graph-construction/analysis/graph_g0.py) → `graph_g0.json`; [`graph_g1.py`](../experiments/5-graph-construction/analysis/graph_g1.py) → `graph_g1.json` (runs `runs/v100/g1-*`).

### 11.18 C1-dev: the step solver on graphs built from translated facts (plan Section 41; exploratory, development only)

Sections 11.14 and 11.17 measured the step solver with the structure supplied, and the graph built from translations, separately. C1-dev joins them: text, then the translator's facts, then code finds each queried person's chain in those facts, then the trained step solver works the chain, then the merge step compares. Design written into the plan at 1:20 am on December 1, before any data. All runs finished between 4:53 and 8:57 am (A6000 server, both GPUs; two checks on the V100 cluster).

**Inputs.** The nine dev panels of Part 2 (D8, D16 and D32 × F0, F1 and F2; 960 passages). Each passage becomes one canonical line per fact in the question's unit, from one of four sources: the gold facts (the control), or the greedy translations of the trained T1a translators at 0.8B, 2B and 4B. Where code finds no chain in the facts, the answer is missing and counts as wrong. "Code on the built graph" is code's answer from the same translations (Part 2's T0), the upper bound for a perfect solver.

**Accuracy at one update per call (k = 1), all 960 passages:**

| Solver | Gold facts | 0.8B translator | 2B translator | 4B translator |
|---|---|---|---|---|
| Trained 0.8B (LoRA, update 800) | 100% | 83.8% | 69.2% | 63.6% |
| Trained 2B (LoRA, update 900) | 100% | 83.8% | – | – |
| Frozen 2B with worked examples (F\*, the bar) | 87.8% | 74.1% | – | – |
| Code on the built graph | 100% | 83.6% | 68.4% | 63.3% |

On F0 (template wording) every source gives 99–100%. On the loosely worded F1 and F2 panels (640 passages), the 0.8B translator's graphs give 75.6% with the trained 0.8B solver; the 2B's 53.9% and the 4B's 45.5%.

- **The trained solvers add no errors of their own at k = 1.** On the 0.8B translator's graphs, the trained 0.8B is never wrong where code is right (0 of 960 passages); its 2 wrong answers on graphs that are right along the path are wrong for code too. The trained 2B matches it. Every remaining error is the graph's: 45 passages where code finds no chain and 109 with a wrong value on the path (the flipped comparisons of G0). The solver occasionally lands on the right answer where code's own solve of the same translation does not (0.1–1.2% of passages, where the chain finder and code's solver treat a malformed graph differently).
- **Larger steps cost accuracy on these passages, even with gold facts.** The trained 0.8B on gold facts: 100%, 99.5% and 92.9% at k = 1, 2 and 4; the trained 2B 100%, 99.9% and 97.4%. On the ladder's D16-dev the 0.8B had 98.4% at k = 4. These passages differ from training (other names and units, chains in a different sentence order), and four updates per call is where that shows.
- **The frozen bar falls further than the trained solvers.** The frozen 2B at k = 1 gets 87.8% on gold facts (79.7–92.2% by panel; 84.4% on the ladder's D16-dev) and 74.1% on the 0.8B translator's graphs. It is wrong on a right graph in 9.9% of passages, where the trained solvers are wrong in 0%. The trained-vs-frozen gap (HS1's question) holds when the graph comes from translation: about 12 points on gold facts, 10 on translated ones.
- **Solver size does not matter here (V100 check).** On three D16 panels, the trained 0.8B and 4B solvers give 75.8% and 75.4% on the 0.8B translator's graphs at k = 1, and 68.4% against 75.0% at k = 4. The V100 cluster gives the A6000's answers on 99.2–100% at k = 1, 96.9–99.2% at k = 2 and 99.2–100% at k = 4.

**Ranking and pointing on F1 and F2** (the 0.8B translator's graphs, trained 0.8B solver, k = 1; AURC, lower is better; random = error rate 0.244):

| Signal | AURC |
|---|---|
| Final step alone | 0.188 |
| Weakest step's probability (P) | 0.115 |
| P with the step code check (C) | 0.114 |
| Weakest on-path sentence, other translators' probability (P\_other) | 0.102 |
| P × P\_other | **0.093** |

- **Graph signals and step signals add up.** Each alone more than halves the random ranking error; their product is the best ranking for both trained solvers at k = 1 and 2 on the 0.8B translator's graphs (0.092–0.098). At k = 4, where the solver makes errors of its own, the code check is as good or better (0.135 against 0.139 for the 0.8B). For the 2B and 4B translators, whose graphs are more often wrong, P\_other alone is close to the best (0.19 and 0.23, against 0.31 and 0.44 for P).
- **The step check cannot see translation errors.** C recomputes each step against the statements it was given; a flipped statement gives a consistent step, so C adds almost nothing to P here (0.114 against 0.115), where on solver errors it was the best signal (Section 11.14). Catching translation errors needs the translation review.
- **Pointing.** Among wrong answers with a wrong sentence on the path, the weakest on-path sentence under P\_other is a wrong one in 47–51% (0.8B translator, across solvers), 77% (2B) and 89% (4B), against 5–6% by chance; the same as on the graphs alone (Section 11.17).
- **For the frozen 2B**, whose errors are partly its own, C helps again (0.162 against P 0.184 on F1 and F2).

**Reading.** Development panels only. With one update per call, a trained small solver turns a built graph into the answer as reliably as code does, so the end-to-end loss is the translation's, and the translation review (P\_other) is what ranks and points at it. The frozen comparison model is weaker on these passages than on the ladder panel. B1 could be built on translated graphs, which leave errors at every solver size; its HS3 question (do step checks beat the final step) then needs a graph signal next to P, because C sees only the solver's errors.

Source: [`verify_c1.py`](../experiments/6-solve-built-graphs/analysis/verify_c1.py) → `verify_c1.json` (runs `runs/a6000/c1-*`, `runs/v100/c1v-*`).

### 11.19 TR1: re-translating the sentences the translators disagree on (plan Section 42; exploratory, development only)

C1-dev left the translation as the only source of end-to-end error. TR1 tried CLUTRR's remedy on MathGAP:
- **Flag** the sentences whose greedy translations differ among the three trained translators (0.8B, 2B, 4B), or whose 0.8B translation fails a code check. 843 of 22,763 sentences on the F1 and F2 dev panels; they include 140 of the 0.8B's 199 wrong sentences.
- **Sample** 8 translations of each flagged sentence from the 0.8B.
- **Choose** one candidate by translator probabilities or a vote.
- **Rebuild** the graph and solve it with the trained 0.8B at k = 1.

Ran on the A6000 server's second GPU, 9:30–11:45 am on December 1.

| How the flagged sentence is chosen | Accuracy, code (solver) | Repaired / damaged | Sentences changed |
|---|---|---|---|
| No re-translation (baseline) | 75.5% | – | – |
| The 0.8B's own probability | **76.6%** (76.7%) | 7 / 0 | 11 |
| Vote over all candidates | 75.9% (76.1%) | 6 / 3 | 13 |
| Mean probability of the three translators, greedy candidates only | 60.0% (60.5%) | 23 / 122 | 328 |
| The same, all candidates | 60.0% (60.5%) | 23 / 122 | 329 |
| Mean probability of the 2B and 4B | 50.3% (50.8%) | 22 / 183 | 505 |

- **Weaker reviewers overrule a better author.** Whenever the 2B and 4B take part in the choice, they replace right 0.8B translations with their own wrong ones, as in G1 (Section 11.17). Only the 0.8B's own probability is safe, and it gains 1.1 points.
- **The 0.8B's errors are confident.** Its 8 samples almost never differ from its greedy translation, so the candidates add almost nothing over the three greedy translations.
- **Decision.** Under B1's adoption rule (plan Section 43, fixed before TR1's results: at least +2 points and at most half as many passages damaged as repaired), no re-translation is adopted. B1 runs without repair, and its HB5 is not tested.
- **Reading.** Flipped comparisons on held-out wordings cannot be repaired by the same small translators. That needs a stronger reviewer, or training data that covers such wordings. The review's job stays flagging and ranking (C1-dev: AURC 0.093 against 0.244 at random).

Source: [`verify_tr.py`](../experiments/7-retranslation/analysis/verify_tr.py) → `verify_tr.json` (run `runs/a6000/tr1-dev-1`).

### 11.20 D0: frozen models on MuSiQue, and the designs of B1 and C1S (plan Sections 43–45; December 1, 2026)

**B1 (pre-registered, running).** This is the step solver's test redesigned for the full pipeline, frozen at 9:40 am with its analysis script fixed by SHA-256.
- **Panels:** 768 fresh MathGAP passages (D16 and D32 cases rendered in the F1 and F2 wordings), excluding every case used before.
- **Pipeline:** translator facts, then a code-built graph, then the step solver at k = 1.
- **Tests:**
  - HB1: trained 0.8B against the frozen 2B;
  - HB2: 0.8B non-inferior to the 4B solver;
  - HB3: weakest step × weakest sentence against the final step;
  - HB4: pointing.
- **Where it runs:** all on the A6000 server's second GPU (moved there from the V100 queue before any output). Translation started at 11:55 am; review and solve follow automatically.

**C1S (exploratory, queued on the V100 cluster).** It retrains the 0.8B step solver with seeds 2 and 3 (update 800) and runs all three seeds on C1-dev's graphs and the ladder's D16-dev. This checks whether "the trained solver adds no errors" holds beyond seed 17.

**D0: frozen models on MuSiQue (plan Section 44; exploratory; all three sizes done by 1:52 pm).** MuSiQue-Ans (Trivedi et al., TACL 2022; CC BY 4.0) has multi-hop questions over 20 Wikipedia paragraphs. Each hop is a reading step no code can execute, and each question comes with a gold decomposition: for example "Who is the spouse of the Green performer?" becomes "Green >> performer", then "#1 >> spouse". 500 dev questions (259 two-hop, 158 three-hop, 83 four-hop). Three ways to answer, all with frozen models:
- **Directly:** the paragraphs and the question, one call, short answer.
- **Reason first:** the same single call, told to think step by step before the answer. The model has to find and track the hops itself.
- **Hop by hop:** one call per hop of the gold decomposition. Code puts each answer into the next hop's question ("What is the spouse of Steve Hillage?"); the last hop's answer is the answer, and each hop gets its own probability.

| Frozen model | Directly | Reason first | Hop by hop (gold decomposition) |
|---|---|---|---|
| 0.8B | 16.4% | 20.2% | **24.6%** |
| 2B | 28.2% | **36.4%** | **36.4%** |
| 4B | 34.0% | **46.0%** | 40.2% |

Exact match; F1 follows the same pattern (0.8B 0.243 / 0.260 / 0.330; 2B 0.377 / 0.418 / 0.454; 4B 0.457 / 0.538 / 0.521).
- **A supplied structure helps most at small size.** It gives +8.2, +8.2 and +6.2 points over answering directly. Against reasoning first, it helps the 0.8B (+4.4 points), ties for the 2B, and loses for the 4B (−5.8). The 4B can track the hops in its own text, and in one pass it can recover from a wrong intermediate answer, which hop by hop cannot.
- **The weakest hop barely points at the wrong one.** Among wrong answers with a wrong hop, it is a wrong one in 85%, 88% and 89% of cases (0.8B, 2B, 4B), against chance of 75%, 68% and 68%: most hops of a wrong answer are wrong. Ranking answers by the weakest hop is better than random at every size (AURC 0.625, 0.450 and 0.386, against 0.748, 0.608 and 0.558).
- **The bar for D1.** A trained 0.8B pipeline that writes its own decomposition must beat the frozen 4B's 46.0%.

Sources: [`verify_d0.py`](../experiments/9-musique/analysis/verify_d0.py) → `verify_d0.json`; plan Sections 43–45.

### 11.21 B1 on translated graphs: all four tests hold (plan Section 43; pre-registered; fresh panels)

**Setup.** The design was frozen at 9:40 am on December 1, with the analysis script, the re-translation code and the fresh data fixed by SHA-256 before any run.
- **Panels:** 768 fresh MathGAP passages (D16 and D32 cases, each in the F1 and F2 wordings), excluding every case used before.
- **Pipeline:**
  - the trained 0.8B translator writes facts;
  - code builds the graph (no repair: TR1 did not meet the adoption rule);
  - the step solver works each chain one update per call;
  - the step solver also does the final merge of the two chain answers (a model call, as in B0; U3 merges in code).
- **Where it ran:** the A6000 server's second GPU, from 11:55 am to 3:49 pm.

| Test | Pre-registered bar | Result | Holds |
|---|---|---|---|
| HB1: trained 0.8B solver vs the frozen 2B (F\*) | McNemar, Holm | 69.8% vs 61.8% (+7.9 points; 62 passages only the trained solver gets right, 1 only the frozen); p = 3e-17 | **yes** |
| HB2: trained 0.8B vs trained 4B solver, non-inferiority | lower bound above −2 points | 69.8% vs 69.7% (+0.1; lower bound 0.0) | **yes** |
| HB3: ranking by weakest step × weakest sentence vs the final step | upper bound of the AURC difference below 0 | AURC 0.141 vs 0.251 (random 0.302; upper bound −0.073) | **yes** |
| HB4: the weakest on-path sentence is a wrong one | at least 25 points above chance (lower bound) | 40.5% vs 3.4% by chance (+37.1; lower bound +30.5; 200 wrong answers) | **yes** |

HB5 (repair) was not tested, as the plan required.

**Caveat on the units.** The 768 passages are 384 problems, each rendered in the F1 and F2 wordings. The frozen analysis treats them as independent passages, so its p-values and bounds are somewhat too narrow. Every test except HB2 clears its bar by a wide margin, but HB2's lower bound (0.0 against −2) should be read with this in mind. U3 resamples whole problems (plan Section 47).

**Descriptive.**
- **The solver adds no errors.** Code solving the same built graphs gets 69.5%. Of the trained 0.8B's 232 wrong answers, 69 have no chain in the graph and 163 are wrong for code too; none is the solver's own. As in C1-dev, the loss is the translation's.
- **By panel** (trained 0.8B / frozen 2B / trained 4B): D16-F1 83.6 / 75.4 / 83.6%; D16-F2 67.6 / 57.4 / 67.6%; D32-F1 73.4 / 66.4 / 72.7%; D32-F2 43.0 / 39.1 / 43.0%. The loosest wording on the longest chains is where translation fails most.
- **Keeping the most confident answers.** At 50% coverage, ranking by P × P\_other keeps answers that are 85.4% right; by the final step, 77.1%. The 4B solver ranks about as well (AURC 0.147); the frozen 2B is worse (0.236).

**Reading.** This is the first confirmatory test of the full translate–graph–solve–check pipeline on unseen passages. A trained 0.8B step solver beats the best frozen model given the same structure, and is as good as a trained 4B. Ranking by the weakest step together with the weakest translated sentence lowers the ranking error from 0.251 (final step) to 0.141 (random: 0.302). The weakest sentence points at a mistranslated one in 40% of wrong answers, about 12 times chance. What remains is the translation itself: 30% of these passages are wrong, all because the graph is wrong, and repair by the same small translators does not work (TR1).

Source: [`verify_b1.py`](../experiments/8-b1-translated/analysis/verify_b1.py) (frozen) → `verify_b1.json` (runs `runs/a6000/b1-*`).

### 11.22 C1S: the solver's result holds for other training seeds (plan Section 45; exploratory, development only)

The trained 0.8B step solver was retrained with seeds 2 and 3 (B0's recipe, update 800), and all three seeds ran on one GPU type (V100 cluster, 1:00–3:15 pm). The panels were C1-dev's F1 and F2 graphs (640 passages) and the ladder's D16-dev.

| Seed | Gold facts, k = 1 / 2 | 0.8B translator's graphs, k = 1 / 2 (code: 75.5%) | Own loss at k = 1 | Ladder D16-dev, k = 1 / 2 |
|---|---|---|---|---|
| 17 | 100% / 99.4% | 75.6% / 75.2% | 0.0% | 100% / 99.2% |
| 2 | 99.8% / 98.9% | 75.6% / 74.8% | 0.2% | 99.2% / 99.2% |
| 3 | 99.2% / 99.2% | 75.2% / 75.6% | 0.6–0.8% | 99.2% / 99.2% |

At one update per call, every seed adds at most 0.8% errors of its own, so B1's result does not rest on one lucky seed. On the translated graphs the seeds give the same answer on 95% of passages; of the 29 and 35 passages where seeds 2 and 3 differ from seed 17, 28 and 31 have a graph that code also answers wrongly, so the seeds differ mainly in which wrong answer they give.

Source: [`verify_c1s.py`](../experiments/6-solve-built-graphs/analysis/verify_c1s.py) → `verify_c1s.json` (run `runs/v100/c1s-seeds-1`).

### 11.23 U1 development results and the two checks before U3 (December 2, 2026)

These comparisons use the same development inputs and V100 inference protocol. The full-epoch seed-17 translator and solver are the `u1-tr-final` pair. Macro development selection chose translator checkpoint 3,000 and solver checkpoint 1,000. The U2 reviewers score predictions from those selected checkpoints.

**MathGAP.** The single-task 0.8B translator with code execution reached 84.3% on 960 items. With the same execution approach, the full-epoch U1 translator reached 46.7% (−37.6 percentage points, paired 95% CI [−40.3, −34.9]). Checkpoint 3,000 reached 54.8% (−29.5 points, CI [−32.3, −26.8]). All three reached 100% on F0. On F1/F2 the single-task translator reached 84.7%/68.1%, the full-epoch U1 translator reached 22.2%/17.8%, and checkpoint 3,000 reached 36.9%/27.5%. The transfer loss is concentrated in the looser wordings.

**Kinship.** With translator checkpoint 3,000 held fixed, code composition reached 67.3% and the selected learned composer reached 36.7% on 900 items. The gain was 30.7 points (paired 95% CI [27.6, 33.7]). Both arms used the code-built reasoning path. The single-task translator with code reached 66.4%. U1 should retain code composition for kinship.

**MuSiQue.** The full-epoch U1 pair reached 38.8% exact match and 46.2% token F1 on 500 questions. Frozen 0.8B reached 16.4% EM with direct answering and 20.2% with CoT. The paired gain over same-size CoT was 18.6 points (95% CI [13.8, 23.4]). Frozen 4B CoT reached 46.0% EM and 53.8% F1, leaving U1 7.2 points behind in EM (paired 95% CI [−12.0, −2.2] for U1 minus frozen 4B). Matching 46.0% takes 36 net additional correct answers on this panel. Exceeding it takes 37. The gain over frozen 0.8B is for the full supervised pipeline. It combines task training, question decomposition and filtered hop reading.

#### MuSiQue Gate 2 error attribution

The replay partitions the 306 final-answer misses by the first issue visible in the saved trace. Five had invalid decompositions. In 248 the next predicted hop could not be aligned to the annotated template under conservative positional matching. Two reached an aligned hop that did not run. Among the first wrong answers on aligned hops, the annotated supporting paragraph had been retrieved in 44 cases and was absent in seven. The 248 unaligned cases include both wrong decompositions and legitimate rephrasings. In a single-reviewer sample of 24, 14 had a clear semantic or dependency error, five were plausible paraphrases and five were ambiguous. The sample takes the lowest SHA-256 hashes of `u1-hop-semantic-review|` followed by the case ID. In one clear case, the prediction used the county as the city whose council term was requested.

Replaying the top-10 word-overlap filter with annotated hop questions and gold prior answers retrieved the annotated paragraph for 799 of 842 hops (94.9%). It retrieved every annotated support in 265 of 306 missed cases (86.6%). In the actual traces, among aligned hops with correct answers to their bridge dependencies and the annotated support available, 87 of 148 reached 0.8 token F1 against the annotated answer (58.8%). This puts decomposition and answer extraction ahead of retrieval depth as candidates for a controlled test of final-answer accuracy. [Trace replay and per-case labels](../experiments/10-unified/results/u1-hops-misses.json)

#### MathGAP intervention

The intervention restores all 814 MathGAP translation examples excluded by the 8,000 cap. The seed-17 translator still trains for one epoch with the same LoRA settings, moving from 34,503 to 35,317 examples and from 4,313 to 4,415 scheduled optimizer updates. The other task rows are identical. Both full-epoch translators ran on the A6000 server with one fixed solver and identical dev cases. This compares the practical full-epoch recipes, including the extra updates. [Run spec](../experiments/10-unified/specs/u1-mathgap-uncapped.json)

Both arms answered 449 of 960 MathGAP cases correctly (46.8%). The paired change was 0.0 points (95% CI [−0.8, +0.8]), with nine gains and nine losses. F1 gained three answers and F2 lost three. Kinship gained 7.3 points in this run (paired 95% CI [4.9, 9.9]), a single-seed cross-task effect. The cap change did not address the MathGAP transfer loss. The completed V100 U1 comparison reinforces the translator bottleneck. With the selected translator fixed, code, the unified solver, and the task-specific B0 solver reached 54.8%, 55.3%, and 55.2%, respectively. [Paired intervention results](../runs/a6000/u1-mathgap-uncapped-1/out/comparison.json) · [Selected U1 comparison](../runs/v100/u1-v100-eval-1/out/u1-evaluation.json)

#### U2 verifier comparison and mining audit

Two-seed cross-scoring is the primary U2 comparator. It takes the geometric mean of the two adapters' token-normalized scores for each generated candidate. Each trained verifier scores that same candidate using its normalized Yes/No choice. The readout compares AURC, assessed coverage and error at group-disjoint dev-calibrated thresholds, and per-boundary AUROC on the same labelled events. It reports the labelled event counts and scoring cost for each method. MuSiQue hop labels cover aligned cases, and formal steps executed entirely in code have no learned execution score. Both arms finished in V100 cluster job `56192735`. [Cross-scoring readout](../experiments/10-unified/results/u2-cross-comparison.json)

The mining replay recovered all 66 translation negatives out of 2,500 scanned rows and six execution negatives out of 2,000. Every generation ended normally. MathGAP translation matched the gold text on 499 of 500 rows, and formal execution matched it on all 1,500 scanned rows with gold child premises. The hop translation rule checked syntax and admitted zero negatives despite 443 nonexact outputs. The hop execution rule accepted any normalized answer span in the prompt for purposes of mining. It left 91 outputs below 0.8 token F1 against the extracted gold value unlabelled. V-real replaced 72 of 4,500 pairs (1.6%), including 43 MedCalc translation pairs. V-synth trained on the A6000 server and V-real trained on the V100 cluster. U2 can compare the two trained reviewers individually with cross-scoring. Their direct contrast is a small, domain-skewed substitution with a training-platform difference. [Mining replay and verifier mixture counts](../experiments/10-unified/results/u2-mining-audit.json)

**U2 dev assessment.** Cross-scoring had higher AUROC at every boundary with both correct and incorrect matched labels. On 137 aligned MuSiQue reads (46 errors), AUROC was 0.845 for cross-scoring, 0.699 for V-synth and 0.703 for V-real. At the 10% dev-calibrated error threshold those methods answered 0, 1 and 0 of the 200 assessed MuSiQue questions. For formal-neural ProofWriter, V-synth assigned higher median confidence to the 16 failed rule steps than to the 1,190 successful ones. The failed steps all had an empty parsed value, and the resulting V-synth AUROC was 0.001.

Both verifiers reduced hybrid case-level AURC on MathGAP. Lower values indicate better risk–coverage rankings.

| Task | Assessment N | Cross-scoring | V-synth | V-real |
|---|---:|---:|---:|---:|
| MathGAP | 384 | 0.2186 | 0.1918 | 0.1927 |
| CLUTRR | 360 | 0.0890 | 0.1241 | 0.1214 |
| ProofWriter | 1,612 | 0.0125 | 0.0125 | 0.0125 |
| MedCalc | 219 | 0.0771 | 0.0999 | 0.0911 |
| MuSiQue | 200 | 0.4559 | 0.4958 | 0.5151 |

On MathGAP, the 10% dev-calibrated threshold gave V-synth 39.3% coverage and 6.6% observed error, against cross-scoring's 41.9% coverage and 11.2% error. Cross-scoring was better at pointing to labelled errors (42.9% versus 21.1%, on 147 eligible misses). It requested twice as many scoring calls. With longer prompts, V-synth had a higher measured batch-time share on MathGAP (2.04 versus 1.85 seconds per assessed example). V-real showed no consistent gain over V-synth.

#### MuSiQue retrieval and hop controls

The selected U1 pair reached 34.6% EM, compared with 38.8% for the earlier full-epoch pair and 46.0% for frozen 4B CoT on V100. The next two experiments use the same 500 development questions. The A6000 server run compares top-10 retrieval and all available paragraphs with the original full-epoch adapters. It includes a same-GPU frozen 4B CoT arm. Readouts are paired EM, token F1, AURC, coverage and observed error at dev-calibrated thresholds, and inference cost. This tests whether the plan’s fallback to all paragraphs improves final answers with predicted decompositions. [Retrieval spec](../experiments/10-unified/specs/u1-musique-retrieval-dev.json)

With predicted decompositions on the A6000 server, all paragraphs reached 39.4% EM versus 38.0% for the top ten (difference +1.4 points, paired 95% CI [−1.0, +4.0]). Frozen 4B CoT on the same GPU reached 45.6%. Giving the hop reader all paragraphs increased input tokens per item by 86% and run wall time by 35%. [Retrieval results](../runs/a6000/u1-musique-retrieval-dev-1/out/comparison.json)

On the V100 cluster, the original full-epoch solver with gold decomposition and generated bridges reached 44.4% EM with the top ten and 44.2% with all paragraphs. Compared with the archived 38.8% predicted-decomposition run on the same V100 protocol and cases, the annotated questions raised EM by 5.6 points (paired 95% CI [2.2, 9.4]). Supplying gold bridge answers raised the top-ten result by another 11.8 points to 56.2% (paired 95% CI [9.0, 15.0]). That intervention also increased annotated support recall from 91.5% to 96.0%. Guaranteeing access to the support with gold bridges added 1.0 point to 57.2% final-hop EM, and 889 of 1,324 individual reads met the 0.8 token-F1 criterion (67.1%). These oracle controls quantify the effect of bridge quality and the remaining reading errors. [Attribution results](../runs/v100/u1-musique-hop-controls-dev-1/out/controls/comparison.json)

### 11.24 U1 across all five task families: summary (plan Sections 46–47; development only)

This section puts all five tasks of the matched V100 comparison in one place; Section 11.23 has the detail on MathGAP, kinship and MuSiQue (including MuSiQue's error attribution), the mining audit and the scheduled MuSiQue runs.

**U0, one format for every task (CPU, December 1).**
- Every task's gold data was converted to one line format: quantity, kinship, property, rule, hop, parameter and none lines, each tied to its source sentence.
- One graph builder and one code executor (`src/slm_decomposition/unified.py`) reproduce every gold dev answer: MathGAP 960, CLUTRR 900, ProofWriter 4,004 questions, MuSiQue 500 (with the gold hop answers) and MedCalc 548, **6,912 items in all** (`experiments/10-unified/results/u0.json`).
- Formal steps are recomputed by code: arithmetic, the kinship composition table, rule chaining and the calculators. Reading hops are the only model-only steps.

**What ran.**
- **Training.** One 0.8B LoRA translator (34,503 gold examples) and one 0.8B LoRA step solver (28,603), trained on a mixture of MathGAP, CLUTRR, ProofWriter, MuSiQue and MedCalc (A6000 server, December 1).
- **Checkpoint choice (plan Section 47).** By macro dev accuracy: translator checkpoint 3,000 (macro 65.4%; the final weights 63.9%), then solver checkpoint 1,000 (58.7%).
- **The matched comparison (`u1-v100-eval-1`, V100 cluster).** It scores, on the same dev panels:
  - the unified models with code for the formal steps (hybrid);
  - the same models with learned execution of the formal steps (neural);
  - B0's MathGAP solver;
  - the four task-specific translators;
  - frozen MuSiQue controls.

  Sizes: MathGAP 960 passages in three wordings (320 problems), CLUTRR 900, ProofWriter 4,004 questions, MedCalc 548, MuSiQue 500. Intervals are bootstraps over problem groups.

**Translation transfer** (hybrid execution, so every formal step is code):

| Task | Unified 0.8B | Task-specific 0.8B | Difference (95% CI) |
|---|---|---|---|
| MathGAP | 54.8% | 84.3% | **−29.5** (−32.3 to −26.8) |
| CLUTRR | 67.3% | 66.4% | +0.9 (−1.8 to +3.6) |
| ProofWriter | 96.6% | 98.8% | −2.2 (−3.4 to −1.0) |
| MedCalc | 71.4% | 73.4% | −2.0 (−5.1 to +1.1) |

- **CLUTRR and MedCalc transfer; ProofWriter loses a little; MathGAP fails badly** (Gate 1 of the team's plan).
- **The MathGAP loss is one wording.** On template wording (F0) the unified translator is right on all 320 passages. On the held-out loose wordings (F1, F2) it falls to 5–48% by panel, against 55–91% for the task-specific translator. Sentence by sentence, it flips the direction of "X would need N more to match Y" 797 times, against 129 for the task-specific translator. That wording is held out of every training set. The task-specific translator partly generalized to it; the five-task mixture lost that.
- **Not the per-task cap (`u1-mathgap-uncapped-1`, A6000).** Restoring the 814 MathGAP examples that the 8,000 cap left out, with execution held fixed, changed nothing: 46.8% against 46.8% (final weights; −0.8 to +0.8). The loss is interference between tasks, not too little MathGAP data. The same retraining moved CLUTRR by +7.3 points (4.9 to 9.9), so retraining the unified translator also varies noticeably between runs on the other tasks.

**Learned against code execution of formal steps** (same graphs, unified solver):

| Formal step | Code (hybrid) | Learned (neural) | Difference |
|---|---|---|---|
| MathGAP arithmetic update | 54.8% | 55.3% | −0.5 (−1.4 to +0.2) |
| ProofWriter rule application | 96.6% | 95.5% | +1.1 (+0.5 to +1.9) |
| CLUTRR relation composition | 67.3% | 36.7% | **+30.7** (+27.6 to +33.7) |

The unified solver does MathGAP arithmetic as well as B0's dedicated solver (55.2%; difference −0.4, −1.1 to +0.3), so it lost nothing there. But it cannot compose kinship relations reliably. That backs the hybrid design: code for formal steps, the model for steps code cannot express.

**MuSiQue, where no code can execute the hops** (exact match; the selected solver checkpoint):

| System | Exact match | Unified hybrid minus it |
|---|---|---|
| Unified 0.8B: own decomposition, 10 code-filtered paragraphs per hop | 34.6% | – |
| Frozen 0.8B, direct | 16.4% | +18.2 (+13.4 to +22.8) |
| Frozen 0.8B, reasoning first | 20.2% | +14.4 (+9.8 to +18.8) |
| Frozen 4B, reasoning first | 46.0% | −11.4 (−16.0 to −6.8) |

The trained 0.8B pipeline beats the same-size frozen model by 14–18 points, on a task code cannot solve, but stays 11 points below the frozen 4B (Gate 2 not met). The final solver weights gave 37.0% in the checkpoint sweep.

**Confidence and pointing (unified hybrid).** Ranking answers by the pipeline's own token probabilities, against the final step's probability (AURC; lower is better):
- **MathGAP:** 0.183 against 0.369. The weakest element is the wrong one in 56% of wrong answers with a labelled error, against 6% by chance.
- **MedCalc:** 0.088 against 0.156; pointing 64% against 36%.
- **MuSiQue:** 0.477 against 0.427, so own probability ranks worse than the final step. Reading hops remain the weak point for confidence.

**U2 reviewers.** The U2 reviewers are trained:
- **A second-seed translator and solver**, for two-seed cross-scoring.
- **A synthetic-only 0.8B verifier.** Its training loss reached 0.0, so the code-made corruptions were easy to separate; the earlier ProofWriter verifier with that profile scored 0.998 on synthetic errors and 0.823 on real ones.
- **A count-matched real-error verifier.** Mining found only 72 clear real errors (66 translation, 6 execution) in 4,500 held-out items, so about 1% of its 9,000 pairs are real.

U2's comparison of signals finished on December 2; its results are in Section 11.23 (two-seed cross-scoring beats both 0.8B verifiers almost everywhere).

**Reading.** One shared format and one 0.8B translator carry four of five task families to within about 2 points of their own translators. MathGAP shows that a held-out wording can be lost to cross-task interference, and that adding data does not recover it. Code must execute the formal steps, at least kinship composition. On reading-based multi-hop questions, the trained 0.8B pipeline clearly beats a frozen model of its size, but not yet a frozen 4B.

Sources: `runs/v100/u1-v100-eval-1/out/u1-evaluation.json`, `runs/a6000/u1-mathgap-uncapped-1/out/comparison.json`, `runs/v100/u1-sweep-*` (checkpoint selection), `runs/a6000/u2-*` and `runs/v100/u2-real-train-1` (U2 training).

## Appendix: the status note this report carried until December 2, 2026

Kept verbatim; every result it lists is reported in the sections it names.

*Status on December 2, 2026, 4:10 pm PST for the translation phase (Section 11; what is running now is in Section 11.12). The ladder sections are as of November 25, 2026, 21:30. Phases P1–P5 are complete. Section 7 reports the P5 confirmation: Holm-corrected tests for seeds 17, 2 and 3 on D8 and D16, and seed 17 on the descriptive D32, U16a and U16b panels. Two related bugs in how chunk traces are read were found and fixed on November 25 (Section 7.7). They handicapped the feedback merger in L1, L1p and Flat, and affect how H3b, H5 and H6 should be read. The frozen results are reported as run. Exploratory re-runs with the fixes (L1 and L1m on D8; L1, L1p and Flat on D16) are complete and reported next to the frozen results (Section 7.7). Every other ladder number comes from **development panels**. These panels were used to choose settings, so they are not confirmatory evidence. Panels have 64–128 questions, so one question is worth 0.8–1.6 points. Section 11 (added November 28) reports two later translation-phase studies: more samples for the V3 verifier on CLUTRR (V6), and the same recipe on a second task, ProofWriter. Section 11.1 adds a second, clearer test of 8 against 4 samples on CLUTRR's released test, and a third on the release's generalisation stories (A6000 server), where 16 samples beat 4. Section 11.7 describes where the 0.8B translator's errors fall on both tasks, and how often the pipeline's least confident sentence points at the error. Section 11.8 measures what each signal of the score is worth. Section 11.9 reports two pre-registered tests on fresh stories: rules first with a neural fallback (94.4%, against 87.6% for the neural pipeline alone), and ranking with both translators' probability. Section 11.2 adds the ProofWriter translators trained longer (the 4B rises from 94.8% to 96.9% and leads on three training seeds) and the pipeline with that 4B, where only both translators' probability adds anything. Section 11.6 shows that V3's and V4's CLUTRR gains hold for translators trained with two more seeds, and that the CLUTRR 4B trained on its full schedule lifts N4 to 91.9–93.3% on test3. Section 11.8 adds both-translator rows to the ledger: they halve the General-only gap. Section 11.10 tests the full-schedule CLUTRR 4B on a fifth fresh set with three training seeds: it lifts the neural pipeline on every seed, by 2.5–5.4 points to 92.1–92.6%, and the rules-first hybrid only slightly (+0.4 to +0.9 points, significant for two seeds of three; 94.8–95.5%). Section 11.12 lists the studies of November 28–30. Section 11.13 reports MedCalc reliability (MA, pre-registered): neither test holds. Section 11.14 reports what the first step-solving readiness runs (B0) found: a gap in the training data, the fix, and the rerun's trained 0.8B, which reaches 100%, 100% and 98.4% on dev at steps of 1, 2 and 4 updates, the rerun's 0.8B trained in full (60–62%), the rerun's 2B LoRA (100%, 100% and 99.2% at its chosen stop), the rerun's 2B frozen (84.4% at one update per call, the frozen bar under the dev rule), the rerun's 4B LoRA (100%, 100% and 99.2%) and 4B frozen (8.6% at one update per call, through a format slip, and 70.3% at two), and three probes on the V100 cluster: SBD (harder panels of the same kind leave the trained 0.8B near the ceiling) SBD2 (where solvers do make errors, the weakest step's probability ranks answers far better than the final step alone), and SBD3 (the same probes with the trained 2B: also at the ceiling, and the same ranking pattern). Section 11.15 reads the evidence so far as a design: which parts of a translate–graph–solve–check–merge–gate framework need a model, which need code, and the smallest neural setup that has given reliable results. Section 11.16 reports R1 and R2 on fresh set 6 (pre-registered): all four tests hold. Sections 11.23–11.24 report U1: one unified 0.8B translator matches the task-specific translators on CLUTRR and MedCalc, loses 2 points on ProofWriter and 29.5 on MathGAP (a held-out wording lost to cross-task interference, not to the data cap), code must execute kinship steps, and on MuSiQue the trained 0.8B pipeline beats a frozen 0.8B by 14–18 points but trails a frozen 4B by 11. Section 11.21 reports B1 on translated graphs (pre-registered, 768 fresh passages): all four tests hold. The trained 0.8B step solver beats the frozen 2B (69.8% vs 61.8%) and matches the trained 4B (69.7%); ranking by weakest step × weakest sentence beats the final step (AURC 0.141 vs 0.251); the weakest sentence points at a mistranslated one in 40.5% of wrong answers (3.4% by chance). Section 11.20 reports D0 on MuSiQue and Section 11.22 the seed check. Section 11.18 reports C1-dev: on graphs built from translations, the trained step solver adds no errors at one update per call (83.8% against code's 83.6% on the same graphs), the frozen 2B falls to 74.1%, and ranking by the weakest step and weakest sentence together gives the lowest ranking error. Section 11.17 reports G0 and G1: the graph built from translated facts, and its neuro-symbolic review (code checks catch every structural error; other translators' probabilities find the flipped comparisons, and repair helps the 2B and 4B translators but not the 0.8B).*
