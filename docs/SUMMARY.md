# Small models for long reasoning chains: summary (December 2, 2026, 8:45 pm)

## Goal
A small model (0.8B–4B) that handles long chains of reasoning reliably: it **translates** the problem into structured steps, **solves** the child problems, and every answer carries a confidence. Low-confidence answers are flagged or dropped, and the system points at the step that caused them. Reliability (accuracy on the answers kept) is the headline, not raw accuracy.

## Approach
| Part | Done by | Why |
|---|---|---|
| Translate text → typed facts | Trained model; rules first where the text is regular | Only a model reads free text |
| Build the graph of steps | Code | Follows mechanically from the facts |
| Solve child problems | Both | Code for formal steps; a trained small model where steps aren't formal (and in our study, to test it) |
| Check each step | Both | Code checks consistency; models judge whether the text supports a fact |
| Merge, gate | Code, over model scores | Exact and auditable; thresholds fixed on dev data |
| Point at the cause | Both | Failing check or least-confident step; re-sample it |

The solver's bar is a frozen model given the same structure, not code. Tests are pre-registered before their data exist, and test sets are fresh.

## Results
- **Translation works with small trained models.** ProofWriter: 0.8B 95.6%, 4B 96.9–98.9%. A frozen 4B reasoning step by step gets only 40.8% (CLUTRR) and 68.9% (ProofWriter).
- **Choosing among sampled translations** adds 5–7 points on CLUTRR over the two translators' first attempts (four test sets, three training seeds). The neural pipeline reaches 92.1–92.6% on unseen stories.
- **Rules first, neural fallback is best on CLUTRR:** 94.4–95.5% on unseen stories. The rules are 99.6% right when they answer.
- **Reliability:** a threshold fixed on dev answered 93% of unseen stories at 94.7% accuracy. Two translators scoring each other is the best signal that needs no outside model; it halves the gap left by the general signals alone (11–12 points → 5–6).
- **Pointing at errors and sampling only where unsure (pre-registered, unseen fresh set 6; all four tests hold):** the least confident sentence on the answer's path is the wrong one in 60% of wrong answers (14% by chance), and fixing it repairs 55%. Sampling only uncertain sentences matches sampling every sentence 16 times (92.6% vs 92.7%) at 23% of the cost; with rules first, 94.9% at about 14 generations per story.
- **Medical calculations (MedCalc, real clinical notes):** 74.5–78.5% at full coverage, about 97% on about half the items. Sampling more candidates gave no significant gain; neither pre-registered test held.
- **Step solving (B0, dev only, structure supplied):** on 16-update chains, a 0.8B with LoRA answers **100%** one update per call and **98.4%** four at a time. The 2B and 4B with LoRA are equally near the ceiling (100%, 100%, 99.2%); so are the 0.8B and 2B on 32-update, unequal and new-name chains (93.8–100%). Frozen, the 0.8B gets about 1%, the 2B 84.4% one update per call (the bar for the step solver's test), and the 4B at best 70.3% (two updates per call; at one it slips on the output format). A training-data gap (no negative answers, which capped accuracy at 68%) was found and fixed.
- **Checking each step (dev only, exploratory):** on solvers that do make errors, ranking answers by their least confident step cuts the ranking error of the final step alone by 27–82%; a code check of each step does better still. A second sample adds nothing. The model reviewing its own step is near random for the 0.8B and never the best signal for the 2B, so it is not used as a check.
- **Building and checking the graph (dev only, exploratory):** code builds the graph from translated facts, and its checks catch every structural error (98 of 98). Value errors (a comparison's direction flipped) need models: the other translators' probability finds them (AUROC 0.95–0.99) and points at the wrong sentence in 50–90% of wrong graphs. Repairing by their vote raises the 2B's and 4B's graphs by 8 and 18 points, but lowers the 0.8B's, which are already the best (75.5%).
- **End to end on MathGAP (C1-dev, dev only):** with the graph built from the 0.8B translator's facts instead of supplied, the trained step solver (0.8B or 2B) answers 83.8% one update per call, the same as code solving that graph (83.6%), so it adds no errors; everything lost is the translation's. The frozen 2B gets 74.1%. Ranking answers by the weakest step and the weakest sentence together gives the lowest ranking error (0.093 against 0.244 at random on loose wording).
- **Repairing translations (TR1, dev only):** re-translating the sentences the translators disagree on gains at most 1.1 points; when the 2B and 4B help choose, they overrule the better 0.8B and accuracy falls to 50–60%. So the review flags and ranks but does not rewrite.
- **The step solver's test, end to end on fresh passages (B1, pre-registered; all four tests hold):** with graphs built from the 0.8B translator, the trained 0.8B solver answers 69.8%, against 61.8% for the best frozen model given the same graphs and 69.7% for a trained 4B. Ranking by the weakest step and weakest sentence beats the final step (AURC 0.141 vs 0.251), and the weakest sentence is the mistranslated one in 40.5% of wrong answers (3.4% by chance). The solver adds no errors (confirmed on two more training seeds); all the loss is translation.
- **A task code can't solve (MuSiQue, D0 pilot, dev):** frozen models answer multi-hop reading questions at 16–34% directly and 20–46% after reasoning; following the gold decomposition hop by hop helps the 0.8B most (24.6%). A trained 0.8B pipeline must beat the frozen 4B's 46%.
- **One small pipeline across five task families (U1, dev):** one 0.8B translator matches each task's own translator on CLUTRR and MedCalc and is 2 points short on ProofWriter, but loses 29.5 points on MathGAP, where it flips a held-out wording that the task-specific translator partly handled (interference between tasks; adding the missing data does not fix it). Code must run formal steps: the 0.8B composes kinship relations badly (−31 points). On MuSiQue the trained 0.8B pipeline answers 34.6%, against 20.2% for a frozen 0.8B and 46.0% for a frozen 4B.

## Smallest neural setup that has worked
A 0.8B translator with LoRA; a 0.8B step solver with LoRA, trained on correct data covering every answer type; a second scorer (code checks, or a second translator); a threshold fixed on dev. Frozen models aren't enough. Sampling, a 4B main model and outside inference models are optional.

## Running and next
- **Nothing is running.** U2 and the two MuSiQue controls finished on December 2.
- **U2:** two-seed cross-scoring beats both 0.8B verifiers at every boundary, so a second small model scoring the first is the check to keep.
- **MuSiQue:** the gap to the frozen 4B is mostly decomposition and errors carried between hops. Gold decompositions add 5.6 points and gold bridge answers another 11.8, while all paragraphs instead of ten add 1.4 (not significant).
- **Next:** fix or explain the MathGAP negative transfer; improve MuSiQue decomposition and hop-to-hop errors; then U3, the frozen held-out test.

## Caveats
CLUTRR, ProofWriter and MathGAP are generated text; MedCalc is the only real-world task. Most solving results assume the structure is given; C1-dev tests building it from translations on MathGAP dev panels only. Where code already solves exactly, a model solver can only match it; its value must show on steps code can't express.
