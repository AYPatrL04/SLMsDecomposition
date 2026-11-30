# Small models for long reasoning chains: summary (November 30, 2026)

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
- **Step solving (B0, dev only, structure supplied):** on 16-update chains, a 0.8B with LoRA answers **100%** one update per call and **98.4%** four at a time. The same model frozen gets about 1%. A training-data gap (no negative answers, which capped accuracy at 68%) was found and fixed.

## Smallest neural setup that has worked
A 0.8B translator with LoRA; a 0.8B step solver with LoRA, trained on correct data covering every answer type; a second scorer (code checks, or a second translator); a threshold fixed on dev. Frozen models aren't enough. Sampling, a 4B main model and outside inference models are optional.

## Running and next
- **B0 rerun** (0.8B, 2B, 4B; frozen and trained): done early Tuesday. Then the step solver's test (B1). The 0.8B trained in all weights reaches only 61% where LoRA reaches 99.5%, so LoRA is the regime to carry forward.
- **SBD probe** (V100 cluster, Monday evening): the trained 0.8B on harder dev chains (32 updates, unequal chains, new names) and the step checks where errors exist, to set how hard B1's panels must be.
- **Open issue:** dev questions are now too easy for the trained 0.8B. The B1 design needs review before freezing, for example harder chains or the structure not supplied.

## Caveats
CLUTRR, ProofWriter and MathGAP are generated text; MedCalc is the only real-world task. The solving result assumes the structure is given. Where code already solves exactly, a model solver can only match it; its value must show on steps code can't express.
