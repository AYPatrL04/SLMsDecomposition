# Next-Step Feedback: ICML 2027 Review of the Draft and the Plan to Submission

**Date:** December 8, 2026 (PST). **Revised the same evening** (about 6:30 pm) after a second reviewer's feedback. [Section 2b](#2b-second-review-december-8-evening-checked-against-the-protocol-and-the-saved-results) checks each of its points against the frozen protocol, the saved development results and the code. The changes it led to are in Sections 0, 4, 7 and 9.
**Updated December 10, 2026, 3:30 pm**, after a third review that read the December 9–10 results. [Section 2c](#2c-third-review-december-10-checked-against-the-results) checks each of its points against the results files and the paper. The status of every gate and planned item is in [Section 0a](#0a-where-things-stand-december-10) and at the head of [Section 7](#7-plan-with-gates-december-8-to-january-22). Sections 1–2b are the December 8 text, kept as written.
**Replaces** the December 2 merged plan this file held before. That plan is in git history (commit `1e82ec4`), and [Section 10](#10-what-became-of-the-december-2-plan) records what became of each of its items.

**What was reviewed:** [`sample_paper/main.tex`](sample_paper/main.tex) (the December 7–8 draft: 8-page main text, 15 pages in all), [`REPORT.md`](REPORT.md) through Section 11.53, [`E10_PREREGISTRATION.md`](E10_PREREGISTRATION.md) and its freeze summary, [`PAPER_OUTLINE.md`](PAPER_OUTLINE.md) and [`FUTURE_EXPERIMENTS.md`](FUTURE_EXPERIMENTS.md).

**Standard:** the ICML 2027 Call for Papers, Contribution Types policy and Reviewer Instructions, read December 8. The call says process updates will be announced by December 15, so check again then. Subject area: Trustworthy ML (reliability). Contribution Type: General.

**Method:** the `autoresearch-planning` skill (provenance, then critique, then transferable lessons, then a plan with go/no-go gates). The `autoresearch` skill's rules govern the handoff in [Section 8](#8-autoresearch-handoff).

**Names used below:**
- **Final version:** the rank-32 translator trained with 400 reworded MathGAP sentences (E2-d). This is the E10 recipe.
- **B3 / B3-CoT:** the same 0.8B fine-tuned on whole questions, answering directly / writing gold reasoning first.
- **E1-d / E1-d-CoT:** the MuSiQue versions of B3 / B3-CoT.
- **Own:** the producing adapter's probability for the weakest element on the answer's path.
- **Cross:** the same, combined with a second-seed adapter's probability.

---

## 0a. Where things stand (December 10)

1. **E10 has been scored (December 8, 9:26 pm), and all 20 Holm-corrected tests hold** (REPORT 11.55). The four formal tasks pass on:
   - accuracy against the task-specific translators;
   - ranking against self-consistency;
   - pointing;
   - selective risk.

   MuSiQue and 2WikiMultiHopQA pass on ranking and pointing. Two qualifications, both now in the paper:
   - **Structural refusal alone meets the risk targets on MathGAP, CLUTRR and ProofWriter.** Only MedCalc needs the score, which brings risk down from 19–20% to 3–5% at 58–67% coverage.
   - **On CLUTRR the pre-registered pointer mostly names the failed graph check.** It reaches only 12–13% of failures, and acting on it repairs fewer answers than a random line.
2. **G1 outcome: GO, as a localization paper with selective answering on MedCalc** (the second row of G1). 2h supplies the usefulness result: replacing the least probable translated line with its gold line repairs 38–73% of wrong answers, against 3–15% for a random line. That rule is descriptive, fixed in amendment 7 before the formal outcomes.
3. **The two structural threats in Section 0 are answered.** Both answers are in the paper as of December 10:
   - **2a, the whole-passage baseline.** Over two seeds it trails the per-sentence pipeline by 10.6 points on MathGAP and 19.8 on CLUTRR. It is level on the plainest wording and 25–38 points behind on the deepest and longest passages, with no truncation. Held-out seed 17 shows the same.
   - **E8, a second model family.** Gemma 3 1B with the same recipe beats Gemma fine-tuned on whole questions by 53–91 points on MathGAP and MedCalc (development, one seed). It trails Qwen by 6–13 points on CLUTRR, MedCalc and MuSiQue.
4. **New limits found on December 9–10, also in the paper:**
   - the final version's third seed reads two unseen wordings at only 75–82%;
   - on held-out reading tasks a same-size whole-question fine-tune is more accurate (MuSiQue +8.0, 2WikiMultiHopQA +3.0);
   - held-out MuSiQue routing no longer beats the 4B;
   - amendments 4–7 overstated that nothing held-out had been read; a correction note has been filed.
5. **Outlook.** Borderline to weak accept, about 3.5–4.5 out of 6. The third review says 4.0–4.5; I am slightly less optimistic, for the reasons in Section 2c:
   - one real-text formal task;
   - a standard confidence score;
   - a pre-registered pointer that is weak on CLUTRR;
   - seed fragility on unseen wordings;
   - the reading-task losses.
6. **What remains is mostly writing and compliance** (Section 7 status). Three GPU items are open; each needs a decision (Section 9, questions 8–10):
   - 2a seed 2 on held-out data, running now;
   - the third seed's held-out run;
   - Gemma self-consistency.

## 0. Bottom line

1. **As drafted, the paper is below the ICML 2027 bar. I expect most reviewers to score it 2 (Reject) or 3 (Weak reject).** Rigour is not the problem: the statistics and pre-registration are better than in most accepted papers. The problems are these:
   - The title's claim ("knows where it is wrong") has no confirmatory evidence yet for the system the paper describes.
   - The reliability score is a standard baseline (minimum token probability), and the one new ingredient, the second-seed adapter, adds nothing measurable.
   - The accuracy gains come from hand-written executors on templated tasks. On the two natural-language reading tasks the method loses (MuSiQue) or ties (2WikiMultiHopQA).
   - The paper is very hard to read.
2. **E10 decides whether there is an ICML paper.** If the formal-task endpoints for pointing (endpoint 4) and certified risk (endpoint 5) hold on fresh data with 0.8B models in every learned role, the paper has a coherent reliability claim. If pointing fails, the reliability paper should not go to ICML 2027.
3. **One missing ablation will be the first question reviewers ask:** the same 0.8B fine-tuned to write the *whole* typed program in one generation, executed by the same code. Without it, "translate each sentence, then execute" cannot be told apart from "fine-tune a small model to write programs" (PAL/PoT distillation).
4. **Reframe the paper around one reliability claim with its boundary stated.** Cut the abstract to 4–6 sentences, and move the development-only and MuSiQue material to the appendix.
5. **Fix compliance now:**
   - switch to the icml2027 style;
   - add the AI Disclosure Statement, which is mandatory;
   - pick a Contribution Type;
   - prepare an anonymized code supplement (the GitHub repository is public; never link it);
   - name an eligible reciprocal reviewer;
   - create OpenReview profiles by December 31.
6. **Realistic outlook.** If E10 holds and the plan below is done, this is a borderline paper (scores 3–4) whose outcome depends on which reviewers it draws. A clear accept would need evidence on real text or from a second model family, and that is more than fits before January 22.
7. **The second review names what would move it to weak accept** ([Section 2b](#2b-second-review-december-8-evening-checked-against-the-protocol-and-the-saved-results)). On fresh formal problems, the 0.8B system has to tell a person which source sentence to inspect, and acting on that has to be useful often enough to justify the cost. This changes the plan in three ways:
   - **Localization leads.** Selective answering is a second contribution, and only where it adds something beyond refusing invalid graphs.
     - On development data, refusing invalid graphs alone gives 1–7% risk at 86–100% coverage on MathGAP, CLUTRR and ProofWriter, well inside E10's 10–20% targets.
     - So endpoint 5 can pass on those three tasks without the score doing anything. Only MedCalc (19–20% risk under structural refusal, against a 20% target) tests the score.
   - **The one-line repair intervention becomes the key usefulness result** (new item 2h). For each failure, replace only the flagged line with gold, rerun the executor, and compare with replacing a randomly chosen line. It uses saved outputs and runs on CPU.
   - **The whole-program baseline (2a) is specified in full.** It sees the whole passage, writes the gold typed lines in source order with source identifiers, and runs on the same executor. Budgets and output caps are matched and declared in advance, and MathGAP and CLUTRR come first.
8. **One error in this file is corrected:** G1 required pointing to hold "for both seeds". E10 actually tests pointing on the **two-seed mean** (Holm-corrected, lower bound more than 25 points above chance). Only selective risk must pass **per seed**. Per-seed pointing is now a stability check.

**First action:** **hold the formal E10 scorer** when the last job lands (forecast about 1 pm December 9; the keys stay blind, so waiting costs nothing). Before running it:
1. agree the revised decision rule ([Section 7](#7-plan-with-gates-december-8-to-january-22), G1) with your co-author;
2. freeze E10 amendment 7 ([Section 7](#7-plan-with-gates-december-8-to-january-22), Phase 0):
   - (a) the whole-program 0.8B design;
   - (b) other ways of combining line scores, including path against all events;
   - (c) the one-line repair intervention;
   - (d) the results-table format, with structural refusal beside the scored policy and descriptive stricter risk targets.

   All are descriptive, and all are locked before any formal outcome is read.

---

## 1. What it is (provenance)

- **Status:** our own unreviewed draft. Two anonymous authors, the ICML 2026 template, an 8-page main text, 7 appendices and 30 references.
- **History:** it was built from 53 report sections of development work and six teammate reviews. It has one frozen pre-registration, E10, frozen December 7 at 9:57 am and running blind: 13 of 35 jobs were done at noon December 8, and 26 of 35 at 5:45 pm, with the rest forecast by about 1 pm December 9.
- **AI assistance:** an AI assistant did much of the experiment design, code, analysis and drafting. ICML 2027 requires an AI Disclosure Statement covering this.
- **Release:** code and data are not released yet.
- **How to read the evidence:** development results are idea-level evidence, and only pre-registered results count as claims. The paper says this itself, and reviewers will hold it to that.

---

## 2. Simulated ICML 2027 review (Contribution Type: General; Trustworthy ML)

### Summary (as a reviewer would write it)

The paper trains a 0.8B Qwen3.5 adapter to translate each input sentence into typed lines. Hand-written code builds a dependency graph from the lines and executes the formal steps (arithmetic, a kinship table, rule chaining, clinical calculators). A trained 0.8B reader answers reading hops on MuSiQue. Answers are ranked by the lowest token probability among the translated lines and learned steps on the answer's path. Low-ranked answers are withheld, and the weakest element is returned as the likely error.

On development panels of four formal tasks (three of them synthetic), the pipeline beats same-size whole-question fine-tunes by 9.6–63.4 points. Its own probability ranks answers better than 8-sample self-consistency on three of the four tasks. Trained 0.8B judges and self-review lose to raw token probability. Earlier pre-registered studies, with some components larger than 0.8B, found error pointing well above chance. On held-out MuSiQue, a same-size whole-question fine-tune is 8.0 points more accurate, and on 2WikiMultiHopQA the two tie. A pre-registered held-out test of the final system is running.

### Strengths

- **S1. Unusually careful evaluation.**
  - The protocol is frozen with SHA-256 receipts, and the answer keys are kept away from the jobs.
  - Holm correction covers 18 tests.
  - The bootstrap resamples whole groups (renderings of one problem, or all questions on one theory, stay together).
  - AURC uses the full denominator, and each table uses one GPU type.
  - Failures and withdrawn claims are reported, for example the whole-output rescoring audit of the reasoning-first baselines.
  - ICML 2027's reviewer instructions say authors should be "rewarded rather than punished" for candour about limitations. This paper earns that.
- **S2. The right accuracy bar.** The comparison is the same 0.8B fine-tuned on whole questions, with the same problems and the same number of updates, both answering directly and writing reasoning first. B3 has a second seed. Many neuro-symbolic papers compare only against prompted models.
- **S3. An honest boundary.** The paper shows where structure does not help. On held-out MuSiQue the hop-trained whole-question 0.8B is 8.0 points better (CI +2.7 to +13.2). On 2WikiMultiHopQA the two tie (79.2% against 78.2%), and the pipeline reads 7.5 times more input tokens.
- **S4. A crisp, reusable finding about multi-task adapters.**
  - Joint training creates a word-level shortcut: "X would need N more to match Y" is read as "more than".
  - More capacity makes it worse: the wording is read correctly 32% of the time by the first version and 7% by the rank-32 translator.
  - 400 counterexample sentences fix it on three frames never seen in training: 95.0–99.5% over two seeds.
  - The E9 factorial adds that representation matters more than context scope (+33.2 points for action fields, −11.3 for a context window).
- **S5. Clear negative evidence about checking at sub-1B scale.**
  - Self-review scores AUROC 0.35–0.74.
  - Both trained verifiers lose to raw token probability on every task, one with AUROC 0.001 on failed rule steps.
  - Repair by weaker reviewers damages correct answers.
- **S6. A clean ablation of what code contributes.** With the translator fixed, learned kinship composition costs 30.7 points (CI 27.6 to 33.7).
- **S7. Costs are reported.** Self-consistency adds 10–47 times the batch time of the scoring pass.

### Weaknesses, most important first

ICML 2027 asks reviewers to say which evidence is **[Needed]** for the central claim (it may lower the score), which only **[Strengthens]** the paper (a suggestion), and which would turn it into **[Another type]** of paper (should not be required). Each weakness is tagged that way.

**W1. The central claim has no confirmatory evidence for the system described. [Needed]**
- The title and Contribution 3 claim localization and selective answering.
- For the all-0.8B system, all evidence is from development panels, selected on the same panels it is reported on (the Limitations section says so).
- The pre-registered evidence in Table 3 comes from different, mixed-size systems:
  - CLUTRR fresh set 6 pooled 0.8B and 4B translators;
  - B1's ranking and pointing tests used 2B and 4B sentence scorers;
  - B1 also treated its 768 passages as independent, although each problem appears in two wordings.
- The only held-out result for the current system is on MuSiQue, where it loses.
- A reviewer who reads "earlier pre-registered studies with mixed-size components support error localization" will conclude that the main claim has not been tested.
- **Fix:** E10's endpoints 3–5 become the paper's primary table, and development numbers move to a supporting role.

**W2. The framing claims more than the mechanism does. [Needed for the claims as worded]**
- **The learned fallback is barely used on formal tasks.** Every formal step runs in code. A learned step is on the answer path in only 5 of the 144 questions that only the first version gets right, and in 12 of 130 and 8 of 68 for the final version's two seeds. The path-matched code-only control is 0.0–0.9 points behind, with AURC within 0.001.
- **So on formal tasks the system is a trained semantic parser plus an exact executor.** Contribution 1's "where a 0.8B step solver is enough", including the pre-registered B1 result, describes a component the final formal system does not use.
- **"One typed format across five task families" is a union of five task formats.** Each line kind belongs to one task (quantity: MathGAP; kinship: CLUTRR; property and rule: ProofWriter; parameter: MedCalc; hop: MuSiQue), and each has its own hand-written executor. That gold lines reproduce all 6,912 development answers checks the executors; it is not a result.
- **The largest gains over B3 are expected.** On MathGAP (+63.4) and MedCalc (+63.1), B3 has to learn arithmetic or the clinical formulas in its weights. It answers "0" on 750 of 960 MathGAP passages. Reviewers will read this as a calculator against no calculator.
- **Fix:**
  - Describe the formal system plainly as a trained translator plus exact execution, and drop "hybrid" from the formal-task claims.
  - Reduce the step-solver result to one sentence plus an appendix entry.
  - Claim accuracy only against the strongest same-size baseline that also uses code (W3).

**W3. The strongest same-size baseline that also uses code is missing. [Needed]**
- **PAL/PoT distillation is the obvious comparator.** It fine-tunes a small model to write a program that an interpreter runs (PaD 2023; Agent Distillation 2025, down to 0.5B; ToRA-style tool-integrated reasoning).
- **The matched control:** the same 0.8B with the same budget, trained on the same gold typed lines concatenated for the whole passage, generating them in one pass, executed by the same code.
  - It isolates translating one sentence at a time from "write the lines, then execute".
  - It also produces per-line probabilities, so pointing and ranking can be compared directly. This is the formal-task version of the 2WikiMultiHopQA finding, where B3-CoT's own hop lines pointed at errors as well as the pipeline did.
- **Existing evidence suggests per-sentence translation wins on long problems,** but that evidence is not in the paper and is MathGAP-only from an older system:
  - in the ladder, whole-question programs (B6) got 0–3 of 64 on MathGAP;
  - in E9, giving the frozen 4B a context window cost 11 points.
- **The 4B size bar is weak.** The frozen 4B is compared without tools and with truncated reasoning: even at 8,192 output tokens, 21% of MathGAP and 11% of CLUTRR answers are cut off. "Leads the 4B by 17–39 points on every formal task" (Table 1 caption) compares a trained specialist that has code with an untrained generalist that has none, and reviewers will discount it.
- **Fix:** either add a frozen 4B with program-aided prompting and the same executor (inference only), or take the 4B lead out of the abstract and captions and keep it as context.

**W4. The reliability score is a standard baseline, and the new ingredient tested has no effect. [Needed for originality]**
- **The score is the minimum, over the answer's path, of length-normalized token probability.** Close relatives are already published:
  - minimum or mean token probability;
  - claim-conditioned probability (Fadeeva et al., 2024);
  - products of step probabilities in generative process reward models (2025);
  - token-level and step-level uncertainty (TokUR, 2025; embedding perturbation, 2026).
- **The paper's own new ingredient adds nothing.** Cross-scoring with a second-seed adapter changes AURC by at most 0.005 and is already secondary in E10. What remains new is the setting (sub-1B models, outputs executed by code), not the signal.
- **On code-executed tasks the result is close to built in.** Code is exact, so every wrong answer comes from a wrong line, and the weakest line's probability is close to the answer's own probability. Reviewers will want other ways of combining the same per-line scores: the mean, the sum of negative log-probabilities over the path, and the likelihood of the whole translation. The paper compares only against the last line, which it calls a strawman itself on these tasks. The comparison is cheap: the per-line scores are saved and it runs on CPU.
- **Uncertainty baselines Trustworthy ML reviewers will expect:**
  - semantic entropy, which is cited but not run (on formal tasks with discrete answers, 8-sample self-consistency nearly equals it; say so explicitly);
  - a probe trained on the translator's hidden states, the cheap learned competitor to raw probability;
  - an ensemble of three or more seeds (cross is a two-member ensemble).
- **Few errors sit behind each AURC.** The assessment halves have roughly 20–50 wrong answers per formal task (CLUTRR: 21). Put error counts and the risk at fixed coverage next to every AURC, so readers can see the effect in items.
- **Structural refusal already does much of the work.** Refusing invalid graphs leaves 2.2–2.5% risk among answered items on MathGAP, CLUTRR and ProofWriter (A6000, seed 17; REPORT 11.48). The score matters most on **MedCalc**: 19.1% risk among answered items, and own AURC 0.051 against 0.137 for self-consistency. MedCalc, the only real text, is where selective answering has the most to show. If E10 agrees, lead with it.

**W5. Generality: templated synthetic tasks and one model family. [Needed for significance]**
- **Templated tasks:** three of the five tasks are generated from templates, and a rule-based parser covers much of them: deterministic rules answer 85.3% of fresh CLUTRR stories at 99.9% accuracy (fresh set 6). Reviewers will ask why a learned translator is needed. The answer is loose wordings, and that is exactly where it failed until counterexamples written after seeing the failure fixed it.
- **Natural text:** where the text is natural and the steps are not formal, the structure does not pay. On held-out MuSiQue it is 8.0 points worse than a same-size fine-tune and pointing is at chance; on 2WikiMultiHopQA it ties. The scope is therefore "formal tasks with known executors", and the paper should say so in the first paragraph, not only in the abstract's last sentence.
- **Real-world formal tasks:** MedCalc is the only one, and the earlier MedCalc reliability tests (MA) did not hold.
- **Model families:** one (Qwen3.5) until E8 (Gemma 3 1B) reports.
- **Seeds:**
  - the headline system has two seeds;
  - B3-CoT, E1-d and E1-d-CoT have one each;
  - seed spread is large: identical rank-16 retrainings differed by 7.3 points on CLUTRR, and the final version's two seeds by 5.8 points on MathGAP.
- **[Another type]** A new real-text formal benchmark would be the strongest fix. It is probably too much to do before January 22 (see Phase 2f).

**W6. Choices made after seeing development results. [Strengthens; mostly answered if E10 holds]**
- Several analysis choices were made after seeing development results:
  - the two-seed decision rule, adopted after both seeds were seen;
  - the ProofWriter all-theory rule, written after the "Unknown" answers were seen;
  - the counterexample frames, designed after the failure;
  - the MuSiQue ranking score, switched to the final hop.
- All of these are disclosed, and E10 is the remedy. The main text should stop leading with these development numbers once E10 reports.

**W7. Presentation. [Needed: affects the presentation score]**
- **Abstract:** 245 words, 10 sentences and about 25 numbers. ICML 2027 asks for one paragraph of ideally 4–6 sentences. A reader cannot state the main claim after reading the current one.
- **Internal names:** they leak into the text (first, rank-32 and final version; hybrid; formal; B3-CoT; E1-d-CoT; cells marked §).
- **Table 1:** it mixes versions, GPU types and panels, and its caption is about 200 words.
- **Contributions:** they are hedged and include what did not work. Cross-scoring is "a tested variant, not the source of the gain". That honesty belongs in the results; the item does not belong in the contributions list.
- **GPU types:** three appear across the tables. One per table is right, but every main-text number should come from E10 on the V100.
- **Related work:** 30 references in three paragraphs. A Trustworthy ML paper needs about 50–70, plus a direct comparison with the closest lines of work ([Section 5](#5-novelty-check-closest-work-to-read-cite-and-contrast)). The teammate's 116-paper map is not used.
- **The paper we flagged as closest prior work is not cited.** Lee (arXiv 2611.25211, November 18, 2026) uses a frozen Qwen3.5-0.8B reader with an exact register. It falls outside ICML's two-month concurrent-work window (which starts about November 22), so reviewers can expect a discussion of it.

### Questions for the authors (the 3–5 the form asks for)

1. **What does translating one sentence at a time add** over a 0.8B fine-tuned to write the whole typed program in one generation and executed by the same code? Compare accuracy by depth, and pointing.
2. **On fresh data, with 0.8B models in every learned role,** does the weakest element point at the error, and does the threshold certified on development data keep risk at or below its target? (E10, endpoints 4 and 5.)
3. **Is taking the weakest element better** than other ways of combining the same line probabilities, and better than a hidden-state probe?
4. **On the templated tasks, how much would a rule-based parser solve?** What share of the errors and of the selective-risk gains comes from wordings outside the templates?
5. **Why is a frozen 4B without tools, with truncated reasoning, the size bar,** rather than a 4B with program-aided prompting and the same executor?

### Scores

Scales: soundness, presentation, significance and originality 1–4; overall 1–6; confidence 1–5.

| Criterion | Now, as drafted | If E10's formal endpoints hold and Phases 0–3 are done |
|---|---|---|
| Soundness | **2, fair.** Rigorous statistics, but the central claim rests on development panels and mixed-size pre-registrations | **3, good** |
| Presentation | **2, fair.** Dense, full of internal names, abstract too long | **3, good**, if the rewrite in Section 4 is done |
| Significance | **2, fair.** Synthetic formal tasks; loses or ties on reading tasks | **2–3.** Rises with MedCalc on E10, Gemma replication, and the whole-program ablation |
| Originality | **2, fair.** Known components; the new ingredient (cross) adds nothing | **2–3.** The setting, the pre-registered reliability test and the shortcut finding are what is new |
| **Overall** | **2–3 (Reject to Weak reject)** | **3–4 (borderline)** |
| Confidence | 4 | 4 |

**Limitations field:** yes, discussed adequately. **Ethics:** no flag. The MedCalc caveat in the impact statement is right.

---

## 2b. Second review (December 8, evening): checked against the protocol and the saved results

**The reviewer's position.** Weak reject now; weak accept if the paper establishes one practical result: *on fresh formal problems, a 0.8B system can tell a reviewer which source sentence to inspect, and acting on that is useful often enough to justify its cost.* Selective answering is a second contribution wherever the frozen thresholds give useful coverage, and the held-out MuSiQue loss stays in the main text as the boundary. The review asks for three decisions before the formal results are read:
- how E10's outcomes map to claims;
- one new baseline (the whole-passage translator on the same executor);
- evidence that the pointer is useful (the one-line repair).

**Each point, checked:**

| Point | Checked against | Finding | Adopted as |
|---|---|---|---|
| Endpoint 4 uses the two-seed mean; endpoint 5 must hold for each seed | [`E10_PREREGISTRATION.md`](E10_PREREGISTRATION.md) summary; [`freeze.json`](../experiments/10-unified/e10/freeze.json) | **Correct.** The primary statistic is "the two-seed mean of each per-seed statistic". Endpoint 5 is "at or below the target, for both seeds (4 tests)". This file's G1 wrongly asked for pointing on both seeds | G1 corrected; per-seed pointing becomes a stability check |
| Targets: CLUTRR 10%; MathGAP, ProofWriter and MedCalc 20% | `freeze.json`, endpoint 5 | Correct | Results table (Phase 1) |
| Structural refusal alone already gives 2.2% risk at 85.6% coverage on development CLUTRR | [`e10_code_only_control.json`](../experiments/10-unified/results/e10_code_only_control.json) | **Correct, and the same holds on two other tasks** (table below). Endpoint 5 on MathGAP, CLUTRR and ProofWriter is close to guaranteed by structure | Selective answering is judged by what the score adds beyond structural refusal; MedCalc carries that claim |
| The frozen pointer uses the second adapter; formal ranking uses the producing adapter's own probability | E10 summary ("Pointing: cross, weakest path element") | Correct. Pointing therefore costs a second scoring pass that ranking does not | Report that pass's time and how much it improves pointing over own |
| Correcting the flagged CLUTRR sentence repaired 55% of 141 wrong answers, in an earlier mixed-size system | `main.tex` Table 3 (HR2; lower bound 46%) | Correct. It is the paper's strongest "usefulness" number, and it is not from the 0.8B system | Repeat it on the final version (2h) |
| The paper's score equation does not match the implementation | `main.tex` Eq. 2; `unified_eval.ranked_score` | **Correct.** The equation is the *combined* score: weakest translated line × weakest learned step, preferring cross. E10's primary *own* score is the plain minimum over all path elements, set to 0 if any path event failed in code. The paper never states that zero rule | Rewrite the method section (Phase 3) so the equation is E10's primary score, zero rule included, with combined as a named variant |
| Path minimum and all-event minimum give nearly the same AURC on MedCalc and MuSiQue; path restriction helps most on ProofWriter; path mean against path minimum is unresolved | The reviewer's development replay (`path_check.py`, a temporary file outside the repository) | Plausible, not yet reproduced here | 2b runs it inside the repository on saved outputs. The paper then answers ranking and localization as separate questions |
| Whole-passage translator on the same executor is the baseline that could change the conclusion | Matches W3 and 2a | Agreed. The review adds source identifiers, a declared budget in both updates and supervised tokens, output caps from target lengths, and reporting of truncation and malformed output by depth | 2a rewritten (Phase 2) |

**Structural refusal alone on development data (V100, the E10 platform; refusing answers whose path has an unparsed line, a failed shape check or a learned step):**

| Task (E10 target) | Seed 17: coverage, risk | Seed 2: coverage, risk | Score-based cutoff certified on development data (coverage, seeds 17 / 2) |
|---|---|---|---|
| MathGAP (20%) | 96.8%, 2.3% | 95.6%, 7.2% | 96.6% / 94.8% |
| CLUTRR (10%) | 85.9%, 2.2% | 87.3%, 1.9% | 87.5% / 89.2% |
| ProofWriter (20%) | 100%, 2.6% | 100%, 1.1% | 97.0% / 99.0% |
| MedCalc (20%) | 97.6%, 19.3% | 97.1%, 19.7% | 60.5% / 67.8% |

**What this means for the claim.**
- On the three templated tasks, passing endpoint 5 shows that structure plus code keeps risk low. It does **not** show that the confidence score works. The certified cutoffs keep about the same coverage as structural refusal, so the score adds little at these targets.
- **MedCalc is the one formal task where the score has to do the work.** Structural refusal sits at the 20% target, and only the scored cutoff can certify it, at about 60–68% coverage.
- To show what the score adds on the other three tasks, amendment 7(d) reports two descriptive quantities for each task: risk at stricter targets where structural refusal alone fails (for example 1% and 2%), and coverage gained over structural refusal at matched risk. Both are fixed before the formal outcomes are read.

**How this changes the outlook.**
- The path to weak accept is now concrete: localization on fresh formal data (E10 endpoint 4), plus evidence that the flagged line is the one worth fixing (2h), plus the whole-program baseline (2a) to say which part of the system earns it.
- If the whole-program model localizes and ranks as well at lower cost, the paper can still credit "executable typed lines expose useful confidence signals". It drops "sentence by sentence is necessary", and recommends the cheaper model to readers.

**Where I qualify the review.**
- **The repair intervention supplies the correct edit.** It measures the value of knowing *where* to look, not autonomous repair. Say so in the caption. Report repairs per eligible failure and per total failure, and against a uniformly chosen eligible line.
- **On E10 data, 2h is descriptive** (it reads the keys after scoring). It is confirmatory only if fresh panels are generated for it.
- **The whole-program baseline cannot be fully pre-specified by tomorrow afternoon.** Lock its design (inputs, targets, budget, caps, seeds, selection rule, readouts) in amendment 7 before formal scoring; the training code can follow. If the formal scorer has to run before the design is locked, label 2a "designed after formal outcomes were seen" and keep any confirmatory claim for fresh data.

---

## 2c. Third review (December 10): checked against the results

**The reviewer's position.** The December 10 results answer the two biggest structural threats: the missing whole-passage ablation (2a) and the single model family (E8). That puts the paper at weak accept (4–4.5 of 6) for the ICML 2027 General track, Deep Learning and Trustworthy ML. The third seed and Gemma expose limits that need text changes. The reviewer asks to stop speculative GPU runs once 2a seed 2 lands and to finish the writing and compliance.

**Each point, checked** (sources: `experiments/10-unified/results/`, REPORT 11.59–11.62, `main.tex` as of December 10, 3:30 pm):

| Point | Checked against | Finding | Adopted as |
|---|---|---|---|
| 2a: two-seed development means 81.1 against 91.7% (MathGAP) and 65.4 against 85.3% (CLUTRR); −2.6 at depth 8 to −25.0 at depth 32; −38.0 on long CLUTRR stories | `e2a_dev_readout.json` | **Correct** | In the paper (Analysis paragraph, appendix Table 8) |
| 2a held-out seed 17: −13.7 and −17.9; AURC 0.055 against 0.014 and 0.089 against 0.034; no MathGAP output cut off | `e10_e2a_readout.json` | **Correct.** The 1,077 tokens at depth 32 is the held-out figure; development is 1,043 | In the paper |
| 2a "causal depth and length scaling"; it fails because generation must extrapolate beyond its 189-token training targets | `e2a_dev_readout.json` by stratum | **Overstated.** Depth, output length and wording vary together, and the strata are descriptive, not an intervention. Two facts do not fit pure length extrapolation: wording F0 is level at the same length as F1 (517 tokens) while F1 loses 10.6; depth 8 is already 1.5 times the training length and loses only 2.6. The supported statement is that the loss grows with depth and with looser wording, without truncation. Telling length apart from wording would need a length-matched control (for example 2a trained on longer targets) | The paper says "its lines go wrong on outputs 5–7 times longer than any it trained on" and gives the wording strata. It makes no causal claim |
| 2a's pointer is as good per eligible failure (77.7% and 66.3% against 73.6% and 53.7%); its deficit is more failures and worse AURC | `e10_e2a_readout.json` | **Correct, and worth stating** | Added to appendix J: "what it loses is accuracy and ranking, not pointing" |
| 2a covers only MathGAP and CLUTRR | 2a specs | Correct | The paper names the two tasks. ProofWriter and MedCalc runs would be needed only for a four-task claim, which the paper does not make |
| E8: Gemma pipeline +77.9 / +91.0 over Gemma B3 / B3-CoT on MathGAP and +52.6 / +53.5 on MedCalc; pointing above chance on all five tasks; −6.3 CLUTRR, −11.2 MedCalc, −13.1 MuSiQue against Qwen; AURC about 2 times Qwen's on CLUTRR and MedCalc; weak ProofWriter pointing | `e8_gemma_readout.json` | **Correct.** Gemma's pointing uses its own score on development panels, not E10's frozen cross pointer: there is no second Gemma seed for cross-scoring | In the paper (fair-bar sentence, Scope, appendix K) |
| Gemma's GPUs were mixed: translator on the A40, solver, controls and evaluation on the A6000 | `runs/a40/e8-gemma-train-a40-1`, `runs/a6000/e8-gemma-*` | **Correct, and the paper was wrong.** The new appendix said "everything runs on one A6000". No comparison is split: every Gemma and Qwen number compared was evaluated on the A6000 | Fixed in appendix K |
| Gemma lacks a second seed, self-consistency, Learn-then-Test, and CLUTRR/ProofWriter controls | E8 plan | Correct. The plan asked for MathGAP and MedCalc controls at least, and a second seed only if a headline is close | Appendix K says so; Scope names the one seed. Question 10 in Section 9 |
| Seed 3: "collect before" 74.9%, "only with extra" 81.9%, short questions 44.6%; reworded F1 passages 75.0% against 92.5% | `e2d_three_seed_readout.json` | **Correct.** Reworded F2 is 54.1% against 69.7%; seeds 17 and 2 lose at most 4 points to rewording | In the paper. The heading now says "transfer to unseen frames varies by seed"; held-out confirmation is stated for seeds 17 and 2 only; appendix figures added |
| CLUTRR pointing under the path-only chance comparator: +0.332 [0.238, 0.428], Holm p 0.0445 | `e10_pointing_path_chance.json` | Correct | **Already in the paper** (Results, since December 9). The request to update it is out of date |
| Endpoint 3b: held-out margins +58.6 to +63.6 over B3 and −0.2 to +1.1 against B5 | `e10_formal_systems.json` | **Correct** (B3's range is 6.0–63.6 including ProofWriter and CLUTRR) | In the paper (fair-bar paragraph, appendix Table 10) |
| Script nit: single-seed keys under `final_mean_minus` subtract the two-seed mean of the final version from one seed of B5 | `e10_formal_systems.py` | **Correct.** Those keys mixed seeds (MathGAP −3.6 and +3.3), although no report or paper number used them | Fixed: the script now reports two-seed means and same-seed pairs (final s17 − B5 s17 −0.2, s2 − s2 −0.2 on MathGAP; every conclusion unchanged) |
| `main.tex` still lacks REPORT 11.62's four updates | `main.tex` | **Out of date.** They went in at 3:25 pm on December 10, and the body still ends on page 8 | — |
| A dedicated depth figure for 2a | Page budget | The main text has no room; the appendix has the table | Optional: an appendix figure of accuracy by depth, both systems |
| Score of 4.0–4.5; Originality 2.5 of 4 | Sections 2 and 2b | Originality agreed: the score is a standard baseline. 4.0–4.5 is the upper end. A reviewer who weighs the one real-text formal task, the reading-task losses and seed fragility will land at 3–4 | Outlook in Section 0a |
| Stop speculative GPU runs once 2a seed 2 lands | Plan | **Agreed in principle.** Two open items are reviewer-facing, not speculative: the third seed's held-out run (it decides whether held-out frame transfer fails as on development) and Gemma's Learn-then-Test (CPU on saved outputs). Self-consistency for Gemma needs GPU sampling | Section 9, questions 8–10 |
| Compliance: icml2027 style, OpenReview profiles by December 31, reciprocal reviewer, anonymized supplement with `freeze.json` and the correction note, no personal GitHub links | Section 3 | Agreed. The AI Disclosure Statement is now in the paper | Section 3 updated |

**What the review changes.**
- One correction to the paper: Gemma's GPU provenance.
- Two additions to the paper: seed 3's reworded-passage accuracy, and 2a's per-eligible pointing.
- One script fix: same-seed pairs in `e10_formal_systems.py`.
- One framing guard: no causal or length-only explanation of the 2a gap.
- No change to any pre-registered result or to the claims.

---

## 3. Submission compliance (ICML 2027)

Any one of the first four rows can get the paper rejected without review.

| Item | ICML 2027 rule | Now | Action |
|---|---|---|---|
| Style | Official icml2027 files, LaTeX, US Letter, 8-page body | `icml2026.sty` (body ends on page 8 as of December 10) | Swap in the 2027 kit when it is posted; recheck that the body fits 8 pages |
| AI Disclosure Statement | Mandatory for all submissions; unnumbered, before the references; covers experiment design, code, analysis, figures and drafting | **Present** (December 9); recheck its wording after the final edits | Write it. AI use substantially shaped design, code, analysis and drafting here. Disclosure is not scored for or against the paper, but leaving it out can mean desk rejection |
| Anonymity | No public code links; cite your own work in the third person | The GitHub repository is public under a personal account | Submit an anonymized zip, or an anonymous repository branch frozen at the deadline. Strip server paths, usernames and licences. Never call the arXiv version "under review at ICML" |
| Contribution Type | One required; reviewers must judge the paper by it | Not chosen | **General.** Subject area Trustworthy ML (reliability); Evaluation as a second area |
| Abstract | One paragraph, ideally 4–6 sentences | 10 sentences, 245 words | Rewrite (Section 4) |
| Impact statement | Required, at the end, not counted toward the page limit | Present | Keep it |
| Code | Encouraged, and "taken into account in the decision-making process" | Promised at camera-ready | Ship the code, the E10 receipt and the analysis scripts as supplementary material by January 22 |
| Concurrent work | Work public less than two months before January 22 counts as concurrent | Lee, arXiv 2611.25211 (November 18) is not cited | Cite it and explain the difference (W7) |
| OpenReview | Profiles suggested by Dec 31; the author list is fixed at the January 14 abstract deadline | Unknown | Create both profiles now; settle the author list before January 14 |
| Reciprocal reviewer | Each submission names an eligible author (publication at a listed venue) | Unknown | Check eligibility against the venue list on the quotas page |
| Dates | Site opens Jan 8; abstract Jan 14; paper and supplement Jan 22 (all 11:59 pm AoE) | — | See the calendar in Section 7 |

---

## 4. What to claim

**Recommended single claim, if E10 holds** (revised after the second review: localization leads, selective answering comes second and is claimed only where the score adds something beyond structural refusal):

> When a sub-1B model translates each sentence into typed lines that code executes, its errors become local and visible. On fresh formal tasks, the least probable translated line on the answer's path tells a person which source sentence to inspect, far above chance, and replacing just that line repairs [X]% of wrong answers, against [Y]% for a randomly chosen line. Refusing invalid graphs keeps risk low on the templated tasks; on clinical calculation the same probability certifies selective answering at [Z]% coverage, at a fraction of self-consistency's cost. Trained 0.8B judges and self-review fail. On open-domain multi-hop reading, a same-size whole-question fine-tune is as accurate or better.

The reviewer's editorial decision rule maps E10's outcome to a claim. It is not one of the pre-registered tests, and it is now G1 in Section 7.

**Which part earns the benefit** depends on the whole-program baseline (2a). If it localizes and ranks equally well at lower cost, the claim becomes "executable typed lines expose useful confidence signals", without "sentence by sentence". If the per-sentence translator keeps accuracy or localization at greater depth, depth becomes the Deep Learning result. If it makes one-line repair more effective, that is the Trustworthy ML result.

**Contribution Type:** General. **Area:** Trustworthy ML (reliability).

**Abstract skeleton (5 sentences; fill in from E10):**
1. Problem: sub-1B models are what runs locally, but they fail at multi-step reasoning and cannot check themselves.
2. Method: we train a 0.8B model to translate each sentence into typed lines that code executes, so every error is a translation error with a probability attached.
3. Pre-registered result 1: on fresh MathGAP, CLUTRR, ProofWriter and MedCalc, accuracy against same-size whole-question and whole-program fine-tunes.
4. Pre-registered result 2: pointing against chance, and the one-line repair rate it enables; certified risk and coverage beyond structural refusal (MedCalc); ranking against self-consistency at 1/10 to 1/40 of its cost; judges and self-review fail.
5. Boundary: on MuSiQue and 2WikiMultiHopQA a same-size fine-tune is as accurate or better, so the structure's value is in formal execution.

**Contributions (three, none hedged):**
1. A matched-control study of where structure helps (formal execution) and where it does not (open reading), including the whole-program ablation.
2. Pre-registered error localization with 0.8B models in every learned role: the pointer on fresh data, the share of failures it helps fix, and certified selective answering where the score adds to structural refusal; compared with self-consistency, P(True), trained verifiers and self-review.
3. A multi-task shortcut ("would need N more to match"), why capacity makes it worse, and its repair with counterexamples. Confirmed on E10's reworded MathGAP copies, which use the three held-out frames.

**Title options:** keep the current title only if endpoint 4 holds on at least three formal tasks. If endpoint 5 fails, or passes only where structural refusal alone would, drop words that promise risk control. Without the whole-program ablation, "Translate-Then-Execute" is not yet earned as the distinguishing word.

**Move to the appendix:** MuSiQue routing to the 4B, the oracle cascade, the first-version tables, the 2WikiMultiHopQA details, E9, the B5 details, and the B1 step-solver test. In the main text, the reading tasks keep one boundary paragraph and one small table.

**New analysis worth the space:** E10's MathGAP panel contains copies reworded into the three held-out frames. Report own-probability AUROC and pointing **on the shifted copies against the original wording**. Confident, systematic errors under a wording shift are the failure Trustworthy ML reviewers care about, and this tests it inside the pre-registered data (descriptively, since it is not one of the 18 tests).

---

## 5. Novelty check: closest work to read, cite and contrast

Found December 8 by web search. Read each before citing it. Entries marked *verify* were not confirmed by the search.

| Work | What it does | How we differ / why it matters | In the paper? |
|---|---|---|---|
| CGRiC (Shihab et al., ICML 2026, PMLR v306) | Splits a large model's output into a claim dependency graph; calibrated per-claim risk bounds; repairs one claim instead of abstaining | We build the graph before solving, from translated input, at 0.8B. Our post-hoc arm (B4) is not their method; say so | Yes |
| Mohri & Hashimoto, "Language Models with Conformal Factuality Guarantees" (ICML 2024) | Removes claims scored below a conformal threshold; the guarantee holds on average over inputs | The closest guarantee-based selective method for claims; contrast with Learn-then-Test | No |
| Follow-up on conformal factuality over reasoning graphs (filters well-supported subgraphs of claims; *verify*: Rubin-Toles et al., ICLR 2025) | Conformal filtering that respects dependencies between claims | Closest to "graph + guarantee"; must be cited | No |
| Fadeeva et al., claim-conditioned probability (ACL Findings 2024, arXiv 2403.04696) | Combines token-level scores into claim-level uncertainty | The same family of signal as ours | No |
| TokUR (arXiv 2505.11737); embedding perturbation for step uncertainty (arXiv 2602.02427) | Step-level and token-level uncertainty in reasoning | Baselines or related work for W4 | No |
| Generative process reward models (arXiv 2502.11250) | Answer reward = product of step probabilities | Close to our weakest-element and product scores | No |
| ProcessBench (Zheng et al., ACL 2025) | Benchmark for finding the earliest wrong step in math solutions | Error localization literature; our "pointing" metric should be placed against it | No |
| Tyen et al., "LLMs cannot find reasoning errors, but can correct them given the error location" (2024; *verify*) | Finding the error is the bottleneck; given its location, models repair it | Directly supports HR2 (fixing one flagged sentence repairs 55%) | No |
| PaD, program-aided distillation (arXiv 2305.13888); Agent Distillation (arXiv 2505.17612, 0.5B students); ToRA | Small models fine-tuned to write programs or use tools | The baseline family behind W3 | No |
| Thatikonda et al. (arXiv 2601.09446, January 2026) | Small LMs fine-tuned to translate natural language into first-order logic (ProofWriter); error categories | The closest work to our translator | No |
| arXiv 2607.14149 (2026; title begins "Enhancing Small Language Models Reasoning through…"; *verify*) | Small models (Gemma 3 1B/4B, Llama 3.2 3B) extract symbols for CLUTRR with symbolic tools | Close to our CLUTRR arm, and uses our E8 family | No |
| SymBa (2024); Symbolic Working Memory (arXiv 2408.13654) | Large models plus symbolic solvers on ProofWriter and CLUTRR | Related work for formal execution | No |
| Lee (arXiv 2611.25211, November 18, 2026) | Frozen Qwen3.5-0.8B reader with an exact register for swap events | Flagged earlier as our closest prior work; outside the concurrent window | **No: must add** |

Also use the teammate's 116-paper map ([`REVISED_PROPOSAL_METHODOLOGY_RESULTS.md`](REVISED_PROPOSAL_METHODOLOGY_RESULTS.md), Appendix A) for the wider citations.

---

## 6. What transfers (lessons for this paper and later projects)

| Lesson | How to apply it |
|---|---|
| The strongest baseline differs from the method in exactly one design choice, not by being a weaker class of system | Add the whole-program 0.8B. For every design choice in the paper, name its single-change ablation and where it is reported |
| A component whose ablation is near zero leaves the contributions list | Done for cross-scoring. Apply it to the learned fallback on formal tasks and to the step-solver result |
| When code executes the answer, answer uncertainty is translation uncertainty | The real test of the signal is under shift, where errors are systematic and confident. Use E10's held-out-frame copies (Section 4) |
| A learned translator is only worth showing where a rule-based parser fails | This was already a caveat in the November 28 direction. MedCalc is that case. Choose future tasks on real text (TAT-QA/FinQA, MedCalc-Bench Verified, GSM8K-style) |
| Hashed, blind pre-registration sets the paper apart | Give it one short paragraph in the main text, and put the anonymized receipt and verifier in the supplement |
| A tiny AURC hides how few errors are behind it | Report the error count and the risk at 50% and 80% coverage next to every AURC |
| Decide the go/no-go before unblinding | Write G1 below into the E10 notes before scoring the formal endpoints |
| Development results are idea-level evidence | Keep the 53-section report as the lab notebook; the paper carries only what survives E10 |

---

## 7. Plan with gates (December 8 to January 22)

Stage labels: **explore** (cheap information), **understand** (evidence that would convince a skeptic), **distill** (short, defensible claims).

**Status, December 10, 3:30 pm** (the plan below is the December 8 text):

| Item | Status | Outcome |
|---|---|---|
| G0, amendment 7 | Done December 8 (7(a)–(d) hashed before formal scoring) | Correction note December 9: MuSiQue 3b had been read before amendments 4–7 |
| Phase 1, E10 scoring and G1 | Done December 8, 9:26 pm | 20 of 20 hold. **GO (localization)**; selective answering claimed where the score adds beyond structural refusal (MedCalc) |
| 2h, one-line repair | Done (development and held-out) | **G2h passed for the weakest translated line** (38–73% against 3–15%). It failed for the pre-registered pointer on CLUTRR |
| 2b, combination rules | Done | **G3a:** simpler rules rank as well; "weakest element" kept for localization only |
| 2a, whole passage | Development two seeds done; held-out seed 17 done, seed 2 running (December 10) | **G2: first branch.** Ties on short and plain passages; per-sentence keeps accuracy at depth. This is the Deep Learning result |
| 2d, seeds | B3-CoT seed 2 done (development and held-out); final version seed 3 done on development | Seed 3's unseen-frame transfer is weaker. Its held-out run is not built (question 8) |
| 2e, E8 Gemma | Development done (one seed) | **G4: the direction replicates.** Paragraph added; deficits on CLUTRR, MedCalc and MuSiQue stated |
| Held-out endpoint 3b (formal) | Done December 10 | Margins over B3 and B3-CoT hold for both seeds |
| 2c probe, 2f 4B with tools, 2g real-text task | Not started | 2g's December 20 condition is now reachable but leaves under two weeks. Recommend not starting it before January 22 (question 9) |
| Phase 3 writing | Main text updated through December 10 | Remaining: the cold read (G5), icml2027 style, supplement |

**Remaining calendar:**
- December 10–11: 2a seed 2 held-out; final 2a numbers in the paper.
- December 15: recheck the ICML process update.
- December 31: OpenReview profiles.
- January 8: the site opens.
- January 12: writing freeze and G5 (cold read).
- January 14: abstract deadline.
- January 22: paper and supplement deadline.

### Phase 0: protocol and compliance (December 8–12; distill)
1. **Agree with your co-author, before any formal E10 outcome is scored:**
   - the single claim and Contribution Type (Section 4);
   - the G1 rule below.
2. **Hold the formal scorer, then freeze E10 amendment 7 before scoring.** Add these as descriptive analyses under endpoint 3b, with their specs, checkpoint rules and hashes recorded in the receipt, and `--verify` passing:
   - **(a) the whole-program 0.8B (W3; design in 2a):** the complete passage in; the same gold typed lines out, in source order, each tagged with its source sentence id; the same graph builder and executor; matched base model, training passages and wording exposure, adapter capacity, seeds and checkpoint rule; budget declared in both updates and supervised tokens; output cap from development target lengths.
   - **(b) other ways of combining line scores:** weakest, mean, path sum of negative log-probabilities and whole-translation likelihood, each over the answer path and over all events. All come from saved per-line scores.
   - **(c) the one-line repair intervention (2h):** for each eligible failure, replace only the flagged line with gold, rerun the same executor, and compare with replacing one uniformly chosen eligible line. Report repairs per eligible failure and per total failure, with grouped intervals.
   - **(d) the results-table format** (Phase 1):
     - the localization funnel;
     - selective answering beside structural refusal alone;
     - risk at stricter descriptive targets (1% and 2%) and coverage gained over structural refusal at matched risk;
     - the second scoring pass's cost against its pointing gain.

   The 18 primary tests are unchanged and are scored once, after the amendment is frozen. Score the amendment's arms later; they stay clean because their specs are fixed before any formal result is read.
3. **Compliance:** OpenReview profiles; reciprocal-reviewer eligibility; draft the AI Disclosure Statement; recheck the ICML process update on December 15.
- **Gate G0:** the claim and G1 are agreed in writing, and the amendment receipt verifies, before the formal scorer runs. If they are not agreed by December 12, write the paper as a formal-task localization paper (G1, second row).

### Phase 1: E10 readout (as the jobs finish, about December 10–15; understand)
Run the frozen scorer once, after amendment 7 is frozen. Report all 18 tests, including CLUTRR's expected failure on endpoint 3, and the pre-specified MuSiQue routing comparison.

**What the frozen statistics are** (corrected December 8 evening):
- **Endpoint 4 (pointing):** tested on the **two-seed mean**; its lower bound must exceed chance by 25 points on a formal task, Holm-corrected. Per-seed pointing is shown as a stability check only.
- **Endpoint 5 (selective risk):** tested **per seed**; the upper bound must meet the target for both seeds.
- **Overlap:** for the abstract, require the two to hold on the **same** tasks, the ones the abstract names.

**Gate G1: the reviewer's editorial decision rule** (agreed before scoring; separate from the pre-registered tests and from any ICML requirement):

| Held-out outcome | Claim and expected verdict | Decision |
|---|---|---|
| Endpoints 4 and 5 hold on the **same** three or four formal tasks, with substantial coverage and a clear benefit over a simpler policy (structural refusal; Section 2b) | Formal-task reliability paper; **weak accept**, if 2a supports the account of where the benefit comes from | **GO (reliability)** |
| Endpoint 4 holds on several formal tasks; endpoint 5 fails, or passes only where structural refusal alone would (expected on MathGAP, CLUTRR and ProofWriter) | Narrower error-localization paper; **potential weak accept**. The evidence that decides it is 2h: how many failures the pointer helps diagnose, and how often fixing the flagged line repairs the answer | **GO (localization)**: remove "risk control" and "certified" wording except where MedCalc earns it |
| Endpoint 5 holds, but endpoint 4 holds on only one task, or only on a small, easy-to-label subset | **Weak reject for the current title.** A selective-prediction paper would need a clear coverage or cost advantage over a simpler confidence score | **STOP** for this title at ICML 2027. Options: a workshop paper on the shortcut and the negative results, or a later venue after adding a real-text formal task |
| 2a: the whole-program model localizes and ranks errors equally well at lower cost | Credit "executable intermediate lines expose useful confidence signals"; drop the claim that sentence-by-sentence generation is needed. Still a publishable empirical paper | **GO (empirical)**: retitle, and recommend the whole-program model to readers |

Endpoints 2 (against the task-specific translators) and 3 (against self-consistency) shape the wording, not the decision.

**The first results table** (format frozen in amendment 7(d)):
- **Localization funnel, per task:** total questions → wrong or refused → with a labelled error on the answer path → the system could point → correct pointers. Report hits per eligible case (pointer quality) **and** hits per total failure (how often it helps a user), with the case-specific chance rate and grouped intervals.
- **Selective answering, per seed:** the frozen target, accepted out of total, errors among accepted, and the upper risk bound. Put the code-only structural-refusal policy beside it, plus the descriptive stricter targets.
- **Cost and stability:**
  - the time of the second adapter's scoring pass against its pointing gain over own;
  - the self-consistency non-inferiority result beside the measured time of both;
  - per-seed pointing.

### Phase 2: the missing ablation and baselines (December 9 to January 3; understand)
Order matches the GPU priority. The second review's priority:
1. read E10 under its frozen rules;
2. give the next comparative training runs to the whole-program baseline (2a);
3. run the one-line repair on saved outputs (2h).

E8 (Gemma) is evidence about transfer; MuSiQue stays the stated boundary. No further MuSiQue work. E11 option 3's evaluation, already queued for tonight (about 1.3 A6000-hours), is reported as a co-training ablation in the appendix and gets no more GPU time.

| | Experiment | Where and cost | Gate |
|---|---|---|---|
| 2h | **One-line repair on the final version (new; highest value per hour).** For each eligible failure (wrong or refused, with a labelled error on the answer path), replace only the flagged line (cross, weakest path element, the frozen pointer) with its gold line and rerun the same executor. Compare with replacing one uniformly chosen eligible line (exact expectation over lines, not one draw). Report repairs per eligible failure and per total failure, with grouped intervals. Run on development panels first (both seeds), then on E10 after scoring, descriptive. Caption: "the experiment supplies the correct edit; it measures the value of knowing where to look" | CPU on saved outputs plus gold lines; 1–2 days including code | **G2h:** if flagged-line repair is well above random-line repair on at least the tasks where endpoint 4 holds, it is the paper's usefulness figure. If it is not above random, or helps only a small share of total failures, keep pointing as a diagnostic and lower the claim to "points above chance" |
| 2a | **Whole-program 0.8B on the same executor.** *Input and target:* the complete passage; the same gold typed lines in source order, each tagged with its source sentence id so every line can be scored and traced back; executed by the existing graph builder and code. *Fairness:* the same base model, training passages and wording exposure (including the 400 counterexample sentences in their passages), adapter capacity (rank 32, attention and MLP), seeds 17 and 2, and checkpoint rule. Budget declared in advance, with both optimizer updates and supervised tokens reported, since a passage and a sentence are different training units. *Output cap:* from development target lengths (for example the 99.5th percentile plus a margin), with truncation, malformed output and successful execution reported by depth. *Readout:* paired accuracy by task and depth; correct pointers per total failure; time per question; each system scores its own lines; localization also on the cases both systems got wrong. *Order:* MathGAP (controlled depth) and CLUTRR (the strongest repair evidence) first, then ProofWriter and MedCalc if the claim spans all four. *Status:* design locked in amendment 7 before formal scoring; otherwise labelled as designed after outcomes were seen | A6000 GPU 0 from December 9; about one B3 run per seed per task group, plus inference on development, then E10 | **G2:** *ties on short chains, but the per-sentence translator keeps accuracy or localization at depth:* the depth figure is the key Deep Learning result. *Ties on accuracy, but per-sentence makes one-line repair more effective (2h on both):* a Trustworthy ML result. *Ties on both and the whole-program model is cheaper:* recommend it to readers, retitle (G1, last row), and keep the reliability claim about executable typed lines |
| 2b | Other ways of combining line scores: weakest, mean, summed negative log-probability and whole-translation likelihood, each over the path and over all events. Reproduce the reviewer's path-against-all-events replay inside the repository. CPU, on saved scores; development first, then E10 | 1 day | **G3a:** if mean or summed negative log-probability is at least as good as weakest, drop "weakest-element" from the title and report the best combination as secondary. Report ranking (AURC) and localization (pointing) as **separate** questions. The graph may help a person find the consequential error even where it adds little to ranking |
| 2c | *Lower priority after the second review:* linear probe on translator hidden states (fit half to assessment half); three-seed ensemble once seed 3 is scored | A few GPU-hours | **G3b:** if the probe beats own probability by more than seed noise on two or more tasks, report it as the stronger cheap check, and soften "token probabilities suffice" to "cheap internal signals beat judges" |
| 2d | Seeds: final version seed 3 (development, then E10 descriptive); B3-CoT seed 2 | Already trained / one run | A third seed narrows intervals; no gate |
| 2e | E8, Gemma 3 1B (in progress): formal accuracy, own-probability AURC, pointing on MathGAP and MedCalc at least, plus Gemma B3 and B3-CoT | A40, about 200 GPU-hours available | **G4:** if the direction replicates, add a "second model family" paragraph; if not, it goes in the limitations |
| 2f | *Optional:* frozen 4B with program-aided prompting and the same executor (development, inference only) | V100 or Delta | If it is not done, take the 4B lead out of the abstract and captions |
| 2g | *Stretch, only if G1 is GO and 2a–2b are done by December 20:* one real-text formal task (a GSM8K-style set with gold programs, or TAT-QA/FinQA) | 2+ weeks | Kill it on December 28 if the translator is not above B3 on development data. Otherwise it waits for the rebuttal or the next venue |

### Phase 3: distill and write (December 22 to January 12; distill)
1. Rewrite around Section 4. The primary table is E10's endpoints in the Phase 1 format; development numbers support it.
   - Make the method's score equation E10's primary score: the plain minimum of the producing adapter's probability over the answer path, set to 0 when a path event failed in code. Name the combined product (Eq. 2 now) as a variant.
   - Keep the held-out MuSiQue loss in the main text as the boundary.
2. Abstract of 4–6 sentences; three contributions with no hedges; no internal names; one GPU type in the main text (V100, E10).
3. Related work at about 50–70 references, including every row of Section 5.
4. Figures:
   - E10 pointing against chance, with the localization funnel;
   - one-line repair: flagged line against a random line (2h);
   - risk–coverage with E10's certified operating points, with structural refusal alone marked on each curve;
   - accuracy by depth, pipeline against whole program (2a);
   - the shortcut repair.
5. Supplement: anonymized code, the E10 receipt with its verifier, the analysis scripts, and the data-generation seeds.
6. AI Disclosure Statement and impact statement.
- **Gate G5 (January 12), a cold read:** someone who has not seen the project reads only the abstract and introduction and states the main claim in one sentence. If they cannot, rewrite the introduction before the abstract deadline.

### Calendar

| Date (2026–27) | Milestone |
|---|---|
| Dec 9 (by about 1 pm) | Last E10 job expected. **Hold the formal scorer.** Agree G1; write and hash amendment 7(a)–(d) |
| Dec 9–10 | Amendment 7 frozen (`--verify` passes); then the one-time formal E10 scoring; G1. 2a data builder and training start on the A6000 (MathGAP and CLUTRR first) |
| Dec 10–12 | 2h one-line repair on development data (CPU); G2h on development; Phase 0 compliance; G0 |
| Dec 13–15 | 2h and 2b on E10 (descriptive, after scoring) |
| Dec 15 | Recheck the ICML process update |
| Dec 18 | 2b done; G3a. 2c only if time allows |
| Dec 22 | 2a development result for MathGAP and CLUTRR; G2. Writing starts in full |
| Dec 31 | OpenReview profiles (suggested deadline) |
| Jan 3 | E8 development readout (G4); 2a on E10 descriptive |
| Jan 8 | Submission site opens |
| Jan 12 | Writing freeze; G5 |
| **Jan 14** | **Abstract deadline (author list fixed)** |
| **Jan 22** | **Paper and supplement deadline, 11:59 pm AoE** |

The holiday week (December 24 to January 1) is the main schedule risk. Have 2a training and E8 running before December 23.

---

## 8. Autoresearch handoff

**Not for the main claims.** The `autoresearch` skill's own rules exclude them:
- one run here takes hours, not about 15 minutes;
- E10 is a one-shot confirmatory test that no loop may touch;
- a greedy keep/discard search over development panels is exactly the selection-after-seeing-results that W6 warns about.

**One candidate, after E10 is scored and only once the paper is written:** designing the selective-answering score on saved outputs. It is CPU-only, takes about 2 minutes per run, and has a mechanical metric. Draft `program.md` (the human edits it before any run):

```markdown
# program.md: score design on saved outputs (exploratory; post-E10)

Goal: a per-answer score, computed from saved per-element records, that lowers
selective risk on the formal tasks without hand-written task rules.

Metric (primary, lower is better): mean AURC over MathGAP, CLUTRR, ProofWriter
and MedCalc on the development FIT half, final version seeds 17 and 2 (full
denominator; unanswered = error; tied scores share their average error).
Secondary: pointing minus chance (higher is better); risk at 80% coverage.

Editable: experiments/10-unified/analysis/score_rules.py
  (one function: score(answer_record) -> float). Nothing else.

Locked judge (eval/, hashed in eval_hashes.txt): the fit/assessment group
split files, the AURC and pointing code taken from e3_uncertainty_pilot.py,
and the saved per-element records. Read-only.

Validation for keep/discard: FIT half only. The ASSESSMENT half is read once,
at the end, beside the hidden test.

Hidden test (read once, at the end): NEW fresh MathGAP and CLUTRR panels
generated under a new seed name (not E10's), translated by both seeds of the
final version; answer keys stored outside the repository, as for E10.

Noise floor: bootstrap SD of the baseline (own, weakest) AURC on the fit half;
keep only gains above 2 SD.

Budget: 40 iterations or 3 plateau restarts; under 2 minutes each, CPU.

Try: mean, k-th smallest, and summed negative log-probability over the path;
path lines against all lines; combining with structural flags (retry count,
graph-shape warnings); per-line-kind Platt calibration; minimum of own and cross.

Avoid: any rule keyed to a known wording ("to match", "lacks"); models with
more than ~1k parameters fitted on the fit half without cross-validation;
reading the assessment half or E10 data; changing the metric or the split.
```

A second candidate, for after submission: the translator's robustness to wording shift (metric: accuracy on held-out frames). It needs a short training proxy, under 15 minutes per run, before a loop is possible.

---

## 9. Questions for my co-author

1. Do we adopt the revised G1 rule (Section 7: the reviewer's four outcomes) **before** the formal E10 endpoints are scored? This includes:
   - pointing judged on the two-seed mean and risk per seed;
   - the two required to overlap on the tasks the abstract names;
   - selective answering credited only where it adds something beyond structural refusal.
2. Do we hold the formal scorer until amendment 7 is frozen, even if the last E10 job lands on December 9?
3. Contribution Type General with Trustworthy ML as the area, and the localization-first claim in Section 4?
4. Do we approve E10 amendment 7, all descriptive and frozen before formal scoring?
   - (a) the whole-program 0.8B design in 2a;
   - (b) score combinations, path against all events;
   - (c) the one-line repair intervention;
   - (d) the results-table format.
5. GPU priority: 2a first (MathGAP and CLUTRR), then the final version's seed 3 and E8. E11 option 3 stops after tonight's queued evaluation, and there is no further MuSiQue work.
6. Who writes what: the abstract and introduction rewrite, or the related work (from the 116-paper map plus Section 5)?
7. Which of us is an eligible reciprocal reviewer? Are both OpenReview profiles ready?


**Added December 10:**

8. **Run the final version's third seed on the held-out panels?** It costs about 6 V100 jobs, a few hours. It would show whether the weaker unseen-frame transfer seen on development data also appears on fresh passages. If not run, the paper keeps the held-out frame claim to seeds 17 and 2, as it does now.
9. **Drop 2g (a real-text formal task) for this submission?** The reviewers' main remaining objection is that MedCalc is the only real-text formal task. That cannot be fixed responsibly before January 22.
10. **Gemma: add Learn-then-Test (CPU, saved outputs) and self-consistency (GPU sampling, a few A6000 hours)?** Or keep Gemma as an accuracy and pointing replication with these stated as not run? A second Gemma seed is not needed by the E8 rule: no headline comparison is close.

---

## 10. What became of the December 2 plan

| December 2 item | Outcome |
|---|---|
| Two-seed cross-scoring (`Lb_0.8b`) as the primary check | **Superseded.** The second seed changes AURC by at most 0.005. The producing adapter's own probability is primary in E10, and cross is used for pointing |
| Drop retrieval widening on MuSiQue | Done, and it held |
| Gate 1: restore MathGAP's loose wordings (P1) | **Passed** through polarity counterexamples (final version 94.6% and 88.8% over two seeds). The action-field version failed as a fix (it copied "more"). Per-task adapters were not needed |
| Gate 2: MuSiQue above the frozen 4B (P2) | **Failed.** E1 scored 41.6% on development data; on held-out data a same-size whole-question fine-tune beats the pipeline by 8.0 points. MuSiQue is now the paper's boundary |
| Gate 3: verification frontier | Held: judges and self-review lose to token probability. The credit moved from the second seed to token probability in general |
| P3: representation × scope with at least 128 worlds | Done (E9): action fields +33.2 points, window −11.3, no clear interaction |
| 2WikiMultiHopQA stretch | Done (E7): the pipeline (78.2%) ties a hop-trained whole-question fine-tune (79.2%) |
| B4 post-hoc claim graph (CGRiC-style) | Done: AUROC 0.48–0.58, below the 4B's own whole-output score |
| B5 formal-only pipeline | Done: 0.0–2.4 points behind; the path-matched code-only control is 0.0–0.9 behind |
| Topological early stopping | Not implemented, and removed from the claims |
| Gate 4: fresh pre-registered U3 test | Became E10: frozen December 7, running blind |
| Title "Constructive Hybrid-Graph Decomposition…" | Replaced. The hybrid execution is barely used on formal tasks (W2) |

---

## Sources

- ICML 2027 [Call for Papers](https://icml.cc/Conferences/2027/CallForPapers), [Dates](https://icml.cc/Conferences/2027/Dates), [Contribution Types](https://icml.cc/Conferences/2027/ContributionTypes), [Reviewer Instructions](https://icml.cc/Conferences/2027/ReviewerInstructions), [Author Instructions](https://icml.cc/Conferences/2027/AuthorInstructions), [Use of Generative AI by Authors](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors), [New Peer Review Policies for ICML 2027](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/)
- [CGRiC (PMLR v306)](https://proceedings.mlr.press/v306/shihab26a.html)
- [Conformal factuality (arXiv 2402.10978)](https://arxiv.org/html/2402.10978v1)
- [Claim-conditioned probability (arXiv 2403.04696)](https://arxiv.org/pdf/2403.04696)
- [TokUR (arXiv 2505.11737)](https://arxiv.org/pdf/2505.11737)
- [Embedding perturbation (arXiv 2602.02427)](https://arxiv.org/html/2602.02427v2)
- [Generative PRM (arXiv 2502.11250)](https://web3.arxiv.org/pdf/2502.11250)
- [ProcessBench (arXiv 2412.06559)](https://arxiv.org/pdf/2412.06559)
- [PaD (arXiv 2305.13888)](https://arxiv.org/pdf/2305.13888)
- [Agent Distillation (arXiv 2505.17612)](https://arxiv.org/html/2505.17612v1)
- [Thatikonda et al. (arXiv 2601.09446)](https://arxiv.org/html/2601.09446v1)
- [arXiv 2607.14149](https://www.alphaxiv.org/abs/2607.14149.md)
- [Symbolic Working Memory (arXiv 2408.13654)](https://arxiv.org/pdf/2408.13654)
