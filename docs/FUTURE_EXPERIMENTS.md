# Remaining experiments for the ICML 2027 paper

**December 10, 2026, 3:30 pm PST.** The decision is to proceed with a localization paper. The next result to collect is the second held-out seed for the whole-passage translator (2a). It tests whether sentence-level generation retains its accuracy advantage on longer, more loosely worded inputs. The usefulness of the error pointer has a separate test, already complete: how often supplying one correct translation repairs a failed answer. Selective answering is a supported contribution on MedCalc, where confidence scoring improves on structural refusal. [Updated feedback and decisions](NEXT_STEP_FEEDBACK_DRAFT.md#7-plan-with-gates-december-8-to-january-22)

## Next readout · Whole-passage translation, seed 2

The two development seeds and held-out seed 17 are scored. The seed-2 MathGAP and CLUTRR jobs were submitted on V100. At this update, the saved held-out readout contains seed 17 only. [Job specification](../experiments/10-unified/specs/e10-descriptive-e2a-s2-2026-12-10.json) · [Seed-17 readout](../experiments/10-unified/results/e10_e2a_readout.json)

1. Once both seed-2 outputs are available, run the descriptive comparison from the repository root with `PYTHONPATH=src .venv/bin/python experiments/10-unified/analysis/e10_e2a_readout.py --seeds 17 2`. The script checks that both systems cover the same question IDs and writes a separate two-seed result. [Readout script](../experiments/10-unified/analysis/e10_e2a_readout.py)
2. Report same-seed paired differences and the two-seed mean with grouped 95% intervals. Show accuracy by MathGAP depth and wording, and by CLUTRR story length. Include output lengths, truncations and malformed outputs. Held-out seed 17 gives sentence-level gains of **13.7 points on MathGAP** and **17.9 on CLUTRR**. The development gaps are small at depth 8 and on the plainest wording. Depth, wording and output length vary together, so the observed pattern supports a descriptive claim on these two tasks. [Development comparison](../experiments/10-unified/results/e2a_dev_readout.json)
3. Report answer ranking, correct pointers per eligible failure and per total failure. For the comparison on questions both systems missed, use each system’s own line score and the same gold-edit procedure. Give the paired repair difference and its interval. Report generation time and the second adapter’s scoring time separately. This distinguishes the cost of local generation from the cost of cross-scoring.
4. Put the final two-seed numbers in the main-text comparison and appendix table, including any seed disagreement. An appendix depth figure is optional. Extending 2a to ProofWriter or MedCalc would serve a broader architecture claim than the one in this submission. [Third-review decisions](NEXT_STEP_FEEDBACK_DRAFT.md#2c-third-review-december-10-checked-against-the-results)

## Decisions for the co-authors

| Item | Decision and scope |
|---|---|
| **2d · Qwen seed 3 on held-out panels** | Decide whether to spend about six V100 jobs, a few hours, to test the wording result on fresh passages. On development, seed 3 reads the targeted construction correctly 99.5% of the time, but scores 74.9% and 81.9% on two unseen frames. If run, use the selected checkpoint and existing evaluation, report results by frame and depth, and label the third seed descriptive. Otherwise keep held-out claims to seeds 17 and 2. [Three-seed results](../experiments/10-unified/results/e2d_three_seed_readout.json) **Scheduled (December 10, 4:05 pm; user):** three V100 jobs, `e10-1g-hybrid-s3-{rules,qh,kc}`. They use the commands and layout of seeds 17 and 2, cross-scored by seed 2. The specs and hashes were recorded before any output existed in [`e10-descriptive-s3-2026-12-10.json`](../experiments/10-unified/specs/e10-descriptive-s3-2026-12-10.json). Expected about 6–8 pm if the jobs start soon. Watcher `followup-tasks-62`. Readout: per task, then MathGAP by depth, wording and base against held-out-frame passages, paired with seeds 17 and 2. There is no certified cutoff for seed 3. |
| **2e / E8 · Gemma uncertainty** | Decide separately on Learn-then-Test calibration (CPU, saved development outputs) and eight-sample self-consistency (a few A6000 hours). The first asks what coverage meets each risk target. The second asks whether own-score ranking is competitive with sampling on the same answers. The existing one-seed development replication covers accuracy and own-score pointing. The E8 rule calls for a second seed only for a close headline comparison. [Gemma readout](../experiments/10-unified/results/e8_gemma_readout.json) **Scheduled (December 10, 4:10 pm; user):** `e8-gemma-sc-a6000-1` on A6000 GPU 0. It runs 8-sample self-consistency and P(True) on the Gemma pipeline's fixed development answers (checkpoint 7,500), all five tasks, using the Qwen E3 protocol with Gemma's config. The code is an E8 overlay of `e3_uncertainty_pilot.py`, adding `--config`/`--model` and summarizing only the scores the run has; it was smoke-tested on the Mac. About 11–12 hours, ending about 4–5 am December 11. Built by [`make_e8_sc_specs.py`](../experiments/10-unified/specs/make_e8_sc_specs.py); watcher `followup-tasks-62`. Learn-then-Test follows on the Mac from the same outputs. |
| **2g · Another real-text formal task** | The feedback recommends deferring this until after submission. MedCalc is the only real-text formal task in the current study. Keep that limitation explicit. |
| **2c and 2f · Lower-priority controls** | The hidden-state probe and three-seed ensemble (2c) and the frozen 4B with program-aided prompting (2f) are unstarted. Leave them outside the submission queue unless a retained claim requires one. |

After the 2a readout, direct new compute only to an agreed reviewer-facing question. Score-search experiments and a new wording-robustness study belong to the later exploratory plan. [Open co-author questions](NEXT_STEP_FEEDBACK_DRAFT.md#9-questions-for-my-co-author) · [Exploratory plan](NEXT_STEP_FEEDBACK_DRAFT.md#8-autoresearch-handoff)

## Completed evidence to carry into the paper

| Study | Result and scope |
|---|---|
| **E10 · Frozen held-out evaluation** | All 20 tests passed under the frozen scorer. The CLUTRR path-only chance sensitivity gives +33.2 points [23.8, 42.8], with Holm-adjusted *p* = 0.0445. Its interval crosses the 25-point margin. The scored policy brings MedCalc risk from roughly 19–20% to 3–5% at 58–67% coverage. Structural refusal alone meets the registered targets on the other three formal tasks. [Primary results](../experiments/10-unified/results/e10_primary.json) · [Sensitivity](../experiments/10-unified/results/e10_pointing_path_chance.json) · [Risk and coverage](../experiments/10-unified/results/e10_tables.md) |
| **2h · One-line repair** | In the held-out descriptive analysis, replacing the least-confident translated line with gold repairs **38–73% of all failures**, versus **3–15%** for a random eligible line. On CLUTRR the frozen pointer often names a failed graph check. Following it repairs fewer failures than random replacement. The intervention supplies the correct edit. [Repair results](../experiments/10-unified/results/e2h_repair_e10_cross.json) |
| **2b · Ranking rules** | Simpler combinations of line probabilities rank answers comparably on most formal tasks. Keep the weakest-line claim specific to localization. [Held-out score comparison](../experiments/10-unified/results/e2b_scores_e10.json) |
| **3b and 2d · Formal baselines** | Both seeds of the direct and reasoning-trained whole-question controls are scored on development and held-out data. The final pipeline gains 6.0–63.6 points over direct answers across the four held-out formal tasks. The archived formal-only system is within 1.1 points. Use same-seed pairs and paired two-seed means. [Formal system comparisons](../experiments/10-unified/results/e10_formal_systems.json) |
| **E8 · Transfer to Gemma 3 1B** | On development data, the pipeline beats Gemma’s own whole-question controls by 53–91 points on MathGAP and MedCalc. The Gemma translator trained on A40. The solver, controls and comparative evaluation ran on A6000. The five-task pointing results use the producing adapter’s score on one seed. [Gemma results](../experiments/10-unified/results/e8_gemma_readout.json) |
| **Reading controls, E11 and E13** | Whole-question reasoning is more accurate on held-out MuSiQue and 2WikiMultiHopQA. The held-out MuSiQue routing comparison shows no clear advantage over the 4B alone. Keep E11 co-training and E13 MedCalc rereading as completed development ablations. E13’s assessment gains were small, with intervals reaching zero on both seeds. [Reading controls](../experiments/10-unified/results/e10_reading_controls.json) · [E11 report](REPORT.md) · [E13 reread](../experiments/10-unified/results/medcalc_reread.json) |

## Submission handoff

Target December 10–11 for the two-seed 2a readout. The main text already includes the December 10 development and seed-17 results. Switch to the ICML 2027 style, check the eight-page body and existing AI Disclosure Statement, and package the anonymized analyses with the [freeze receipt](../experiments/10-unified/e10/freeze.json) and [amendment-log correction](../experiments/10-unified/e10/amendment-log-correction-2026-12-09.json). The correction records that the descriptive MuSiQue 3b result had been read before amendments 4–7 and before formal E10 scoring.

Recheck the process update December 15. Confirm OpenReview profiles by December 31 and reciprocal-reviewer eligibility. The submission site opens January 8. Schedule the cold read and writing freeze for January 12, the abstract for January 14, and the paper and supplement for January 22. [Submission checklist and calendar](NEXT_STEP_FEEDBACK_DRAFT.md#3-submission-compliance-icml-2027)

## Earlier experiment designs and run notes

<details>
<summary>December 8 plan and interim implementation notes, superseded by the December 10 status above</summary>

## E10 · Held-out localization, ranking and selective risk

**Before scoring.** Hold the formal scorer until the co-authors agree on the editorial decision rule below and the freeze verifier passes. Proposed amendment 7 records four descriptive additions under endpoint 3b: (a) the whole-passage training and checkpoint specification, (b) the score formulas and event sets, (c) the repair intervention and eligible lines, and (d) the table denominators, stricter risk targets and timing comparisons. Record the specs and hashes before reading formal outcomes. [Frozen protocol](E10_PREREGISTRATION.md) · [Freeze verifier](../experiments/10-unified/analysis/e10_freeze.py)

**Primary analysis.** Use the final Qwen3.5-0.8B translator, seeds 17 and 2, on V100 for the formal tasks. Use the selected greedy reading pipeline for MuSiQue. Apply the registered Holm correction to the family of 18 tests in endpoints 2–5 plus the two 2WikiMultiHopQA tests specified for the E7 addendum. Use grouped intervals so renderings of one MathGAP problem, questions about one ProofWriter theory, and repeated questions from one source note or reading group stay together. Keep refusals and truncated answers in the full denominator.

| Frozen endpoint | Statistic and decision |
|---|---|
| 2 · Translation accuracy | For each formal task, the lower 95% bound on final minus task-specific translator accuracy must exceed −2 percentage points. Both use the same executor. |
| 3 · Answer ranking | Rank the same answers by the primary score and by eight-sample self-consistency. The upper bound on the difference in area under the risk–coverage curve (AURC, lower is better) must be below 0.01 on formal tasks or 0.02 on MuSiQue. Use the producing adapter’s weakest-element probability on formal tasks and the final hop’s probability on reading tasks. |
| 4 · Error localization | Point to the weakest path element using both adapters. Test the **two-seed mean** of the hit rate minus case-specific chance. Its lower bound must exceed **25 percentage points** on each formal task and **zero** on MuSiQue. Show per-seed pointing as a stability check. |
| 5 · Selective risk | Apply each seed’s frozen development cutoff. The upper 95% bound on error among accepted answers must meet the target **for both seeds**: **10% on CLUTRR**, **20% on MathGAP, ProofWriter and MedCalc**. MuSiQue has no certified development cutoff. |

**First results table.** Give each task its own row or panel. Show what happens to a failed question and what the extra scoring pass buys.

- **Localization:** count all questions, wrong or refused answers, failures with a labelled error on the answer path, failures with a usable pointer, and correct pointers. Report hits per eligible failure and per total failure, with the case-specific chance rate and grouped intervals.
- **Selective answering:** for each seed, give the target, accepted count out of total, errors among accepted answers and the upper risk bound. Beside it, show the code-only policy that accepts structurally valid, code-executed paths from the same translations. Report attained risk and coverage at descriptive 1% and 2% targets and the difference in coverage at matched attainable risk. Mark unattainable points. On V100 development CLUTRR, structural refusal alone gave 2.2% risk at 85.9% coverage for seed 17. The comparison shows whether the score buys anything at the 10% target. [Matched code-only control](../experiments/10-unified/analysis/e10_code_only_control.py)
- **Cost:** compare the producing adapter’s pointer with the two-adapter pointer and report the second pass’s time and pointing gain. Put self-consistency’s ranking result beside both methods’ measured time. For system comparisons, report full accuracy, errors, risk at attainable 20%, 50% and 80% coverage, calls, tokens and end-to-end time per question on the same hardware. Use paired 95% intervals for comparisons on shared items.

**Reading and system controls.** Report the direct-answer and reasoning-trained 0.8B controls, the archived whole-translation rejection baseline and the path-matched code-only control under endpoint 3b. For MuSiQue, finish endpoint 1 against frozen 4B reasoning at 8,192 tokens and the prespecified routing comparison. Apply the development-fitted “match 4B” and “best” thresholds to the 641 held-out questions, routing from the pipeline, direct-answer model or hop-trained whole-question model. Compare each with the 4B alone and with the other routes across the 322 connected groups. For 2WikiMultiHopQA, freeze the E7 addendum before its inference and report ranking and pointing beside the matched whole-question model, including eligible errors for each. Keep the held-out MuSiQue loss in the main results as the limit on the reading claim. [Routing analysis](../experiments/10-unified/analysis/musique_deferral.py) · [E7 panel design](../experiments/10-unified/analysis/make_e7_heldout.py)

## 2a · Does sentence-by-sentence translation help?

The baseline gets the complete passage in one call and generates the same gold typed lines, in source order, each with its source sentence ID. Both systems feed their lines to the existing graph builder and executor. This gives the whole-passage model the same tools and makes its line probabilities available for pointing.

1. **Match training exposure.** Use the same base model, rank-32 attention and MLP adapters, training passages and wordings, including the 400 MathGAP counterexamples. Use seeds 17 and 2 and the same checkpoint-selection rule. Declare the budget before training and report both optimizer updates and supervised tokens. A sentence example and a passage example contain different amounts of supervision.
2. **Set a realistic output cap.** Choose the cap from development target lengths and record it before held-out inference. By depth, count truncated generations, malformed outputs and successfully executed programs.
3. **Compare both systems on the same cases.** Report paired accuracy by task and depth, AURC, correct pointers per total failure and end-to-end time per question. Let each system score its own lines. Compare pointing on failures shared by both systems as well as on each system’s full set of failures.
4. **Start with MathGAP and CLUTRR.** MathGAP varies depth by construction. CLUTRR has the strongest historical repair result. Run development first, then the descriptive E10 comparison. Budget roughly one whole-question training run per seed per task group, plus inference.

**Held-out (E10) runs submitted (December 9, 4:20 pm; V100; descriptive, specified after the primary scoring).** Built by [`make_e10_descriptive_specs.py`](../experiments/10-unified/specs/make_e10_descriptive_specs.py). Specs, adapters and analyses were hashed in `experiments/10-unified/specs/e10-descriptive-2026-12-09.json` before any output existed.
- `e10-e2a-s17-{quantity,kinship}`: 2a seed 17 (selected ck1000) on the held-out MathGAP and CLUTRR panels. Same solver, cap and `--reject-caps` as the development runs.
- `e10-1g-b3cot-s2-*`: B3-CoT seed 2 on the held-out formal panels, with seed 17's commands and job layout.
- Seed 2 of 2a follows once its development selection finishes on the A6000. Watcher `followup-tasks-60`.

**Readout note (December 9, review).** The longest whole-passage target in training is 189 tokens, against 1,309 in development. Report accuracy, truncation and malformed outputs by target length as well as depth. If the whole-passage translator fails only beyond its training lengths, the supported claim is about length extrapolation, not sentence-level translation as such. If it matches the per-sentence translator, the contribution is the confidence signal of executable typed lines. The per-sentence translator's own weak point belongs beside it: at 32 updates in wording F2, held-out accuracy is 67% and 44%, against 98% and 91% in F1.

**Two-seed readout (December 10; REPORT 11.62).** Development, A6000 (seed 17 at 1,000 updates, seed 2 at 2,000; same executor and solver), against the final version of the same seed:
- **MathGAP −10.6 (−12.6 to −8.6) and CLUTRR −19.8 (−22.4 to −17.3).**
- **The gap grows with depth and length.** MathGAP: depth 8 −2.6, depth 32 −25.0; wording F0 +0.2, F2 −21.2. CLUTRR long stories −38.0.
- **No truncation.** No MathGAP output reached the cap, and malformed outputs are rare.
- **Held-out, seed 17:** −13.7 and −17.9, the same shape. Seed 2's held-out jobs ran on December 10 (watcher `followup-tasks-61`).
- **Reading:** sentence-level translation holds up on outputs 3–7 times longer than the training targets and on reworded comparisons, and the whole-passage translator does not. Its own-score AURC is 2–4 times worse.

**Built, recorded and queued (December 8, evening).** Design hashed as amendment 7, part (a) (7:56 pm, before any formal held-out outcome was read). Both seeds are queued on A6000 GPU 0, after the final version's seed 3 scoring and the E11 option 3 evaluation: seed 17 runs about midnight to 6 am December 9, seed 2 about 6 am to noon. A watcher fetches each when it finishes.
- **Code and data:**
  - [`e2a/whole_passage.py`](../experiments/10-unified/e2a/whole_passage.py): prompt, target, output splitter, and a wrapper that feeds the split lines to the frozen `unified_eval.pipeline` unchanged.
  - [`make_e2a_whole.py`](../experiments/10-unified/analysis/make_e2a_whole.py), which writes `runs/local/future-e2a`.
  - [`make_e2a_specs.py`](../experiments/10-unified/specs/make_e2a_specs.py): runs `e2a-whole-s17-a6000-1` and `e2a-whole-s2-a6000-1`.
- **Data:** all 1,024 MathGAP training passages, with all 400 polarity rewordings applied, and the 2,000 CLUTRR training stories.
- **Budget:** 4,000 updates (the final version's per-task share, 2,000 each), otherwise the final version's recipe. Checkpoints at 500, 1,000, 2,000 and 3,000 updates and the final adapter, chosen by `select-checkpoint`.
- **Supervised target tokens per pass:**

  | Task | Whole passage | Sentence mixture |
  |---|---|---|
  | MathGAP | 118k | 79k |
  | CLUTRR | 111k | 81k |

- **Output cap:** 1,664 tokens (1.25 × the longest development target). Each sentence's score is the mean of its lines' token log-probabilities.
- **Checks:**
  - All 1,860 development passages round-trip exactly through the splitter, and every gold passage parses to a valid graph.
  - Training and evaluation ran locally as smoke tests.
- **Length gap:** the training passages are short (longest target 189 tokens), while development targets reach 1,309 tokens at MathGAP depth 32. The whole-passage model must write outputs about 7 times longer than any it was trained on. Report accuracy and truncation by depth with that in mind.
- **Cost:** about 3 h of training (from the final version's 2.6 s per update) plus five checkpoint evaluations, about 5–6 A6000-hours per seed.

If local generation retains accuracy or localization as chains deepen, show the paired difference by depth. If accuracy ties, run the repair intervention on both systems. If the whole-passage model matches ranking and pointing at lower cost, recommend it and credit the executable typed lines for exposing the errors.

## 2h · Does correcting the flagged line fix the answer?

An earlier mixed-size CLUTRR system recovered 55% of 141 wrong answers when given the correct translation for the flagged sentence. Repeat that test on the final 0.8B system. Use both seeds’ saved formal-task outputs on CPU. Start with development, then apply the design recorded in amendment 7 to E10 as a descriptive analysis. Allow one to two days for implementation and analysis.

- Start from each wrong or refused answer with a labelled on-path error. Map the frozen two-adapter pointer to its source line. Record failures with no usable or replaceable line so their share remains visible.
- Replace just the pointed line with its gold translation, rebuild the graph and rerun the same executor. For the comparison, replace each eligible source line in turn, one at a time. Average those repair outcomes within the question to get the **exact** success rate for a uniformly chosen line.
- Report the paired difference with grouped intervals, repairs per eligible failure and repairs per total failure. The intervention supplies the correct edit. It measures the value of choosing where to look. A material advantage over random replacement on the tasks that pass endpoint 4 supports a usefulness claim. If few total failures benefit, report the pointer’s diagnostic accuracy and its limited reach.

**Built; development result (December 8, evening; V100 development outputs, both seeds; exploratory).**

Code: [`e2h_repair.py`](../experiments/10-unified/analysis/e2h_repair.py); results in `results/e2h_repair_dev_{cross,own}.json`. The rerun is exact: an unchanged rerun reproduces every saved answer (0 mismatches).

Most CLUTRR failures, and 30–42 MathGAP failures per seed, are refusals at the graph-shape check. Every line parsed, the graph did not connect, and the frozen pointer then names the graph check, not a sentence. E10's pointing test leaves these cases out, so on CLUTRR it reaches few failures.

Repairs per failure from replacing one line with gold (cross score):

| Task | Frozen pointer mapped to a line | Weakest translated line | Random line | Best single line (ceiling) |
|---|---|---|---|---|
| MathGAP | 37–52% | 81–83% | 3% | 86–94% |
| CLUTRR | 8–10% (below random) | 42% | 13–14% | 91–96% |
| ProofWriter | 49–65% | same | 22–29% | 91–93% |
| MedCalc | 36–39% | 39% | 17–19% | 85% |

- The weakest-line rule ignores structural flags. It beats random on every task (two-seed differences +0.79, +0.29, +0.32, +0.21, all intervals above zero). The producing adapter's own score gives the same pattern, slightly lower.
- So the usable "which sentence to inspect" result is the weakest translated line, not the frozen pointer.
- The weakest-line rule was chosen after seeing development data. **Recorded as amendment 7, part (c)** (December 8, before any formal held-out outcome was read), so its E10 readout counts as specified in advance. It stays descriptive and runs only after the primary scoring.
- The earlier mixed-size CLUTRR result (55% of 141) compares with 42% here.

## 2b · Which line scores help rank answers?

Reproduce the earlier path-versus-all-events comparison in the repository using saved development predictions from both seeds. Hold answers, refusals, ties and assessment groups fixed. Compare the minimum, mean, summed negative log-probability and whole-translation likelihood over two sets of events: those on the answer path and all events. Record the normalization for each formula. Budget about one CPU day, then repeat descriptively on E10. [Existing ranking analysis](../experiments/10-unified/analysis/e3_final_version.py)

First reproduce the published AURC for the producing adapter’s minimum. The implemented formal score is the minimum over scored path elements, with zero for a failed code event. The product of the weakest translation and execution scores is a separate variant. Report paired AURC differences, error counts and risk at fixed coverage. Report pointing separately. If simpler aggregations rank equally well, limit the weakest-element claim to the localization evidence.

**Built; development result (December 8, evening; A6000 assessment halves, both seeds; exploratory). Recorded as amendment 7, part (b)** (before any formal held-out outcome was read); descriptive on E10 after the primary scoring.

Code: [`e2b_scores.py`](../experiments/10-unified/analysis/e2b_scores.py); results in `results/e2b_scores_dev.json`. It reproduces E3's published own AURC exactly on all ten task and seed combinations. Rules compared: minimum, mean, product (the summed negative log-probability), geometric mean and token-weighted whole-translation likelihood. Each uses own and cross scores, over the answer path and over all events, with the frozen zero rule. Each is compared with E10's primary score (own, path, minimum) as a two-seed paired AURC difference.

- **Formal tasks: ranking hardly depends on the combination rule.** Every rule is within about 0.006 AURC of the minimum, and most intervals include zero.
  - The exceptions are small. On MathGAP, mean, geometric mean and token likelihood are slightly worse (+0.001). On CLUTRR, token likelihood is slightly better (−0.006). Cross minimum beats own minimum on MathGAP (−0.0024).
- **Path against all events:** on ProofWriter, restricting to the path helps (all-event minimum +0.0022, interval [0.0000, 0.0055]). On MedCalc the two sets are identical. This matches the second reviewer's replay.
- **MuSiQue:** mean and geometric mean rank better than the minimum (−0.016, intervals below zero). Token likelihood is much worse (+0.16). The final hop, E10's MuSiQue score, is −0.034 (interval includes zero).
- **Pointing** (only a minimum names an element): path and all events point at the same elements, and cross points better than own. Assessment halves have few eligible failures (seed 17: 7, 13, 42, 45 on the four formal tasks).
- **G3a:** simpler rules rank as well as the minimum on three of the four formal tasks. The paper should therefore claim the weakest element for localization (2h, endpoint 4), not as a better ranking rule. Drop "weakest-element" from any ranking claim or the title.

## Replication, queued work and optional runs

| Item | Run and decision |
|---|---|
| **2d · Seed checks** | Finish development scoring and the wording audit for the already-trained third seed of the final translator. Report its E10 result descriptively. Add seed 2 for the whole-question reasoning-trained baseline (B3-CoT). Show the spread across seeds. **December 10 (REPORT 11.62):**<br>• Third seed scored on development: "to match" 99.5%, but two held-out frames only 74.9% and 81.9% (seeds 17 and 2: 95–99%). MathGAP across seeds is 87.4–94.6%; the other tasks are within 2.5 points.<br>• B3-CoT seed 2 scored on development and held-out; its two held-out seeds are within 3 points.<br>• **Still open:** the third seed's E10 held-out run on the V100 (not yet built). |
| **2e / E8 · Gemma transfer** | Finish the Gemma 3 1B translator/solver evaluation on A40. Measure formal accuracy, own-score AURC and pointing on at least MathGAP and MedCalc. Include Gemma direct-answer and reasoning-trained whole-question controls. Claim transfer only for findings that repeat. |
| **E13 · MedCalc parameter reread** | Finish the queued A40 run on the 548 development questions. For each seed, reread the least-confident parameter with the peer adapter, the MedCalc specialist and four same-model samples. Select the rule on fit groups under the two-repairs-per-damage criterion. Report assessment repairs, damages, cost and the gold-value ceiling. This measures actual model repair alongside 2h’s gold-edit experiment. [Reread analysis](../experiments/10-unified/analysis/medcalc_reread.py) |
| **E11 · Existing MuSiQue run** | Report the already-queued option 3 evaluation as a parent/child co-training ablation in the appendix. Close this line of training after that evaluation. |
| **2c · Lower-priority confidence baselines** | Fit a linear probe on translator hidden states using development fit groups and evaluate on assessment groups. Compare with the producing adapter and a three-seed ensemble once seed 3 is scored. If the probe beats own probability beyond seed variation on at least two tasks, report it as the stronger cheap check. |
| **2f · Optional 4B tool baseline** | Give the frozen 4B program-aided prompting and the same executor on development data. Use it if the paper retains a headline comparison with the larger model. |
| **2g · Conditional real-text task** | Start one formal task with gold programs, such as TAT-QA or FinQA, only if the decision below supports submission and 2a–2b finish by December 20. Stop on December 28 if the translator has yet to beat the matched direct-answer baseline on development data. |

</details>

<details>
<summary>December 2–8 working notes for E1–E11 and E13, including completed runs and superseded priorities</summary>

**Names (December 6):** *first version* (formerly U1: shared 0.8B translator, rank 16 on attention), *rank-32 version* (formerly E2-b: rank 32 on attention and MLP), *final version* (formerly E2-d: the rank-32 version trained with 400 reworded MathGAP sentences; the E10 recipe) and *action-field version* (formerly E2-a, a diagnostic). Run folders keep the old codes; see [REPORT.md](REPORT.md#how-this-report-is-organised).

**Date:** December 2, 2026. **Companion to:** [PAPER_OUTLINE.md](PAPER_OUTLINE.md) (the paper these experiments serve), [NEXT_STEP_FEEDBACK_DRAFT.md](NEXT_STEP_FEEDBACK_DRAFT.md) (the merged plan), [REPORT.md](REPORT.md) (every result so far).

The primary question is whether an all-0.8B system can localize errors and improve selective answering over matched 0.8B controls. E1–E9 retain their development protocols and history below. The current priorities reflect the results available on December 5.

## Conventions for every experiment

- **Development before confirmation.** E1–E9 use development data and choose settings. Nothing is claimed from them alone. E10 is pre-registered: settings, thresholds, code and data hashes are frozen before any held-out output exists.
- **One GPU type per comparison.** Every arm of one table runs on the same accelerator, dtype and inference settings.
- **Units and intervals.** Bootstrap over whole problems: MathGAP renderings of one problem, ProofWriter questions of one theory and paired worlds of one generator seed are resampled together. Intervals are paired 95% where arms share items.
- **Honest denominators.** Failed graphs (`no_chain`, `bad_reference`), unparsable outputs, caps and early stops count as unanswered or wrong at full coverage.
- **Training data.** Gold or code-made data only (option (b)). No adapter is trained on our own model outputs, except where an experiment names a mined-error arm explicitly.
- **Repair accounting.** Any step that changes an earlier output reports how many items it repaired and how many it damaged. A policy that damages more than it repairs is not adopted.
- **Cost.** Report input and output tokens, calls, scoring passes (both adapters of two-seed cross-scoring count) and wall time per item.
- **Seeds.** E10 uses the selected the final version seeds 17 and 2 and records the training seeds available for every control. E8 adds cross-family and seed replication.

## Priority and dependencies

| Order | Experiment | Next decision |
|---|---|---|
| 1 | E3/E5 on the final version | Use the two selected 0.8B seeds and the ProofWriter all-theory rule. Compare own, cross, and self-consistency on the same answers. Select operating points on development groups and report observed error and coverage. |
| 2 | E4 controls and E10 freeze | Pair the formal pipeline with code-only execution under the same parse and retry rules. Record whole-question controls and output caps, finalize the grouped held-out panels, and lock checkpoints, thresholds, and analysis hashes. |
| 3 | E10 formal confirmation | Test fresh MathGAP wording, paired accuracy against task-specific translators, localization with full eligibility counts, and risk at matched coverage. |
| In parallel | E1-d and E7 | Finish the matched 0.8B MuSiQue control. Confirm the 2Wiki boundary with same-GPU B3-CoT and pipeline comparisons, including whole-output scores and hop pointing. |
| After E10 setup | E8 | Test whether the formal and scoring findings replicate in a second sub-1B family. |
| Secondary | Larger-model benchmarks, MuSiQue routing, E6, E9 | Report token-cap sensitivity, mixed-size deployment costs, and offline early-stop or representation diagnostics within their measured scope. |

E10's freeze depends on development decisions for the reported arms, calibration, and the recorded controls. E8 and the extended frozen 4B benchmark are independent.

---

## E1. MuSiQue: testing the 0.8B pipeline on harder multi-hop QA

**Question.** Does constructive hop decomposition help relative to a matched whole-question 0.8B on a task that requires learned reading? The original development gate compared the pipeline with a frozen 4B reasoning-first benchmark. The frozen 4B scores 46.0% exact match on the 500-question dev sample, but **48.8% on the 250-question assessment half** that E1 reports on (43.2% on the fit half; V100 run `u1-baselines-c-1`). The assessment half is easier for every system (first version's full-epoch pair: 42.0% against 35.6% on the fit half), so the bar is the 4B on the same half, never the 500-question 46.0%.

**Why it matters.** E1 tests whether the formal-task findings extend to harder reading. The unified pipeline answers 34.6% at the selected checkpoints and 38.8% with the full-epoch pair. E1-d trains the direct-answer control. A structural claim against reasoning-trained models would also require a matched 0.8B trained on MuSiQue gold hop traces before the answer. The development controls locate the loss:
- the gold decomposition adds 5.6 points (to 44.4%);
- gold answers to earlier hops add another 11.8 (to 56.2%);
- a guaranteed supporting paragraph adds 1.0 (to 57.2%);
- giving each hop all paragraphs instead of the top ten adds 1.4, which is not significant (−1.0 to +4.0), for 86% more input tokens.

The bottlenecks are decomposition and errors carried from hop to hop. Single-hop reading is right only 67.1% of the time.

**Arms** (same 500 dev questions, one GPU type, top-10 code-filtered paragraphs):

| Arm | What changes |
|---|---|
| E1-0 | Current unified pair (reference): 34.6% / 38.8% |
| E1-a Reader capacity | MuSiQue hop solver trained on all answerable training hops (no 8,000 cap; about 45k reads); LoRA on attention and MLP projections; 2 epochs; two seeds |
| E1-b Decomposer capacity | The same for question → hop lines (all about 20k answerable questions), two seeds |
| E1-c Cross-scored hop selection | At each hop, candidates from both seeds (plus K = 4 samples when the two seeds' cross-score is below a dev threshold); keep the candidate with the highest two-seed cross-score before passing the bridge on |
| E1-e Cross-scored decomposition selection (backup lever) | Run only if E1-a + E1-c lands in the partial zone. For each question, candidate decompositions from the decomposers already trained (first version, E1-b seeds 17 and 2), plus K = 4 samples if those disagree. Keep the one with the highest two-seed cross-score. About 1–2 extra calls per question; aims at the 5.6-point gold-decomposition gap. Its threshold and K are fixed on the fit half |
| E1-d Whole-question 0.8B fine-tune (control, also B3 in E4) | The same MuSiQue training data as one question → answer model, matched update budget |
| E1-ref Frozen 4B reasoning first | Rerun on the same GPU type |

**Steps.**
1. Build the uncapped MuSiQue hop and decomposition mixtures (gold only), and a matched whole-question set.
2. Train E1-a and E1-b with two seeds each. Choose checkpoints by MuSiQue dev exact match on a 250-question fit half, then read out on the other 250.
3. Run E1-c with the selected adapters. Fix the threshold and K on the fit half.
4. Run E1-d and E1-ref on the same panels.
5. Read out on the assessment half:
   - exact match and F1;
   - per-hop F1;
   - support recall;
   - repairs and damages from E1-c;
   - risk–coverage (AURC; coverage and error at 10% and 20% target error);
   - cost.
6. If E1-a+b+c clears the goal, check that the other four tasks have not regressed when the larger MuSiQue data joins the unified mixture (one unified retrain or the per-task adapters of E2).

**Goal and decision rule.**
All thresholds are relative to the frozen 4B (E1-ref) on the same 250 assessment questions and the same GPU type: 48.8% in the existing V100 run.
- **Success:** exact match above the frozen 4B on the assessment half (above 48.8% today), with the paired 95% interval of the difference above zero. Also non-zero coverage at 20% target error, and AURC better than the final-step-only score.
- **Partial:** up to 4 points below the frozen 4B on the assessment half (44.8–48.8% today). Report the paired 4B accuracy gap, abstention results and measured compute. A parity claim requires a prespecified non-inferiority margin and a paired interval that clears it.
- **Failure:** more than 4 points below the frozen 4B (under 44.8% today). The non-formal claim becomes "a constructive graph helps a 0.8B by 14–18 points over its frozen self" and the paper leans on reliability.

First result (December 3): the uncapped decomposer with the first version's reader scores 39.2% (seed 17) and 44.0% (seed 2) on the assessment half, against 42.0% for the first version and 48.8% for the frozen 4B on the same questions (REPORT Section 11.25).

**Result (December 5; REPORT.md 11.34): failure.** Fit-half choices: seed 17's midpoint reader, the first version's decomposer, greedy selection (two-candidate selection failed the 2:1 rule on the fit half, 6 repairs against 8 damages; the sampled arm therefore did not run). Assessment half: 41.6% (first version 42.0%; frozen 4B 48.8% at 512 tokens, −7.2, −14.4 to −0.8; 55.2% at 2,048). By the rule above, E1 fails; the paper takes Fallback A (MuSiQue reported as an accuracy gap, with localization and abstention shown on it). E1-d (the whole-question control) still runs and is reported when done.

**E1 verification on CPU (December 5, about 11 am; REPORT.md 11.34).** Recomputed from the saved outputs: no answer score beats the final hop's own probability in this run (final 0.349; hops-only own 0.357, combined 0.372, hops-only cross 0.378; every interval includes zero). Pointing with the pre-defined metric is 68.0% against 63.3% by chance (+4.7, −9.3 to +19.3, n = 25); restricted to reading hops, cross points at 93.3% against 77.2% (+16.1, +6.1 to +26.1, n = 30) here but below chance on U2's MuSiQue half. Criterion 1 is therefore not shown on MuSiQue in development data. **Next:** E7's pipeline arms (2WikiMultiHopQA) are the other non-formal chance before E10; a root-cause pointing metric (earliest wrong hop) should be fixed in E10's freeze receipt before any data are read, if it is to be used.

**Reader diagnostic (December 6; REPORT.md 11.43).** A frozen 4B hop reader in the first version's pipeline scores 34.8% (0.8B reader 34.6%, +0.2, −4.0 to +4.4); E1's reader fits 98.1% of its training reads and 68.2% of dev reads built the same way; surface form costs every system 10–14 points. So a larger or more-trained reader is not the MuSiQue lever; decomposition (wrong hop count on 141 of 500 questions) and hop-to-hop handoff are. Not run: a 4B trained on the same reads.

**Output budget of the bar (December 4; REPORT.md 11.31).** The 48.8% above is the frozen 4B with 512 output tokens, which ran out of room on 140 of the 500 questions. With 2,048 tokens the same model scores 55.2% on the assessment half (+6.4, +3.6 to +9.6; 16 questions gained, none lost) and 53.2% on all 500. Both are reported, each labelled with its budget. At 8,192 tokens (December 6, REPORT.md 11.41) the 4B scores 59.6% on the assessment half and 57.0% on all 500; E1's chosen pipeline is 18.0 points below it (−25.2 to −11.2). The thresholds above stay tied to the 512-token run until it is decided whether to move them; at 2,048 tokens success would need more than 55.2%, and seed 2's 44.0% is 11.2 points short.

E1-c (and E1-e) are adopted only if they repair at least twice as many hops (or decompositions) as they damage.

**Revised E1 evaluation (December 3, afternoon; before any reader or E1-c result).** The queued `e1-cross-dev-1` job still fixes the seed-17 decomposer and reader as primary and seed 2 as peer, which contradicts "Choosing the decomposer" above. It is replaced by an evaluation run in this order, all on the fit half, on the V100 cluster:
1. **Choose the reader.** Each reader seed's midpoint and final weights are scored with the first version's decomposer (the existing selection jobs); the best of the two seeds' winners on the fit half is the reader.
2. **Choose the decomposer.** With that reader, score four decomposers on the fit half: first version, E1-b seed 17, E1-b seed 2 and the rank-32 version (its A6000 weights, regenerated on the V100). Keep the best. Its peer for cross-scoring is the other seed of the same kind where one exists (E1-b), otherwise the second-best decomposer, fixed before any assessment read.
3. **Measure candidate recall before tuning any scorer.** For every gold-aligned hop on the fit half, record whether any proposed bridge answer is correct (token F1 ≥ 0.8): the greedy answer, the peer's answer, and each of the K = 4 samples. This bounds what selection can reach. The gold-bridge control is worth 11.8 points, and candidate recall says how much of that a scorer could recover.
4. **Compare three arms with the same chosen pair:** greedy, two-candidate cross-scored selection (threshold 0, no samples), and the sampled fallback (threshold and K fixed on the fit half, with the 2:1 repair rule). Then read all three, the first version and the frozen 4B on the assessment half once.

*Submitted December 3, 1:02 pm PST:* `e1-cross-dev-2` (V100 cluster, two GPUs, 8-hour limit). It starts only after both reader selections succeed, and `e1-cross-dev-1` was cancelled. Script: `experiments/10-unified/analysis/evaluate_e1.py` (`choose`, `frozen`, `arms`, `report`); spec: `experiments/10-unified/specs/e1-cross-dev-2.json`. Before submission, the read prompts that candidate recall rebuilds from the outputs were checked against an earlier run's generation ledger: 635 of 635 matched exactly. The primary arm is the best fit accuracy among the arms that meet the 2:1 repair rule on the fit half.

Note on the halves: 137 of the 250 assessment questions share a single-hop question with the fit half (checked December 3). Fit and assessment are therefore not independent at the single-hop level, which is acceptable for development but is one more reason the confirmation is E10.

**Choosing the decomposer (December 3).** E1-b's two seeds differ by 4.8 points on the same 250 questions (39.2% and 44.0%), and neither beats the first version's decomposer (42.0%). E1-b does not replace the first version's decomposer by default. The three decomposers (first version, E1-b seed 17, E1-b seed 2) are compared again on the fit half with the selected E1-a reader, and the best one on the fit half is carried forward.

**Rank-32 version as a fourth decomposer candidate (December 3, noon).** The rank-32 version's unified translator also writes MuSiQue's hop lines. With the first version's reader on the A6000, it scores 34.4% on the fit half and 44.0% on the assessment half, against 30.4% and 38.8% for the first version on the same GPU. That is the same assessment-half score as E1-b seed 2, and still 4.8 points under the frozen 4B's 48.8% (V100, so across GPU types). It joins the fit-half comparison above with the selected E1-a reader. Because the comparison must stay on one GPU type, the rank-32 version's decompositions are regenerated on the V100 cluster for it.

**Power.** A 250-question paired comparison has a 95% interval of about ±5 points: the per-question standard deviation of the difference was 0.55 in E1-b against the frozen 4B. Even a true 3-point win over the 4B can have an interval that touches zero. E1 on dev is therefore a screen; the confirmation is E10, sized as described there.

**E1-d-CoT launched (December 5, 11:51 pm; REPORT 11.40).** The matched reasoning-trained control named above: E1-d's 19,938 questions, prompts and 16,640-update configuration, with the reasoning-first instruction and gold hop traces as targets (`make_e1_cot.py`, `runs/local/future-e1-cot`). `e1-cot-train-a6000-1` trains it on A6000 GPU 1 until about 6:50 am, then continues on GPU 0 after the E3 rerun (1,000-update resumable segments; a server-side script makes the handover). Evaluate on the V100 beside E1's pipeline, E1-d and the frozen 4B on the same 500 questions, choosing midpoint or final on the fit half as E1-d does, with whole-output scores and hop-line pointing.

**E1-d-CoT done (December 6, 7:35 pm; REPORT 11.44; V100, development, one seed).** Midpoint chosen on the fit half (46.4% against 45.2%). On the assessment half it scores **48.4%, 6.8 points above E1's pipeline** (+0.8 to +12.8), 6.4 above the first version (−0.4 to +12.8), level with the frozen 4B at 512 tokens (−0.4) and 11.2 below it at 8,192 (−18.4 to −4.4), at 0.65 seconds per question against 1.63 for the pipeline. It writes the gold hop count on 82% of questions (the pipeline's decomposer 72%). Whole-output AUROC 0.73 against the pipeline's final-hop 0.81, with the same AURC (0.344 against 0.349). Its least probable hop line is at chance as a pointer (66.7% against 64.9%), while the pipeline's weakest read is above chance on questions with the gold hop count (84.9–88.4% against 71.0%; post hoc). Consequences:
- No all-0.8B accuracy claim for the pipeline on MuSiQue: a whole-question 0.8B trained with the hop structure is more accurate. E10 endpoint 1 stays a reported comparison; E1-d-CoT joins E10's MuSiQue arms as the matched reasoning-trained control, scored on its whole output.
- What remains for the structure on MuSiQue is detection within the reads (above, post hoc) and routing; a pre-registered version of read-level pointing (population: gold hop count; label rule fixed) could be added to E10 before the freeze.
- E1-d (direct, `e1-whole-s17-p3`, about noon December 7) separates the effect of the hop traces from that of the training data.
- Future MuSiQue work for the pipeline: the decomposer (hop count) and the hand-off between hops, not the reader (REPORT 11.43).

**Fourth teammate review (December 6, 11:05 pm; REPORT 11.45).** Checked and adopted:
- **Routing from E1-d-CoT** (same fit-half rule, CPU): its cascade never beats the 4B alone (all intervals include zero), while the pipeline's does at every budget (+3.6 to +4.8); head to head the two cascades cannot be separated (11 of 12 intervals include zero), and E1-d-CoT reaches "match the 4B" more cheaply. The pipeline's edge is ranking (AUROC 0.81 against 0.73), not complementarity. If MuSiQue routing enters E10, E1-d-CoT's cascade (whole-output score) is a required comparator arm under the same frozen rule.
- **Read-level MuSiQue pointing**, if added to E10, is a secondary endpoint labelled conditional: only wrong answers whose decomposer wrote the gold hop count, detection of a wrong read only (not the first wrong hop). The pre-set full-path pointing endpoint stays primary.
- **E2-d on the V100** (`e2d-v100-eval-1`, done 4:21 am December 7; REPORT 11.46): answers 99.1–100% identical to the A6000 on the four formal tasks (accuracy within 0.2 points), so E10 thresholds can be fitted on whichever GPU type scores the fresh panels; the V100 own and cross scores are saved for that. On one GPU type the final version leads the 4B at 8,192 on MathGAP by 36.8 points over two seeds (+33.2 to +40.6), above the 4B's 76.0% ceiling. Before the freeze, compare its score values with the A6000 E3/E5 rerun (`e3e5-e2d-a6000-1`). The path-matched B5 is running on the A6000 (`e4-b5-e2d-b3s2-a6000-1`).
- **After seed 2 (E3/E5), done December 7, 6:25 am (REPORT 11.47):** over two seeds the producing adapter's own probability beats 8-sample self-consistency on MathGAP, ProofWriter (mainly seed 17) and MedCalc and loses on CLUTRR (+0.008, +0.001 to +0.017), where only 6 of 21 wrong answers are unanimous across samples (translation mistakes there vary from sample to sample); cross adds at most 0.005 AURC, so own is the mechanism and cross a variant. For E10: pre-register own probability as the primary ranking score (cross secondary), and test noninferiority to self-consistency per task with a margin fixed in advance, expecting CLUTRR to fail it; a CLUTRR rule that combines own probability with sample agreement is a candidate, to be specified on development data before the freeze. E5 certifies thresholds on all four formal tasks with both seeds.
- **B5 on the final translator, done (REPORT 11.47):** the archived whole-translation-rejection arm trails the final version by 0.0–2.4 points (seed 17) and −0.2 to 1.4 (seed 2), mostly through ProofWriter theories rejected over off-path lines. It stays a separate system comparison in E10.
- **Path-matched code-only control (E10 3b), specified and computed on development data (December 7; REPORT 11.48):** the hybrid's own lines, path-based eligibility, no retry: equal to the final version on MathGAP and ProofWriter, 0.4–0.9 points below on CLUTRR and MedCalc, AURC within 0.001. Rule written into the E10 draft.
- **E5 by score (REPORT 11.48):** the producing adapter's own score certifies the same four formal tasks as the two-seed score (one ProofWriter exception at 10%). Open freeze decision: E10's primary formal ranking and gate score, own (cross secondary) or cross as drafted.
- **E10 frozen and launched (December 7, 9:57 am / 10:08 am; REPORT 11.49).** Own probability primary on the formal tasks (user). E1-d on MuSiQue added as receipt amendment 1 and launched (12:51 pm; REPORT 11.50: on development data it beats the pipeline by 10.0 points answering directly). Still to add: the E7 addendum with its runs. E8 skipped for now (user). Open question raised by E1-d: routing MuSiQue questions from E1-d (not the pipeline) to the 4B, on saved outputs. **Held-out MuSiQue (REPORT 11.51):** E1-d-CoT 54.3%, E1-d 50.4%, E1's pipeline 46.3% (+8.0, +2.7 to +13.2; +4.1, −1.9 to +9.8). Amendment 2 (1:36 pm): pending E10 jobs resubmitted as 35 one-GPU jobs; frozen choices confirmed by the user.
- **B3 seed 2, done (REPORT 11.47):** within 4.1 points of seed 17; the final version leads the two-seed B3 mean by +63.4, +20.2, +9.6 and +63.1 points.

**Routing to the 4B (December 5, 9:00 pm; REPORT 11.39; CPU, saved V100 outputs, development).** Answer with E1's chosen pipeline and send questions whose final-hop probability is below a threshold fitted on the fit half to the frozen 4B. On the assessment half the routed system beats the 4B alone: 53.6% against 48.8% at 512 tokens (+4.8, +1.2 to +8.4; 76% sent, the same compute) and 59.2% against 55.2% at 2,048 tokens (+4.0, +1.6 to +6.8; 83% sent, 8% less compute); routing the same share at random gives 47.1% and 52.9%. The routing analysis reuses saved outputs and estimates batch time from both models. Treat it as a secondary deployment comparison. If included in E10, freeze its score, routing threshold, fraction routed, and compute accounting separately. E1-d is the priority for the all-0.8B MuSiQue comparison.

## E2. MathGAP's transfer loss (Gate 1)

**Question.** Can one unified pipeline keep MathGAP's held-out loose wordings without losing the other tasks? The unified translator scores 54.8% against 84.3% for the task-specific one. On "X would need N more to match Y" it flips direction 797 times against 129, and adding the 814 capped examples changed nothing.

**Arms** (MathGAP 960 dev passages plus the other four tasks' dev panels, one GPU type):

| Arm | What changes |
|---|---|
| E2-0 | Unified translator as is (reference) |
| Action-field version (E2-a) | MathGAP sentences translated into literal fields (`subject`, `other`, `relation phrase`, `amount`, `unit`); a code table maps the phrase to a signed relation. The translator no longer inverts "to match" itself. Fidelity reported at both levels: literal fields and the resulting signed relation |
| Rank-32 version (E2-b) | rank 32 or 64, attention + MLP projections, 2 epochs, task-balanced batches |
| E2-c Shared base + per-task adapters | One frozen 0.8B base, five small task adapters, the same IR, graph builder and checks |
| E2-ref | Task-specific translators (existing) |

Action-field version can be combined with the rank-32 version or E2-c if it helps on its own.

**Steps.**
1. Implement the action-field version as a new line kind in `unified.py`, with a code mapping from relation phrases to signs. Build training targets from the gold facts. The held-out wordings stay held out of training, as before.
2. Train the action-field version, the rank-32 version and E2-c (one seed for screening; three for the arm that is kept).
3. Evaluate every arm on all five tasks' dev panels, using the hybrid execution, the selected solver and the same checkpoint rule.
4. Read out:
   - per-task accuracy and the paired difference against the task-specific translator;
   - MathGAP by wording (F0/F1/F2) and the "to match" error count;
   - retraining variance (CLUTRR moved +7.3 points between two unified retrains).

**Goal and decision rule.**
- **Success:** MathGAP at 82% or more, and every other task within 1 point of its task-specific translator.
- If only E2-c succeeds, the paper's architecture is "one shared base, per-task adapters, one IR and graph". The single-adapter result is then reported as a capacity–interference finding.
- If nothing reaches 82%, report the transfer loss and how much the held-out wordings contribute to it.

**Decision after the rank-32 version (December 3).** The single shared adapter will not be tuned further for MathGAP. Both levers on it are ruled out:
- **More data:** restoring the 814 capped MathGAP examples changed nothing (46.8% against 46.8%, `u1-mathgap-uncapped-1`).
- **More capacity and training:** rank 32 on attention and MLP, two epochs, scored 47.2% at checkpoint 5,000, 7.8 points below the first version on the same GPU type (−9.9 to −5.9).

More training on the shared mixture goes with worse held-out wordings:
- First version checkpoint 3,000: 54.8% (V100), 55.0% (A6000);
- First version final weights: 46.7% (V100);
- Rank-32 version checkpoints 2,500 and 5,000: 46.7% and 47.2% (A6000).

The template wording stays at 100% throughout; the loss is all in F1 and F2. An early hypothesis was that heavier multi-task adaptation overwrites the base model's pretrained reading of held-out phrasing. The wording audit below argues against it: the untuned 0.8B reads "to match" correctly only 31% of the time with 8 worked examples (T1a probe), so there was little prior to overwrite.

**Revision after the rank-32 version's final results and the wording audit (December 3, noon; REPORT.md Section 11.25).** Written before any of the runs below.

*What the same-GPU results show* (rank-32 version final weights, one seed, selected by macro accuracy on the same dev panels):
- Against the first version: CLUTRR +15.7 points, MedCalc +9.5, ProofWriter +1.7, MuSiQue +4.6, MathGAP −8.8.
- Against the task-specific translators: CLUTRR +16.3, MedCalc +7.3, ProofWriter −0.8 (tied), MathGAP −37.3. MuSiQue has no task-specific translator to compare with.

So the rank-32 version beats the task-specific translators on two tasks, ties on one, and loses badly on MathGAP. That weakens, but does not remove, the case that unification costs accuracy.

*Where the MathGAP loss comes from:* one held-out wording, "X would need N more to match Y" (X has fewer).
- Rank-32 version reads it correctly 7% of the time, against 32% for the first version and 89% for the task-specific translator.
- 220 of the rank-32 version's 250 wrong F1 passages have no other error on the path.
- Wordings seen in training are 100% correct, as are the held-out "surplus" and "total".
- In the translator mixture, none of the 1,613 training clauses containing "more" translates to "fewer". That is checked; that this is why the wording fails is the hypothesis.

*Revised order:*
1. **Rank-32 version becomes the candidate recipe for the unified translator** (rank 32, attention + MLP, two epochs, task-balanced). It is not adopted until a second seed confirms the CLUTRR and MedCalc gains: two the first version retrains already differed by 7.3 points on CLUTRR.
2. **Rank-32 version seed 2** (same recipe and mixture, same A6000 type, same evaluation). It measures seed variance on all five tasks and on "to match", and gives the rank-32 version the second seed that two-seed cross-scoring needs.
3. **Final version, polarity counterexamples (new arm; replaces the action-field version as the main MathGAP test).**
   - *The concern:* a training wording chosen after seeing "to match" fail is itself a dev-informed fix. And a counterexample that paraphrases "would need N more to match" ("needs N more to catch up with") is close to leaking the held-out wording.
   - *The design is therefore leave-frame-out:*
     - Six new comparison frames in which a deficit word ("more", "extra", "another") goes with the subject having *fewer*, each in a different syntactic frame (for example "It would take N more for X to reach Y", "With N more, X would have as many as Y", "X still needs N more before X equals Y"). The six frames are written into `fuzzy.py` before any training.
     - Three frames, fixed by a hash of their names, are added to training. The other three, plus "to match", stay held out.
     - Training replaces about 5% of MathGAP's training sentences (about 400) with the three training frames. The mixture size, recipe, seed 17 and GPU type match the rank-32 version.
     - The "short of" question edit (one trained question frame, "How many … behind Y is X?") is a **separate arm, E2-d-q**, so the polarity counterexamples are tested on their own. It runs only if the final version's readout calls for it, with the same budget.
   - *Read-out on dev:* the **primary readout is sentence accuracy on the three held-out new frames** (unseen syntactic frames), then "to match", every other wording, MathGAP F0/F1/F2, and the other four tasks against the rank-32 version with paired intervals. The budget matches the rank-32 version exactly: the same mixture size (400 sentences replaced, not added), recipe, seed, updates and GPU type.
   - *Success, set now:* "to match" and the held-out new frames each at 80% or more, and no other task more than 2 points below the rank-32 version. A recovery limited to "to match" while the held-out new frames stay low counts as a near-paraphrase effect, not generalisation.
   - *A confirmed claim needs fresh panels:* "to match" passages generated with new seeds and names, scored once.
   - *As fixed before training (December 3, about 12:40 pm):*
     - The frames live in `src/slm_decomposition/polarity.py`, not `fuzzy.py`, so every existing rendering stays byte-identical.
     - The hash split (salt `e2d-polarity-v1`) trains "needs another N to equal" (`another_to_equal`), "With N more, X would have as many as Y" (`with_more`) and "If X were given N more, X and Y would be even" (`if_given`).
     - It holds out "It would take N more for X to reach Y" (`take_for`), "X must collect N more before catching up with Y" (`collect_before`) and "Only with N extra would X tie with Y" (`only_with_extra`).
     - The split put the frame closest to "to match" into training. A recovery on "to match" alone is therefore weak evidence; the three held-out frames carry the generalisation test, as the rule above already says.
     - Training rewords 400 single-comparison "fewer" sentences (134/133/133 across the three frames; later prompts of the same passage see the new sentence in their context) Targets are unchanged. (The first launch also reworded 47 questions; it was stopped about 9 minutes into training and relaunched at 12:51 pm without them, so the final version tests one change.) The build checks that no held-out phrase reaches any MathGAP prompt.
     - The held-out-frame panels are copies of the six F1/F2 dev panels with all 1,220 "to match" clauses reworded into the held-out frames (rotating by hash), gold unchanged (`runs/local/future-e2d/panels`). The selected the final version weights, the rank-32 version seed 17, the first version and the task-specific translator are all scored on them on the same GPU.
   - *Runs* (A6000, GPU 0, one after the other):
     - `e2-polarity-s17-1` first, then `e2-capacity-s2-1`;
     - specs from `experiments/10-unified/specs/make_e2_followup_specs.py`;
     - the same-GPU controls in `e2-capacity-eval-1` stay on the server until both finish.
4. **Action-field version becomes a diagnostic ablation only.** Its code table maps the held-out phrase "to match" to a sign. A gain there shows what moving the sign into code buys, but it is a hand-written rule for a known wording, not generalisation, and is never presented as the MathGAP fix.
5. **E2-c (per-task adapters) is the fallback** if the final version fails its rule.

The scientific claim, if the final version succeeds, would be: more capacity in one multi-task adapter brings large in-distribution transfer and also strengthens a word-level shortcut on a wording whose surface word contradicts its meaning. A few polarity counterexamples, not a hand-coded rule, remove it on frames never trained on. Until then, this is a hypothesis.

**Second seed depends on the final version (decided December 4, 1:38 am, after review).** `e2-capacity-s2-1` was taken off the A6000 queue before it started; it stays uploaded. When the final version finishes:
- **If the final version meets its bar** ("to match" and each held-out frame at 80% or more, and no other task more than 2 points below the rank-32 version), run `e2-polarity-s2-1`, the final version's recipe with seed 2. That is the peer E10's two-seed cross-scoring needs. The spec differs from seed 17 only in name and seed.
- **Otherwise** run `e2-capacity-s2-1` to check the rank-32 version's CLUTRR and MedCalc gains and give it a peer, and move to E2-c (per-task adapters).
- One GPU (A6000 GPU 0), as approved.

**Final version result (December 4, 3:26 am; REPORT 11.28; one seed, dev).**
- **Held-out frames:** 99.5% / 98.2% / 97.5% (`take_for` / `collect_before` / `only_with_extra`; the rank-32 version 1.2% / 5.8% / 2.3%). "To match": 99.8% (rank-32 version 7.2%).
- **MathGAP:** 94.6% (rank-32 version 46.3%, task-specific 83.5%).
- **Against the rank-32 version:** CLUTRR +1.3, ProofWriter −0.4, MedCalc −0.4, MuSiQue **−2.2** (−4.8 to +0.4).
- **The bar:** met on "to match" and every held-out frame, but **missed on MuSiQue by one question** (the limit was 2 points). By the rule as written, that is a fail.
- **Decision (user, 8:35 am):** run both second seeds on GPU 0. `e2-polarity-s2-1` first (started about 8:35 am, about 14.5 h), then `e2-capacity-s2-1` (queued, about 13 h). The deviation is recorded.
  - If seed 2 of the final version repeats the MuSiQue drop beyond 2 points, the final version's recipe needs a MuSiQue-preserving change (for example, keep the 400 replacements but rebalance hops) or falls back to E2-c.
  - If it does not, the final version is the candidate recipe for E10, with seed 2 as its peer.
- **Fresh "to match" and held-out-frame panels** are still needed before any claim.

**Final version seed 2 result (December 4, 10:26 pm; REPORT 11.32; dev).**
- **The wording fix repeats:** "to match" 99.8%; held-out frames 98.4% / 98.7% / 95.0%.
- **The MuSiQue drop repeats too:** −2.8 against the rank-32 version seed 17 (−5.8 to 0.0); averaged over both seeds −2.5 (−5.0 to −0.3). Past the 2-point limit again, so the branch above applies: final version's recipe needs a MuSiQue-preserving change, or the plan falls back to E2-c. **Decision (user, 11:30 pm December 4): wait for the rank-32 version's seed 2 before choosing; nothing is launched until then.**
- **MathGAP 88.8%** (seed 17 94.6%). The 5.8-point gap is not polarity: "lacks" 91.6%, pronouns 93.7% and more F2 graph errors (42 against 31). Seed 2's checkpoint 5,000 read F1 at 99.4%; the final weights won selection by 0.08 macro points.
- **Before deciding:** The rank-32 version's seed 2 (`e2-capacity-s2-1`, running, about 11:30 am December 5) shows whether the rank-32 version's own MuSiQue score moves by a similar amount between seeds. If the rank-32 version seed 2 is also near 36–37%, the "drop" is seed variation in the baseline, not a cost of the counterexamples.
- **Candidate MuSiQue-preserving change, if needed:** The final version only rewords 400 MathGAP sentences, so the number of MuSiQue examples is unchanged and the drop is not a smaller hop share. The change named above, keeping the 400 rewordings and giving hops more weight, is a guess at a remedy, not a fix for a known cause; it would need the same bar and two seeds. E2-c (per-task adapters) avoids the interaction altogether.

**Rank-32 version seed 2 (December 5, about 9:30 am; REPORT 11.33; dev).** MuSiQue 36.0% (seed 17: 39.2%). Seed for seed, the final version is +0.4 on MuSiQue (−2.2 to +2.8) and −3.5 on MedCalc (−6.0 to −1.1); averaged over two seeds each, every other task is within 2 points (MuSiQue −0.9, −2.7 to +0.8; MedCalc −1.9, −3.6 to −0.3; CLUTRR +0.5; ProofWriter +0.4). Each final version seed misses the one-seed rule against its matching the rank-32 version seed on one task, a different task each time, within the rank-32 version's own seed-to-seed spread (MuSiQue 3.2 points). The rank-32 version seed 2 still reads "to match" only 37.5% right. **Decision (user, December 5, about 9:55 am): the two-seed reading applies.** The final version passes its rule (every other task within 2 points over two seeds each) and is the translator recipe for E10, with seeds 17 and 2 as peers; E2-c is not run. This reading was chosen after seeing both seeds, which the paper states. The cost to carry forward is MedCalc, −1.9 points against the rank-32 version over two seeds (−3.6 to −0.3).

## E3. Standard uncertainty baselines

**Question.** Does our check (code plus two-seed cross-scoring) beat the uncertainty methods reviewers know, on the same outputs?

**Arms.** Every signal scores the same final answers of the selected pipeline (and, where defined, of the frozen 4B):

| Signal | Definition |
|---|---|
| MSP / final-token probability | Probability of the final answer under the model that produced it |
| Self-consistency | K = 8 sampled whole runs. For fixed-answer comparisons, confidence is the fraction supporting the original answer. A modal-answer system has its own base accuracy. |
| Semantic entropy | MuSiQue only: cluster sampled answers by bidirectional entailment, entropy over clusters |
| P(True) | The same 0.8B, asked whether the proposed answer is correct (a self-review variant, included because reviewers expect it) |
| Verbalized confidence | Frozen 4B states a 0–100 confidence (the 0.8B cannot do this reliably; report if attempted) |
| Ours: code checks + two-seed cross-scoring | As in U2 |
| Ours: + own probability | As in the first version |

**Steps.**
1. Generate the samples K = 8 once per task, and cache them.
2. Compute every signal, then compare risk–coverage (AURC; coverage and error at 5%, 10% and 20% target error, calibrated on 60% of dev groups and read out on the rest), AUROC, calibration (ECE) and cost per item.

**Goal** (as written before the pilot).
- Our check has lower AURC than every standard baseline on at least four of five tasks, at lower or comparable cost.
- Where a standard baseline wins (most likely self-consistency on MuSiQue), report it and say why.

**Pilot result and revised claim (December 3; REPORT Section 11.25).** The pre-set goal is not met. Cross-scoring wins on MathGAP (−0.057, −0.080 to −0.032). On the other four tasks the intervals include zero, so those comparisons are **inconclusive**, not ties. The claim the paper makes instead:
1. **A MathGAP win and inconclusive comparisons elsewhere, at a fraction of the added compute.** Two-seed cross-scoring needs 5–15 times less added batch time than 8-sample self-consistency. That counts both of its teacher-forced scoring passes (producing model and peer) and is time for the check, not end-to-end. It also scores each sentence and step, so it can point at the error; whole-run self-consistency cannot. "Parity" is claimed only if E10's pre-specified non-inferiority test supports it.
2. **A third independent result that 0.8B self-review fails.** P(True) has the worst AURC on every task, and its answer-level AUROC is below 0.5 on three tasks (MathGAP 0.36, CLUTRR 0.38, MedCalc 0.45; ProofWriter 0.52, MuSiQue 0.64). This lines up with the step self-review R (near random, SBD2) and with the teammate's trained 3-way judge, which accepted all 207 valid claims, including all 7 wrong ones.
3. **Own, cross and combined are always reported side by side.** No signal wins everywhere:
   - MathGAP: own 0.198 beats cross 0.219 (+0.021, +0.012 to +0.031). One reading, still a hypothesis: two seeds of the same weak unified adapter share their held-out-wording errors. Re-check once MathGAP uses the action-field version or E2-c.
   - MuSiQue: cross 0.456 and combined 0.437 beat own 0.499 (combined − own −0.061, −0.098 to −0.021). Combined's lead over the final step (0.454) is not significant (−0.017, −0.079 to +0.049).
   - Elsewhere, cross and combined are the same score and within noise of own.

The full E3 still adds semantic entropy (MuSiQue), verbalized confidence for the frozen 4B, and the same signals on the selected E1/E2 pipelines. The paired intervals come from `experiments/10-unified/analysis/e3_intervals.py`.

**Two measurement issues found on December 3 (fix before the full E3 and E10).**
- **"Final step" is not a final-step score on four tasks.** In the hybrid pipeline code produces the answer, so `ranked_score(…, "final")` in `unified_eval.py` falls back to the last translated line's probability. In U2 that is what it reads on every MathGAP, CLUTRR and MedCalc item and every scored ProofWriter item. Only MuSiQue (498 of 500) uses a real final step.
  - So CLUTRR's tie (0.084 against cross 0.089) is a tie with the last translated line, usually the query, not with an answer probability.
  - The baseline is relabelled "last-line probability" for those four tasks. "Final-step probability" is kept for MuSiQue and for the frozen and whole-question arms, where it is the answer's own probability.
  - The paper does not claim that the pipeline's signals beat final-step probability on every task. They beat it clearly only on MathGAP and MedCalc.
- **Half of ProofWriter carries no pipeline signal** (corrected the same afternoon).
  - What they are: all 1,998 unscored items are a code-produced "Unknown" with only a code step on the path (no translated line or learned step), and they hold 107 of the 137 errors. The pipeline's signals rank them last as one block. Self-consistency and P(True) do score all of them; an earlier version of this note said no method did.
  - On the assessment half: cross-scoring's AURC is 0.0017 against self-consistency's 0.0057 on the 844 scored items. On the 768 "Unknown" answers self-consistency gets 0.0125, against 0.0378 for random order. So self-consistency's overall lead (0.0090 against 0.0125) comes from the "Unknown" answers.
  - Fix before the full E3: give code-only "Unknown" answers a defined score (note: ProofWriter `case["units"]` has only theory sentences, no translated query unit). Dev check on U2 + E3 pilot (`experiments/10-unified/analysis/e3_proofwriter_unknown_fix.py`, results in `experiments/10-unified/results/e3_proofwriter_unknown_fix.json`; no `PROTOCOL_FILES` edited while wave 1 runs):
    - **All theory sentences** (exact dependency set of an open-world fixpoint with no proof; 1-line change in `unified_eval.py`: if `task == "rules"` and `not used`, set `used = set(range(len(case["units"])))`): assessment AURC drops from 0.0125 to **0.0050** (vs self-consistency 0.0090, diff −0.0040, CI −0.0113 to +0.0018; significantly beats `own` 0.0136 and `final` 0.0212); on the 768 previously unscored "Unknown" items, cross-scoring gets **0.0119** vs self-consistency 0.0125; pointing rises from 16/45 to **45/45** eligible (**84.4%** hit vs 13.4% chance); coverage at 5% target risk rises from 44.1% to **90.9%** (1.64% empirical error).
    - **Queried-entity + rule sentences** is similar (assessment AURC **0.0048**, pointing 84.4%), while all-theory needs no source-text regex. Both beat rules-only (0.0084, pointing 64.4%).
    - **Caveats from review (reproduced exactly, December 3):**
      - *Coverage:* self-consistency still answers more at every target. At 1%, 2% and 5% target error it covers 93.5%, 96.0% and 100% (errors 0.86%, 1.03%, 2.79%). All-theory cross-scoring covers 58.7%, 83.1% and 90.9% (errors 0.21%, 0.82%, 1.64%). So the fix gives lower ranking error, but fit-half cutoffs for cross-scoring are conservative, and "lifts coverage" is only true against the old pipeline score.
      - *"Final":* under the fallback, "final" becomes the last theory sentence's probability for "Unknown" answers, an arbitrary line, which is why it gets worse (0.0129 to 0.0212). The "beats final" interval compares against that degraded score. Compare with the baseline's final-line score, or drop "final" for ProofWriter.
      - *Choice of rule:* all-theory was recommended after the assessment half was seen. On the fit half, queried-entity + rules is slightly better (0.0100 against 0.0104). All-theory is preferred on a priori grounds (no source-text heuristics), and this is recorded as a choice made on development data. The rule is fixed now, before the full E3 and E10, which test it.
      - *Side effects of the patch:* marking every theory line as on the path for "Unknown" answers also changes the online gate (any weak line can now stop such an answer) and E6's off-path counts (these answers have no off-path lines). Both are reported with the patch.
    - Apply the chosen rule in `unified_eval.py` (and `unified_metrics.py` if rescoring old outputs) before launching the full E3 and E10. Wait until the wave-1 jobs that hash `PROTOCOL_FILES` have finished.
  - Always report ProofWriter over the full denominator, with a separate breakdown for scored and "Unknown" answers.
- **MuSiQue's combined-against-final comparison** is re-run on E10's larger split, after E1 and E2 settle the pipeline. On 200 assessment items its −0.017 lead is not significant.

**Rerun on the final version (launched December 5, 9:05 pm; REPORT 11.39; teammate review).** `e3e5-e2d-a6000-1` on A6000 GPU 0: final version's selected translators (seeds 17 and 2) with the first version's solvers, each answering with the other seed as peer, on the final version's development panels; then 8-sample self-consistency and P(True) on the fixed answers, with ProofWriter's all-theory rule. Tests whether cross still loses to own on MathGAP once "to match" is fixed, and gives E10's self-consistency comparison on the translator E10 will use. About 14 hours (about 11 am December 6).

## E4. Comparative system baselines (Table A)

**Question.** Does the constructive hybrid graph beat the closest alternative pipelines, at matched model size and data?

| Arm | Definition |
|---|---|
| B1 | Frozen 0.8B, direct and reasoning first (exists for MuSiQue; extend to all five tasks) |
| B2 | Frozen 4B reasoning first (secondary size benchmark) |
| B3 | Whole-question 0.8B fine-tune on the same gold data (E1-d for MuSiQue; per task elsewhere) |
| B4 | CGRiC-style post-hoc gate: a claim graph extracted from B2/B3 outputs, scored by the same small signals, with abstention. If CGRiC's information-lift procedure can be reproduced faithfully, include it; otherwise call the arm "post-hoc claim-graph gate" |
| B5 | Formal-only pipeline with the shared 0.8B translator and deterministic solvers. The completed arm rejects any malformed translation after one retry. E10 adds a control with the hybrid's parse eligibility and retry policy. |
| Literature | Published fine-tuned MuSiQue results (reported, not rerun), clearly labelled as different setups |

**Steps.**
1. Implement B3–B5 with the same prompts, data and budget limits as ours.
2. Run every arm on every applicable dev panel on one GPU type, then on the E10 held-out panels.
3. Read out accuracy at full coverage, risk–coverage, and cost.

**Goal.** Our hybrid pipeline beats B1, B3 and B5 everywhere they apply. It beats B4 on risk–coverage at matched base accuracy, and B2 on at least the formal tasks plus MuSiQue (E1).

**B3 result (December 4, dev; REPORT.md 11.27).** The whole-question 0.8B fine-tunes with the first version's update budget score MathGAP 26.0%, CLUTRR 63.3%, ProofWriter 89.2% and MedCalc 15.7%. The pipeline beats them on MathGAP (+28.8 points), ProofWriter (+7.3) and MedCalc (+55.7). On CLUTRR the lead is +4.0, with an interval from 0.0 to 8.1, so it is not clearly met. The B3 MathGAP model mostly answers "0". The pipeline ranks its answers far better (answer AUROC 0.86–0.96 against 0.50–0.70 on MathGAP, CLUTRR and MedCalc) at 7–28 times the batch time per item. *(Corrected December 5: those AUROCs count refused items as score 0; among answered items 0.82, 0.62 and 0.86, so not better on CLUTRR; AURC is lower on every task. REPORT 11.27.)* One seed; a reasoning-first tuned arm would be a stronger CLUTRR bar.

**Same GPU (A6000, December 4).** B3 scored on the A6000 reproduces its V100 accuracy to within 1.1 points. Against B3 on that GPU, the rank-32 version leads by +19.2 (MathGAP), +20.2 (CLUTRR, 16.3 to 24.0), +8.7 (ProofWriter) and +64.6 (MedCalc) points, against +27.9, +4.6, +7.0 and +55.1 for the first version. The rank-32 version is one seed selected on these panels, so this awaits E2's second seed.

**B5 result (December 4, dev; REPORT.md 11.29).** B5 is the first version's own translator and code solvers with one parse retry and no learned fallback; all four tasks ran on the V100 cluster, as the first version's comparison run did. B5 scores MathGAP 54.8%, CLUTRR 65.2%, ProofWriter 93.6% and MedCalc 70.6%. The first version leads by 0.0, +2.1 (1.2 to 3.1), +3.0 (1.2 to 5.1) and +0.7 (0.2 to 1.5) points, and B5 is never right where the first version is wrong. The goal "beats B5 everywhere it applies" is met on three tasks and tied on MathGAP, where the answers are identical. Two limits on the comparison: B5 shares the first version's translator rather than training its own, and it retries once instead of refining repeatedly. A Logic-LM++-style arm with a 4B translator and multi-round refinement is not run.

**B5 reread (December 4, 8 pm; REPORT.md 11.31).** B5 does not isolate the learned fallback. It also rejects a whole translation when any line still fails the parser, while the first version answers whenever the lines on its answer path parse. Only 5 of the 144 items the first version alone gets right have a learned step on the first version's answer path (4 MedCalc, 1 CLUTRR). The rest the first version answered by code: all 121 on ProofWriter, where the malformed line lies off the first version's answer path, and 18 on CLUTRR. To isolate the fallback, a B5 variant should drop only malformed lines that are off the answer path. B5's abstention is also a selective rule: at matched coverage on the assessment half, U2's scores beat it clearly only on CLUTRR (5.6% against 9.9% error at 70% coverage, because U2 answers fewer questions) and on ProofWriter up to the 44% coverage they reach. On MathGAP the cross-score is worse than the weakest-line own score (17.7% against 15.6% at 50%), and on MedCalc all are within 1 point. **Next test:** own scoring, cross-scoring and formal abstention compared at matched coverage on the final 0.8B pipeline, with paired intervals.

**B1 at 2,048 tokens and B4 over B3 (December 4, dev; REPORT.md 11.30).** With 2,048 output tokens, the frozen 0.8B scores 0.2% (direct) and 0.6% (reasoning first) on MathGAP, still cut off on 736 and 796 of 960 passages. On ProofWriter it scores 53.9% and 48.6%, 9.3 and 15.2 points above its 512-token runs. Table A's frozen 0.8B rows use these on MathGAP and ProofWriter, and the 512-token runs elsewhere. B4's first run was over B3's formal answers. B3 answers directly, so every claim graph is the answer alone, and the gate ranks those answers worse than B3's own probability on every task (AUROC 0.51, 0.58, 0.64 and 0.41, against 0.63, 0.70, 0.84 and 0.50). The planned B4 comparison, over the frozen 4B's reasoning and B3's MuSiQue answers, is still queued.

**B4 over B2 (December 5, REPORT.md 11.34 and 11.37).** The post-hoc gate over frozen 4B reasoning has AUROC 0.48–0.58. The 4B whole-output scores are 0.68, 0.59, 0.63, 0.72, and 0.62 on MathGAP, CLUTRR, ProofWriter, MedCalc, and MuSiQue. B4 tests the two 0.8B adapters on extracted 4B claims. Full CGRiC uses a separate claim verifier and calibrated risk composition. Applying B4 to longer completed traces is a secondary sensitivity check. **Done** (December 6, 1:52 pm, user's request; REPORT.md 11.41): over the 8,192-token texts the gate's AUROC is 0.48–0.58 again, below the 4B's whole-output score (0.60–0.68) on every task.

**B2 at 8,192 tokens (rerun of the 1,337 cut-off questions).** Resplit on December 5 at about 12:50 am into 14 one-GPU jobs (`e4-frozen-4b-8k-1..14`, about 98 questions each, 2-hour limits, saved every 16 questions) on the pre-emptible partition, because the per-user limit on the regular partition was reached and the two 8-hour halves had not been placed by the scheduler. A pre-empted or timed-out job resumes from its saved chunks. By 1 pm on December 5 only 224 of the 1,367 questions were saved (frequent pre-emption; a chunk of 16 takes about 25–55 minutes, and an interrupted chunk is lost), so the jobs were resubmitted at about 1:20 pm saving every 8 questions. **Moved to gpu-shared (user, December 5, 9:12 pm):** the pre-emptible queue gave these jobs only idle GPUs and pre-empted them within 11–72 minutes (264 of 1,367 answers saved). All 14 were cancelled and resubmitted on gpu-shared (jobs 56276270–56276283), with time limits from the measured rate (about 3 minutes per question at 8,192 tokens) times 1.2 plus 15 minutes for loading: 3:00 to 6:15 depending on what each job has left. About 55 GPU-hours. Saved answers carry over unchanged; chunk size only changes which questions share a batch (padding), which the 30 finished controls check at the splice. **Done (December 6, 8:49 am; REPORT.md 11.41):** all 30 controls identical (answer and token count). Spliced (`runs/v100/e4-frozen-4b-cot8k-spliced/`): MathGAP 54.9%, CLUTRR 46.9%, ProofWriter 72.8%, MedCalc 61.9%, MuSiQue 57.0%, still cut off on 21% of MathGAP and 11% of CLUTRR items. The first version is level on MathGAP (−0.1, −4.0 to +3.9; the 4B could still pass it) and leads on CLUTRR (+20.4), ProofWriter (+23.8) and MedCalc (+9.5), the last three even if every remaining cut-off answer were right. The final version against the 4B on MathGAP needs a V100 evaluation of the final version (its results so far are A6000). MuSiQue routing at 8,192 tokens: 63.2% against 59.6% (+1.2 to +6.4).

**B2, the frozen 4B at 2,048 tokens (December 4, dev; REPORT.md 11.31).** Reasoning first on all five V100 panels: MathGAP 25.9%, CLUTRR 30.8%, ProofWriter 70.9%, MedCalc 60.6%, MuSiQue 53.2%. The first version leads on the four formal tasks by 28.9, 36.6, 25.7 and 10.8 points (every interval excludes zero) and trails on MuSiQue by 18.6. The 4B is still cut off on 67% of MathGAP and 42% of CLUTRR items, so those two rows are lower bounds; Table A should say so. B4 over these reasoning texts is running.

**B3-CoT: the same 0.8B fine-tuned to reason in text before answering (approved by the user and launched December 4, about 11:40 pm; launch notes at the end of this entry).**

*Why.* B3 was trained to answer directly ("Answer: X"). A reviewer can fairly say the pipeline's lead over B3 compares structure plus code against a model that was never shown how to reason. B3-CoT trains the same 0.8B on gold step-by-step reasoning written as plain text, with B3's source problems and update budget. It answers the question the paper has to answer: does the translate-then-execute structure beat a 0.8B *trained to reason*, or only one trained to guess?

*Arms.* One LoRA adapter per formal task, seed 17, with B3's configuration (rank 16, attention projections, learning rate 6e-5, accumulation 8) and B3's source parents and planned updates: MathGAP 1,966, CLUTRR 1,285, ProofWriter 1,985, MedCalc 654. The only change from B3 is the target. A second seed (2) runs only for tasks where the first seed lands within 5 points of the first version. MuSiQue is not in the first launch (E1-d is its whole-question control); a MuSiQue arm would use the gold decomposition with hop answers and is decided after this result.

*Targets (all from gold data; nothing from model outputs).* Each target is the reasoning followed by `Answer: <gold>`:
- **MathGAP:** for each person in the question, the chain in `reference.children` from the root holder, one sentence per step: the step's normalized gold statement (`reference.sentences[i].gold`), then "so X has V" with the gold value; then the final comparison ("Isabella has 16 and Joshua has 12, so Isabella has 4 more"). Distractor sentences are not mentioned.
- **CLUTRR:** the edges on the path from the query's first person to the second (`reference.chunks[].edges`), each stated as "B is A's W", and after each one the composed relation so far, using the same composition table the code solver uses (`clutrr.compose`); then the answer word.
- **ProofWriter:** the normalized theory (`reference.gold`) is closed with `proofwriter.closure`, recording which rule and facts derived each new fact. For a True or False answer, the target lists the minimal derivation of the queried fact (facts used, each rule applied, the fact it yields); for Unknown, it states that no fact or rule yields the queried fact. One example per question, as in B3.
- **MedCalc:** the dataset's own gold explanation (`reference.explanation`, from MedCalc-Bench), which already walks through the formula with the patient's values.

The build refuses to write a task's data unless the answer parsed from every target equals the gold answer, and reports target token lengths. If any target exceeds the sequence limit (4,096; MedCalc 8,192), the build stops rather than truncating.

*Evaluation.* The same V100 development panels as the first version and B3 (`u1-v100-eval-1/out/panels`), greedy, the reasoning-first prompt of the frozen runs. Output limit: 2,048 tokens, raised to 1.5 times the longest training target if that is larger, so that a trained model is not cut off where its own training targets would fit. Cut-off answers count as wrong and are reported separately.

*Readout, fixed before the run.* Per task: accuracy with group-bootstrap 95% intervals; the first version − B3-CoT and B3-CoT − B3, paired; cut-offs; output tokens and batch time per item; and answer AUROC and AURC of the final-answer probability, against the first version's own and cross scores on the assessment half.
- Where the first version − B3-CoT has a lower bound above 0, the paper may say the structure beats reasoning-trained fine-tuning on that task.
- Where the interval includes 0, the paper says training to reason closes the gap there, and the structure's claim on that task rests on localization and ranking, not accuracy.
- Where B3-CoT is ahead, that goes in the paper as a result.
- Development data, one seed. The adapter after the planned updates is used, with no checkpoint selection.

*Cost and placement.* V100 cluster, like the first version and B3. B3 trained in 0.85–1.46 h per task; reasoning targets are about 2–4 times longer, so training is estimated at 2–5 h per task. Evaluation of a model that has learned to stop should take less than the frozen 0.8B at 2,048 tokens (about 5 h for the longest third of MathGAP and ProofWriter). Estimated total: 25–40 GPU-hours, as four runs (train, then evaluation in three shards). Time limits are set from the build's measured target lengths plus about 20% when the specs are written.

*Code.* Extend `experiments/10-unified/analysis/e4_whole_sft.py` with a `--targets cot` build (the four renderers above) and a reasoning-first `eval`, plus tests that every rendered target re-derives its gold answer.

*Launch notes (December 4–5).*
- **Built** with `e4_whole_sft.py build --targets cot --tokenizer` into `runs/local/future-e4-cot`; every rendered answer equals the gold answer on all four tasks, and the direct build still reproduces B3's data byte for byte. Target lengths (tokens, max / mean): MathGAP 331 / 200, CLUTRR 67 / 47, ProofWriter 202 / 50, MedCalc 2,430 / 421. Tests: `tests/test_b3_cot.py`. MedCalc-Bench's own explanations contain occasional typos (for example a BUN value written where glucose belongs, with the right result); they are used as published.
- **Output limits:** CLUTRR and ProofWriter 2,048; MedCalc 3,645 (1.5 times its longest target); MathGAP 4,096 instead of 2,048, because development passages run to 32 steps while training chains are at most 331 tokens long.
- **V100 cluster (the matched comparison):** training runs (`e4-b3cot-{task}-s17-1`, checkpoint saved at the midpoint; limits 1:35 to 2:10 h, scaled from B3's training times by example length; MathGAP as two segments, `e4-b3cot-quantity-s17-seg1` and `-seg2`, of about 2 h each, because the scheduler placed one 4-hour job a day later), each followed by three evaluation shards (`e4-b3cot-{task}-eval-{1,2,3}`, every third question, 40 to 90 min limits) that start when their training job succeeds. Shards are merged locally with `e4_whole_sft.py merge`; each shard alone is a representative third of the panel, so the first one to finish is an early estimate.
- **A6000 GPU 1 (early read, until about 7 am December 5, approved by the user):** `e4-b3cot-a6000-1` trains and scores each task in turn (CLUTRR, MedCalc, ProofWriter, MathGAP) on the A6000 panels, compared with the A6000 the first version, B3 and the final version results. It is stopped automatically at 6:55 am if still running. Its adapters are A6000-trained, so it is a replicate, not the matched V100 result.
- **Changes after launch (December 5, 12:20–1:00 am).** MathGAP's single 4-hour training job was replaced by two 2-hour segments, because the scheduler had not placed it. The ProofWriter and MathGAP evaluation shards were resubmitted with 1:10 and 2:15 h limits (from 1:00 and 1:30), after the A6000 took 41 minutes to score CLUTRR's 900 questions; at the V100's measured 2.2 times slower speed, the old limits would have been too short. CLUTRR's V100 training finished in 60 minutes (11:41 pm to 12:41 am).
- **Result, matched V100 (December 5, all four tasks; REPORT 11.33):** MathGAP 4.3%, CLUTRR 56.3%, ProofWriter 86.7%, MedCalc 21.9%. The first version − B3-CoT: +50.5, +11.0, +9.8, +49.5, every interval above zero, so by the pre-set reading the paper may say the structure beats reasoning-trained fine-tuning on all four formal tasks (dev, one seed). Against B3 (direct): −21.8, −7.0, −2.5, +6.2. No second seed is needed: no task is within 5 points of the first version. On MathGAP 166 of 268 cut-off answers are repeating loops.
- **A6000 replica, three tasks (December 5; REPORT 11.33):** CLUTRR 56.2%, MedCalc 22.3%, ProofWriter 86.5%; the first version leads by 11.3, 48.5 and 9.6 points; against B3 (direct) −6.8, +6.6 and −2.6. MedCalc had 111 answers at the 3,645-token limit. Stopped at 9:39 am during MathGAP scoring (640 of 960), past the 7 am window, because the Mac slept and paused the scheduled stop; resumable.
- **First interim result (A6000 replica, CLUTRR, dev):** B3-CoT 56.2%, below B3 (63.0%; B3 − B3-CoT +6.8, +3.1 to +10.7), the first version (67.6%; +11.3, +7.2 to +15.4) and the final version (84.6%). 32 of 900 answers ran to the 2,048-token limit. B3-CoT's training stories have 2–3 relations while the development panel goes further, which is the likely reason; the matched V100 result decides.

## E5. A coverage guarantee: conformal risk control on the gate

**Question.** Can the gate carry a finite-sample guarantee that error stays at or below the target δ, instead of empirical thresholds only?

**Definition.**
- Split conformal risk control (or Learn-then-Test) over problem groups.
- The calibration set is the dev fit split; the score is the gate's confidence (weakest translation × weakest step, or the method chosen in E3).
- Targets δ ∈ {0.05, 0.10, 0.20} at 1 − α = 0.9.

**Steps.**
1. Implement the calibration as code (CPU).
2. Compare its coverage with the empirical thresholds at the same δ.
3. In E10, check the observed error on held-out data against δ.

**Goal.**
- If the guarantee holds with usable coverage (above 30% at δ = 0.20 on the formal tasks), the paper may say "risk control".
- Otherwise it says "selective prediction" and reports the empirical error.

The product of per-step scores is used only for ranking; it is never presented as a probability, because step errors are correlated.

**Result (December 4, dev; REPORT.md 11.27).** Learn-then-Test on U2's outputs (combined score, one question per independent group, Holm over 153 tests at α = 0.1) certifies thresholds only on CLUTRR (δ = 0.10: 54.2% coverage at 4.1% observed error; δ = 0.20: 69.4% at 5.6%) and MedCalc (δ = 0.20: 45.1% at 0%). It certifies nothing on MathGAP, ProofWriter (only 72 independent theories for calibration) or MuSiQue. **Decision:** the paper says "selective prediction with development-calibrated thresholds" in general. It claims a guarantee only for CLUTRR and MedCalc at the δ values above, and only if E10 confirms them.

**Rerun before the E10 freeze (December 4, after review).** Rerun on CPU after the E2 decision and the ProofWriter all-theory fix, since MathGAP's broken wording and the unscored "Unknown" answers both depress the current result. The number of calibration groups is the binding limit: under Holm over all 153 tests, the first rejection needs at least 143, 70 and 33 accepted groups with zero errors for δ = 0.05, 0.10 and 0.20. MathGAP (96) and ProofWriter (72) therefore cannot certify 5% whatever the translator does. Fixed-sequence testing over cutoffs within each task × target, with Bonferroni over the 15 pairs, lowers this to 98, 48 and 23. Adopt it on development data before the freeze.

**Rerun on the final version (pending the E3 rerun's outputs, December 6).** `e5_group_calibration.py --source <run> --run full --all-theory` (and `--run full-s2`) on the Mac, as E10_PREREGISTRATION requires before the freeze.

## E6. Faithfulness, pointing and early-stopping compute

**Question.** Are the graph's explanations faithful, and does stopping at a failing prefix save compute?

**Readouts** (on the E1/E2 pipeline, dev, then E10):
- **Faithfulness by intervention.** Replace one on-path line with its gold version, or with a corrupted one, and record whether the answer changes. Do the same for off-path lines. On-path changes should move the answer; off-path changes should not (CLUTRR R1: 0 of 23 off-path changes moved the answer).
- **Pointing at the error.** Among wrong answers with a labelled wrong element, how often the weakest element is a wrong one, against chance.
- **One-step oracle repair.** Correct only the weakest element and report the share of wrong answers that become right (CLUTRR fresh set 6: 55%).
- **Early stopping.** Run online prefix stopping against full execution with the same cutoff. Report steps, tokens and seconds saved, and the change in coverage and error. The current pipeline translates and scores every line before it executes the graph (`unified_eval.py`, online gate), so stopping can only save execution. Report measured end-to-end time per item, not only steps avoided, and the agreement on accepted cases (the share of answers accepted by both runs that are identical).

**Goal.** The off-path flip rate is near 0. Pointing is at least 3 times chance on every task with labels. Early stopping saves measurable compute at no loss of coverage at the same error.

**Earliest-error pointing, Stage 1 (December 5, CPU; REPORT.md 11.35).** Pointing at the first element whose score (or the running product of scores) falls below a fit-half threshold finds root errors no better than pointing at the weakest element, on all five tasks; on MuSiQue neither beats chance. Stage 2 (online repair at the first flagged node, which would also give E6 its early-stopping measurement) is not started on pointing grounds; it would need to stand on accuracy, under the 2:1 repair rule. **Early stopping, offline (REPORT.md 11.35):** stopping at the first line or hop below a fit-half cutoff withholds about 90% of wrong answers for about a quarter of right ones on MathGAP and MedCalc (error among kept 4–11%, 37–42% of translations skipped), but on MuSiQue keeps 35–37% error at a balanced cutoff and reaches ~20% only at 11–14% coverage. E6 should measure the time saved on MathGAP and MedCalc with these cutoffs fixed in advance.

## E7. A second non-formal dataset

**Question.** Is the non-formal result specific to MuSiQue?

**Definition.** 2WikiMultiHopQA (preferred: its evidence triples give gold hops), or HotpotQA. Check the licence before download; keep the data in its own folder and read it with isolated Python, as for MuSiQue.

**Steps.**
1. Convert to the hop IR and confirm, as in U0, that the gold IR reproduces the gold answers with gold hop answers supplied.
2. Run the E1 pipeline zero-shot (trained on MuSiQue only). Then fine-tune on the new dataset's training split with the same recipe.
3. Run B1, B2 and the E3 signals.

**Goal.** The trained 0.8B pipeline beats the frozen 0.8B by at least 10 points, and the check ranks answers better than final-token probability. Matching the frozen 4B is a bonus.

**Frozen controls (December 4, dev, local Apple-silicon GPU; REPORT.md 11.27).** On the 500 prepared questions: frozen 0.8B 21.6% exact match directly and 46.4% reasoning first; frozen 4B 67.6% reasoning first. The goal above therefore needs the pipeline at 56.4% or more, and matching the 4B needs 67.6%. The 4B is at 92–93% on comparison questions but only 38–47% on compositional and inference chains, so the pipeline's room is in the chains. Comparisons should be executed in code. The pipeline arms must run on the same platform as these controls, or the controls must be repeated on the V100 (`e7-frozen-dev-1` is queued).

**V100 copy (December 4, 2:54 am; REPORT.md 11.30).** The same three arms on the V100: 21.2%, 44.6% and 66.8%, within 1.8 points of the local GPU (no interval excludes zero). The pipeline arms run on the V100 against these controls, so the goal there is at least 54.6% (44.6% + 10).

**Launch and readout fixed before the run (December 5, about 12:30 pm; user approved launching in small runs).**
- **Comparison hops run in code.** `unified.compare_values` (new) executes the last hop of comparison questions ("same ...?" gives yes/no; earlier/later/older/younger/first/last compares two dates and names the subject), recognised by the trained line format "... The two relevant values in order are #a and #b." With gold decompositions and gold hop answers, it reproduces the gold answer on all 469 dev questions whose gold decomposition passed preparation (`tests/test_e7_compare.py`). MuSiQue graphs are unchanged.
- **Training (first version's MuSiQue budget):** 8,000 decomposition examples (half comparisons) and 8,000 hop reads, hash-chosen from the prepared training split (one read over the 4,096-token limit skipped), the first version's configs (rank-16 LoRA, one epoch, 1,000 updates), seeds 17 and 2 (`make_e7_train.py`; runs `e7-{dec,read}-s{17,2}-1`).
- **Evaluation:** the 500 dev questions in two halves by evidence group (254 and 246). Arm *zs*: first version's selected translator and solver, zero-shot, with U2's seed-2 peers. Arm *tr*: the seed-17 E7 decomposer and reader, with the seed-2 ones as peers. Runs `e7-{zs,tr}-{a,b}-1`, V100, the same GPU type as the frozen controls.
- **Readout (fixed now).** Exact match on all 500, by question type, paired with the frozen 0.8B (reasoning first, 44.6%) and 4B (66.8%) from `e7-frozen-dev-1`. *Accuracy goal:* arm *tr* at least 10 points above the frozen 0.8B (54.6%), with the paired interval of the difference above zero. *Ranking:* on U2's group-disjoint 60/40 split, AURC of "combined" (primary), "own", "cross" and hops-only cross against "final", with paired intervals; the goal is "combined" below "final". *Pointing (criterion 1):* the pre-defined metric (weakest path element under "cross", any labelled element, chance as before); criterion 1 holds on E7 in development only if the 95% interval of pointing minus chance lies above zero. Secondary, labelled as such: the early-stop trade-off of REPORT 11.35.
- **Cost:** decomposer about 1 h and reader about 2 h per seed (scaled from B3-CoT's measured time per token); each evaluation half about 15 minutes plus loading. Limits 1:05, 2:15 and 0:40 (no earlier E7 run to measure; generous margin on evaluation).
- **A6000 replica (user, December 5, 11:30 am), while the V100 queue is blocked:** `e7-a6000-1` on GPU 0 runs, in order, the zero-shot arm on all 500 questions, the four trainings, the trained arm, and the three frozen controls (0.8B direct and reasoning first, 4B reasoning first, 512 tokens), so its comparisons stay on one GPU type. Its adapters are A6000-trained; the matched result is the V100 runs. Estimated about 4–5 hours.
- **A6000 result (December 5, 2:30 pm; REPORT 11.36; development).** Accuracy: trained 78.2% (zero-shot 23.2%; frozen 0.8B 22.2% direct, 45.2% reasoning first; frozen 4B 66.6%). *Goal met:* +33.0 over the frozen 0.8B (+28.1 to +37.7); also +11.6 over the 4B (+7.6 to +15.8), from compositional (+16.8) and inference (+24.0) chains; comparisons level (code executes them). Without the 50 questions whose first hop appears in training: 77.6% against 66.4%. *Ranking: goal not met;* combined 0.139 against final 0.080 (+0.059, +0.011 to +0.112); hops-only scores come within the interval of final but do not beat it. *Pointing: criterion 1 holds* in development (cross, assessment half: 63.3% against 45.1%, +18.2, +1.1 to +35.6, n = 30; all 500: +14.7 to +37.8). One code-comparison bug (an operator word inside a subject's name) fixed after the run; rescoring changes one answer (78.4%); the V100 runs use the launched code and get the same rescoring beside them. **Second answering seed (A6000, 3:30 pm; user):** seed 2 answering, seed 17 scoring: 78.2% again (seed 2 − seed 17: 0.0, −2.0 to +2.0); two-seed mean +11.6 over the 4B (+7.7 to +15.6); pointing 62.5% against 45.4% (+1.0 to +34.2), so criterion 1 holds for both seeds; combined again worse than final (+0.050, +0.006 to +0.100). **E7-B3 launched (3:45 pm, teammate review):** reviewers will ask how much of 78.2% is plain fine-tuning on 8,000 templated questions. `e7-b3-a6000-1` (A6000 GPU 0) trains the 0.8B on the same 8,000 questions whole, with paragraphs, for the pipeline's combined 2,000 updates, answering directly (B3) or after the gold hops written out (B3-CoT; `make_e7_whole.py`), and scores both on the 500 dev questions on the same GPU type. **E7-B3 result (finished 5:52 pm; REPORT 11.36):** B3-CoT 79.2%, level with the pipeline (+1.0 over the two-seed mean, −1.8 to +3.7); B3 (direct) 67.6% (−10.6, −14.3 to −7.0). So the 2WikiMultiHopQA accuracy comes from task supervision, not from the structure. ~~The pipeline ranks far better (0.080 against 0.246).~~ *Corrected 8:35 pm (REPORT 11.37):* that scored only B3-CoT's last line, which copies its answer; on its whole output B3-CoT's AURC is 0.073 against the pipeline's 0.080 (+0.007, −0.017 to +0.031), a tie. The pipeline reads 7.5 times more input tokens and adds only localization here. One seed each. **Hop-line pointing (user, 8:40 pm; `e7-b3cot-lines-a6000-1`, REPORT 11.38):** B3-CoT's least probable hop line is a wrong hop in 84.8% of wrong answers against 57.6% by chance (+14.4 to +38.6; all 500 76.6% against 55.1%), level with the pipeline's reading hops (83.3–90.0% against 60.8%). On 2WikiMultiHopQA the structure adds nothing measurable over a 0.8B trained to write the same hop lines. **Also open for the paper:** E7's decomposer and reader are a separate task-specific pair, not part of the unified multi-task translator of Table 1; adding 2WikiMultiHopQA to the unified mixture would be a later run. **Matched V100 result (all eight jobs 4:15–6:35 pm, fetched 8:28 pm; REPORT 11.36):** trained 78.6% (zero-shot 23.4%); +34.0 over the frozen 0.8B (+29.4 to +39.0; goal met), +11.8 over the frozen 4B (+7.6 to +16.0); pointing (cross, assessment half) 64.3% against 43.6% (+2.4 to +39.5), so criterion 1 holds on the matched platform; ranking fails again (combined 0.140 against final 0.081, +0.012 to +0.113). The same eight comparisons fail; with the fix, 78.8%. **Next:** E10's 2WikiMultiHopQA held-out panel (Section 11.26 draft) is where criterion 1 would be confirmed.

## E8. A second model family and three seeds

**Question.** Do the findings depend on Qwen3.5 or on one training seed?

**Definition.**
- One sub-1B open model from another family, chosen for licence, tokenizer support and size near 0.8B.
- Retrain the translator and step solver on the final mixture.
- Three seeds for every headline arm of E1 and E2.

**Steps.**
1. Choose and pin the model and revision, and check its licence.
2. Run the final pipeline's training and dev evaluation.
3. Report seed means and ranges for every headline number.

**Chosen and started (December 7–8, user).** Second family: **Google Gemma 3 1B, instruction-tuned** (`google/gemma-3-1b-it`, revision dcc83ea8; the base `-pt` model fcf18a2a is also cached). The user accepted the Gemma Terms of Use; the weights were downloaded once on the Mac and copied into both servers' offline caches (checked loading offline on the A6000; the token was used once and stored nowhere). Gemma-derived adapters are Model Derivatives: never committed (.gitignore), and any release needs the terms and a NOTICE file.
- **Code:** a loader overlay (`experiments/10-unified/e8/overlay/model.py`: Qwen checkpoints keep their class, others load through AutoModelForCausalLM) replaces `src/slm_decomposition/model.py` only inside E8 runs, and E8 configs live in `experiments/10-unified/e8/configs/`, so E10's frozen `src/` and `configs/` stay unchanged. Smoke-tested locally (training, adapter save, full evaluation with Gemma's chat format).
- **Moved to the A40 cluster (user, December 8, 1 am):** `e8-gemma-train-a40-1` (one A40, 10.5-hour limit, a small share of that allocation), so every E8 arm runs on one GPU type (the A40); the A6000 copy below was stopped after one segment. Superseded: `e8-gemma-train-a6000-1` (A6000 GPU 1 from 12:24 am): the final version's translator recipe (E2-d mixture, rank 32, 10,000 updates, seed 17) in resumable 1,000-update segments with checkpoints at 2,500/5,000/7,500, then the first version's solver recipe (3,576 updates). About 9 hours of translator training in all, so it resumes after 7 am on whichever GPU is free.
- **Then (development):** checkpoint selection as in E2-d, the hybrid pipeline on the five development panels, own probability against 8-sample self-consistency and P(True) (E3), Learn-then-Test (E5), and matched B3 (whole-question fine-tunes on Gemma, same budget) for the accuracy comparison. One seed first; a second seed only if a headline result is close.
- **Added December 8 (review):** also train **Gemma B3-CoT** (whole-question fine-tunes on gold step-by-step reasoning, the Qwen B3-CoT recipe and output caps) at least on MathGAP and MedCalc, all four formal tasks if the A40 budget allows. Reason: Gemma 3 1B is instruction-tuned and slightly larger than Qwen3.5-0.8B, so a reviewer can ask whether reasoning fine-tuning closes the formal gap Qwen's B3-CoT left (MathGAP 4.3%, MedCalc 21.9%). Every Gemma arm stays on the A40; budget each run before launch (the budget rule in that cluster's local usage guide).
- **Compatibility checks (December 8, 11:56 am):** `e8-gemma-train-a40-1` runs with `HF_HUB_OFFLINE=1` from the copied cache (the configs' `local_files_only: false` is then irrelevant); Gemma 3 1B's `final_logit_softcapping` and `attn_logit_softcapping` are None, so the trainer's and scorer's direct `lm.model` + `lm.lm_head` logits equal `generate()`'s; all 28,603 solver examples fit the 4,096-token limit under Gemma's tokenizer and chat format (longest 3,917, a MuSiQue read; the solver set has no MedCalc rows). The translator segments run about 57 minutes each on the A40, so the 10.5-hour job ends during the solver step (about 5:40 pm PST); the solver is then resubmitted on its own.

**Gemma pipeline evaluation queued (December 9, 10 am; A6000 GPU 0).** `e8-gemma-eval-a6000-1`, built by [`make_e8_eval_specs.py`](../experiments/10-unified/specs/make_e8_eval_specs.py).
- **What it runs:** the Gemma translator (checkpoints 2,500/5,000/7,500/final) with the Gemma step solver, through the frozen hybrid pipeline on the five development panels. Settings match E2-d (`--reject-caps`, per-role LoRA layouts). The checkpoint is chosen by the final version's rule.
- **Code:** the E8 loader overlay and config.
- **Smoke test (Mac, final checkpoint):** 3 MathGAP, 3 MedCalc and 3 MuSiQue questions ran end to end; 3/3, 3/3 and 0/3 right.
- **Queue position:** moved up behind 2a seed 17 (user, December 9, 10 am), ahead of 2a seed 2, Gemma B3-CoT MathGAP and E2 polarity seed 3; about 6 A6000-hours. Watcher `followup-tasks-59`.
- **Read-out (Mac):** against the Gemma whole-question controls and the Qwen final version on the same panels (`runs/a6000/e3e5-e2d-a6000-1`).
- **Whole-question results so far** (seed 17, development): direct answers MathGAP 15.3%, MedCalc 15.5%; reasoning first, MedCalc 14.6% (MathGAP still queued).

**Read-out (December 10; REPORT 11.62; `e8_gemma_readout.py`).** Checkpoint 7,500 was selected. Development accuracy:
- MathGAP 93.2%, CLUTRR 79.0%, ProofWriter 96.7%, MedCalc 68.1%, MuSiQue 23.6%.
- Against the Qwen two-seed mean: +1.6 (−0.1 to +3.2), −6.3, −1.5, −11.2, −13.1.
- Against Gemma's whole-question controls: B3 direct 15.3% and 15.5%; B3-CoT 2.2% on MathGAP and 14.6% on MedCalc. The pipeline leads by 53–91 points.
- Pointing is above chance on all five tasks, but weak on ProofWriter (26.7% against 10.2%; Qwen 68.0%).
- Own-score AURC is 1–2 times Qwen's.
- **Still open:** self-consistency, P(True) and Learn-then-Test for Gemma, and a second seed if a headline becomes close.

**Gemma whole-question controls launched (December 8, 11:10 pm; A40).**
- Four runs, MathGAP and MedCalc, built by [`make_e8_b3_specs.py`](../experiments/10-unified/specs/make_e8_b3_specs.py): `e8-gemma-b3-{quantity,calculator}-a40-1` (direct answer) and `e8-gemma-b3cot-{quantity,calculator}-a40-1` (reasoning first).
- **Recipe:** the Qwen B3 and B3-CoT recipes with only the base model changed. Same training questions and targets, rank-16 LoRA on attention, 1,966 and 654 updates, seed 17, output caps, development panel.
- **Code:** an E8 overlay of `e4_whole_sft.py` that also accepts `--model gemma1b`, so E10's hashed copy stays unchanged.
- **Checks:** every example fits its limit under Gemma's tokenizer (longest 3,758 tokens). Training and evaluation passed local smoke tests.
- **Jobs:** self-continuing 1-hour jobs (`SLMsDecomposition-ops/delta_hourly.py`), with training in segments of 400 (MathGAP) and 200 (MedCalc) updates. Watcher `followup-tasks-56`.

**Goal.**
- The direction of every headline comparison holds for the second family.
- Seed ranges are smaller than the effects claimed. Any finding that flips across seeds is reported as unstable.

## E9. Representation × scope micro-panel (appendix)

**Question.** Does the representation choice (signed equation against literal action fields) interact with context scope (target sentence only against a window), at a power where the 4B is not at ceiling?

**Definition.**
- The teammate's paired-world generator, enlarged to at least 128 paired worlds.
- Harder depths and loose wordings, so that the frozen 4B is below ceiling.
- The 2 × 2 factorial of representation and scope.
- Two-seed cross-scoring, added next to the existing discrete judges.

**Goal.** A clear interaction, with intervals, supporting the action-field version's design. Cross-scoring separates errors where the discrete 0.8B judges accepted every claim (207 of 207, 7 of them wrong). This is appendix material, not a main contribution.

**Dispatch update, December 3.** E9 now includes an independent panel of 128 paired worlds with depths 8, 12, 16, and 24. Each pair changes one signed relation. Gold action and equation executions agree on all 256 questions. The run crosses equation/action and target/preceding-sentence window within each frozen model size. It scores the same parseable claims with two-seed likelihood and a frozen 0.8B three-way judge. The historical 207-claim result is context. Its generator and trained judge are unavailable, and J0–J7 are proposed ablations. [E9 implementation](../experiments/10-unified/analysis/e9_factorial.py)

**Pilot (December 4, 8 items, local GPU; REPORT.md 11.27).** Only the 4B with literal action fields answers (8/8 target, 6/8 window); every equation cell and every 0.8B cell is 0/8. The action prompt has a worked serialization example and the equation prompt has none. **Match the prompts before the full 128-pair run**, or the factorial will measure prompt quality, not representation.

**Prompt matched (December 4, after review).** The pilot's equation failures were format, not sign: the 4B wrote 82 unparseable lines of 136 and 8 wrong ones (stray "None" lines, earlier sentences re-translated). `e9_factorial.py` now gives the equation cells the same worked sentence as the action cells ("Mia would need 12 more mugs to match Charlotte" → "Mia has 12 mugs fewer than Charlotte."), the same "only the line after 'Sentence:'" scope rule and a one-line output instruction. A second pass mirrored the action prompt's scope wording and added "copy a canonical sentence unchanged", because the 4B was answering "None" for sentences already in canonical form. On the pilot, the 4B's equation-target cells went from 0/8 to 6/8 worlds (134 of 136 lines right); the window cells' remaining errors are scope effects, not format. The V100 run was cancelled before it started, and the full run began on A6000 GPU 1 at 1:53 am December 4 (`e9-paired-worlds-a6000-1`). Report it with and without the 4 pilot worlds, on which the prompt was adjusted.

**Result (December 4, 1:53–3:08 am, A6000 GPU 1; REPORT 11.28).** 256 questions, 128 worlds; answer accuracy for the frozen 4B (equation-target / equation-window / action-target / action-window):

| | Equation, target | Equation, window | Action, target | Action, window |
|---|---|---|---|---|
| Frozen 4B | 54.7% | 40.2% | 84.8% | 76.6% |

- **Effects:**
  - action − equation: **+33.2** (+24.8 to +41.8);
  - window − target: −11.3 (−18.2 to −4.5);
  - interaction: +6.3 (−5.9 to +18.4).
- **Without the pilot worlds:** +32.7, −10.1 and +4.8 (−7.7 to +16.9).
- **The goal ("a clear interaction") is not met.** Representation is the large effect, and it grows with depth (depth 24: 90.6% against 37.5%).
- **Frozen 0.8B:** at most 9.8% in any cell.
- **Scorers:**
  - cross-scoring AUROC is 0.977–0.999 on the 4B's claims;
  - the frozen three-way judge rejects about 27% of correct claims, so it is not usable as an all-claims gate.
- **Code:** `experiments/10-unified/analysis/e9_readout.py`, `results/e9_readout.json`.


## E10. Pre-registered held-out test (U3, Gate 4)

**Question.** Do the development results hold on unseen data under a frozen protocol?

**Definition.**
- **Fresh held-out panels for every task**, reserved before any of them is opened:
  - MathGAP new cases in F1/F2;
  - CLUTRR and ProofWriter unseen stories and theories;
  - MedCalc test;
  - MuSiQue groups reserved outside every previously used panel, including both halves of E1's 500 development items (sizing below);
  - E7's dataset if available.
- **MuSiQue size and overlap (checked December 3).** MuSiQue-Ans dev has 2,417 questions, all answerable. 1,917 are outside the 500 used so far. But MuSiQue builds multi-hop questions from shared single-hop questions, and 1,242 of those 1,917 share at least one single-hop question with the 500. Only **675** share none. The training split is fully used by E1, and the test split has no public answers. With the E1-b spread (standard deviation 0.55 per question), the 95% interval on a paired difference is about:
  - ±4.2 points with the 675 clean questions;
  - ±2.5 points with all 1,917.

  **Revised December 3, afternoon (before any of these questions is opened).** The claim is about unseen reasoning components, so the primary split must share none with development. Group structure was checked with the release's single-hop question IDs and supporting paragraphs:
  - Of the 675 questions sharing no single-hop question with the 500, 641 also share no supporting paragraph with them, and 548 also share no answer (MuSiQue's own overlap rule checks answers and supporting paragraphs as well).
  - Questions are not independent within the test either: the 675 form 341 connected groups through shared single-hop questions; the 641 form 322 through shared single-hop questions or paragraphs; all 1,917 form only 490.

  The plan becomes:
  1. **Primary MuSiQue test:** the 641 questions sharing no single-hop question and no supporting paragraph with any development question. Bootstrap by connected group (322 groups).
  2. **Sensitivity:** the 548 that also share no answer.
  3. **Secondary test of new compositions of seen components:** all 1,917, by connected group (475 groups), reported with the overlap.
  4. All 1,917 stay reserved; nothing opens them before the freeze.
  5. **Power is recomputed before any margin is fixed.** Use the within-group correlation of paired differences on development data, resampled the same way. As bounds, ±0.55 × 1.96 / √n gives about ±4.3 points with 641 independent questions and ±6.0 if every group behaved as one question. A 3-point win over the 4B is therefore not detectable with useful power on the primary split. Test 1 is either stated with a larger margin or pooled with E7 as a pre-stated secondary analysis.

  Script: `experiments/10-unified/analysis/e10_musique_overlap.py`, a read-only pass over the release (`musique_ans_v1.0_dev.jsonl`). The split file with its hash is written into the freeze receipt.
- **Frozen beforehand, with SHA-256 hashes:** the pipeline, checkpoints, signals, thresholds, analysis script and data.

**Protocol.** [E10_PREREGISTRATION.md](E10_PREREGISTRATION.md) is the current endpoint and freeze draft. The final version is the formal translator, with seeds 17 and 2. Use canonical problems, stories, theories, source notes, or connected article/hop groups as specified there. Score the same answers for the self-consistency comparison. For system comparisons report the answered and eligible counts, risk at matched attainable coverage, full-coverage accuracy, and end-to-end cost. The formal-only control should share translations, parse eligibility, retry, and formal execution with the hybrid so the reliability comparison can distinguish refusals from score-based selection. Keep the archived B5 rejection rule as its own arm.

**Steps.**
1. Complete the final version E3/E5 development readout and finalize the freeze receipt before held-out inference.
2. Run the specified arms on a common GPU type within each comparison.
3. Score with the frozen script and publish grouped intervals, denominators, and every declared endpoint.
4. Use the fresh all-0.8B formal evidence for the main reliability claim and the reading results to set its scope.

## E11. A fine-tuned hop solver as the reader's fallback (proposed December 7, 2026; development first)

**Order agreed with the user (December 7, 2:15 pm), before building any dataset of our own decompositions:**
1. **Parent problems only** (the cheapest data to gather in practice: questions and answers). The solver already exists: E1-d (answer only) and E1-d-CoT (gold hops written first). `e11-parent-a6000-1` (A6000 GPU 0, started 2:13 pm; `e11_parent_solver.py`) runs "unit tests" on every gold child problem of the 500 development questions (gold earlier answers substituted) for the reader, E1-d and E1-d-CoT, then E1's pipeline with: the reader alone; the parent-trained solver on every hop; and the reader with the parent-trained solver as fallback below τ = 0.5/0.7/0.85/0.95 (taken when its probability is higher), on the fit and assessment halves. τ is chosen on the fit half under E1's 2:1 repair rule.
2. **Provided gold child problems only.** This solver also exists: it is E1's reader (46,613 gold hop reads), the pipeline's current reader; the unit tests and the "reader alone" arm above measure it.
3. **Parent and gold child problems together.** One 0.8B on a balanced mixture of the two existing training sets (`make_e11_mixed.py`; 28,294 updates, the sum of the two budgets), `e11-mixed-train-a6000-1`, chained to start on GPU 0 when option 1 is fetched (about 27 hours); then the same unit tests and pipeline arms with it as reader and as fallback.
4. Only if these fall short: the on-policy dataset below.

**Option 1 result (December 7, 11:10 pm; REPORT 11.52): fails.** Unit tests: reader 65.3%, E1-d 46.7%, E1-d-CoT 25.3% on 1,324 gold child hops; E1-d on every hop 33.6% against the reader's 40.8% on the fit half (stop rule met); fit-selected fallback +1.6 on assessment (−0.8 to +4.4), nothing on merged hops; calibrated selection no better than the reader alone. Option 2's solver is the existing reader. Option 3 (training) is running as a co-training ablation; it does not address merged hops, which only the on-policy dataset (step 4) or a better decomposer can.

**Held-out MuSiQue routing (pre-specified December 7, 11:10 pm, before any held-out 4B output exists; secondary, descriptive).** When `e10-1g-4b-musique-*` lands: route from E1's pipeline (final-hop probability), from E1-d (answer probability) and from E1-d-CoT (whole-output probability) to the frozen 4B at 8,192 tokens, each with its threshold fitted on development data as in `musique_deferral.py` ("match 4B" and "best" operating points from E1's fit half), applied unchanged to the 641 held-out questions; report each cascade against the 4B alone and head to head, with group-bootstrap intervals over the 322 connected groups.

**Question (original plan).** After the 0.8B decomposer writes the hops, can a second 0.8B, fine-tuned on the sub-questions *our* decomposer actually writes, solve the hops the reader gets wrong, and say so with confidence the pipeline can trust? It is called only when the reader's own probability is low, and its answer replaces the reader's only when its calibrated confidence is higher.

**Why (development evidence, REPORT 11.43, 11.50 and the December 7 failure audit).**
- Of 146 wrong answers on E1's assessment half, 39% start with a wrong hop count and 51% with a wrong read (first, middle or last hop); 8% differ only in surface form.
- When our decomposer merges hops (63 of 250 questions), the pipeline scores 17%, but the direct whole-question 0.8B scores 54% on the same questions, so these questions are not harder. A merged hop asks for two lookups in one read, and the reader does one ("Who succeeded the leader of the Bolsheviks…?" → "Lenin").
- The current reader is trained on a different distribution from the one it meets: 46,613 reads from the **gold** decomposition, gold earlier answers, the supporting paragraph guaranteed among the 10. It fits 98% of its training reads and 68% of new ones. At test time it reads our decomposer's merged or templated sub-questions, our own earlier answers and imperfect retrieval.
- Writing the reasoning before the answer helps on held-out MuSiQue (E1-d-CoT 54.3% against 50.4% answering directly), so the solver writes its steps.

**Design.**
1. **Training data from our own decompositions ("on-policy").** Run the chosen decomposer (E1's: the first version's decomposer, greedy) and the current reader over E1-d's 19,938 MuSiQue training questions, using exactly the inference code (retrieval of 10 paragraphs per hop by word overlap, earlier answers substituted). Prefer the questions outside that decomposer's own training set (about 12,000), so its error rate matches test time; report the two parts separately.
2. **Align our hops to the gold chain.** Each of our hops covers a contiguous span of gold hops (the chain is a path). Choose spans by dynamic programming that maximizes word overlap between our hop text and the gold sub-questions of the span, with our last hop ending at the gold last hop. A merged hop's target is the answer of the last gold hop in its span; a hop our decomposer added beyond the gold chain (3% of questions) is dropped. Hand-check 100 alignments before training; proceed only if at least 90% are right.
3. **Inputs and targets.** Input: the original question (as context), the hops solved so far with their answers, the current hop question, and that hop's 10 retrieved paragraphs, exactly as at inference. Target: one line per gold hop inside the span ("Leader of the Bolsheviks in the November Revolution → Vladimir Lenin; Lenin's successor → Joseph Stalin"), then "Value: <answer>". Earlier answers in the input come half from gold and half from the pipeline's own reads (so it learns to work from imperfect context), and the supporting paragraph is left wherever retrieval put it, including absent; when it is absent the target is "Value: unknown", so low confidence has a learned meaning.
4. **Model and budget.** Qwen3.5-0.8B with the reader's recipe (LoRA rank 32, attention and MLP), the same number of updates as E1's reader (11,654), seeds 17 and 2 (the second seed cross-scores the first, as elsewhere). Checkpoint chosen on the fit half by hop accuracy.
5. **Fallback policy inside the pipeline.** The reader answers each hop first. If its own probability is below τ, the solver answers that hop; its answer replaces the reader's only if its calibrated confidence is higher. Both models' confidences are mapped to "probability this hop is right" by isotonic calibration fitted on fit-half hops (gold-aligned labels), because a span probability and a reasoned answer's probability are not on the same scale. τ is chosen on the fit half by accuracy, under E1's repair rule (adopted only if fit-half repairs are at least twice the damages). The accepted answer's calibrated confidence becomes that hop's score for ranking, pointing and routing.

**Arms (development, E1's 250 fit / 250 assessment questions; every arm on one GPU type).**
- A. E1's pipeline (the reader alone), the baseline.
- B. Reader + solver fallback (the proposal).
- C. Solver on every hop (upper bound on what the solver alone can do).
- D. The same fallback with a solver trained on **gold** hops (tests whether training on our own decompositions matters).
- E. B without the original question in the solver's input (tests whether the solver needs the parent question to recover from a wrong sub-question).
- F. B without the written steps (answer only).
- References: E1-d (51.6%), E1-d-CoT (48.4%), the frozen 4B at 512 and 8,192 tokens.

**Success criteria (set before training; assessment half).**
1. B minus A at least +5 points with the 95% group interval above zero.
2. On the hops sent to the solver: the solver is right more often than the reader on the same hops (paired), and repairs are at least twice the damages.
3. Confidence: on those hops, the solver's calibrated confidence separates right from wrong at least as well as the reader's (AUROC), and its expected calibration error is reported. That is the operational meaning of "more confident than the reader": higher confidence when right, not just higher confidence.
4. Ranking: the pipeline's answer score with fallback has AURC no worse than A's; pointing at the wrong hop is reported (it was at chance).
- Stop rule: if C (solver everywhere) is not more accurate than A on the fit half, stop before tuning τ.
- Also reported: time per question, how often the fallback fires, and B against E1-d and E1-d-CoT. Beating them is not a criterion, but if B stays below E1-d-CoT the paper says so.

**After development.** If criteria 1–3 hold, pre-register an addendum (frozen τ, calibration maps, checkpoints) and test on the 641 held-out MuSiQue questions (other arms there are already scored; this system will not be tuned on them) and on E7's 2WikiMultiHopQA held-out panel before its inference.

**Compute (estimates).** Data generation: decomposer plus reader over about 20,000 questions, about 2 GPU-hours. Training: about 10–15 GPU-hours per seed at the reader's budget. Development evaluation of all arms: about 3 GPU-hours. A6000 GPU 0 is free; training can run there, and the development comparison then runs every arm on the A6000 (including re-running E1's pipeline there), so no comparison spans GPU types.

**Risks.**
- Alignment errors in merged hops teach wrong targets (mitigated by the 100-item check).
- With the parent question in its input, the solver may answer the whole question and ignore the hop. Arm E measures this, and the per-hop pointing report shows it.
- Hop-level calibration needs enough fallback hops on the fit half; if fewer than about 100 fire, use a parametric (Platt) map instead of isotonic.
- E10 is frozen; nothing here changes it.

## E13. MedCalc: re-read the least confident parameter (development; user, December 8)

**Why.** On MedCalc's 548 development questions every wrong answer of the final version has at least one parameter extracted wrong (108 and 111 per seed); none is a code error, and code fails to compute only 3–6 questions. About 45% of wrong answers have exactly one wrong parameter, and in about 60% of those it is the least confident one, so a perfect re-read of that one parameter would fix 31–32 answers (+5.7 points; 79.7% to about 85.4%). Accuracy falls with the number of parameters (91% with 1–2, 52.5% with 11 or more; risk scores 53%).

**Run.** `medcalc-reread-a40-1` (one A40, 2-hour limit; `medcalc_reread.py`): both seeds' translators extract every parameter (baseline), then the least confident parameter is read again by the other seed's translator, the MedCalc-only translator, and 4 samples of the same translator; code recomputes each answer offline. Rules (replace when more confident, below a confidence threshold, the most confident of all, the samples' majority) are chosen on the fit half under the 2:1 repair rule and reported on the assessment half and all 548, with the oracle (gold value) as the ceiling. Baseline and re-reads run on the same A40. E10 is unaffected.

## First development wave

The existing controls support putting E1 and E2 first. The E1 corpus contains 46,613 gold reads and 19,938 answerable questions. Both readers and both decomposers train for two epochs. The whole-question control has 16,640 optimizer updates, matching one reader and one decomposer together. The 250 fit and 250 assessment IDs are fixed by a group hash. Checkpoint, cross-scoring threshold and repair choices use the fit half. The assessment reports the repair-to-damage guardrail independently.

The action-field version screen changes 7,065 MathGAP statement prompts and targets in the original capped mixture. Its conversion table explicitly maps literal phrases including “to match” to signs. This is a test of a hand-specified conversion with learned literal extraction. The rank-32 version screen combines higher rank, additional MLP projections, two epochs and task-balanced updates. Its effect is measured as a training recipe. Each screen uses its own platform-matched the first version and task-specific controls. E2-c can reuse the four existing single-task translators and needs the selected MuSiQue decomposer for the five-task comparison.

E4 protocol fix (December 3). The first frozen 0.8B direct run allowed 32 output tokens and cut off 5,462 of 6,912 answers, so it is not used. Both 0.8B arms were rerun with 512 tokens, three shards each and saving every 128 questions (`e4-frozen-08b-direct-2`, `e4-frozen-08b-cot-2`). The frozen 4B arm on the old script (`e4-frozen-4b-dev-1`, 9-hour limit) has a checkpointed rerun (`e4-frozen-4b-cot-2`) queued behind it. That rerun starts only if the old job fails or times out. The old script also used 512 tokens for the reasoning-first arm, so either 4B result is comparable with the 0.8B reruns. **Update (December 3, 9:50 pm):** the old 4B job timed out without saving, and the 0.8B reruns at 512 tokens were cut off mid-reasoning on 915–943 of 960 MathGAP passages and 919–1,821 of 4,004 ProofWriter items. The 512-token 4B rerun was therefore cancelled before it started and resubmitted with 2,048 output tokens (`e4-frozen-4b-cot-3a`/`-3b`, three shards each, six in all). For B1 to match, both 0.8B arms were resubmitted at 2,048 tokens on MathGAP and ProofWriter (`e4-frozen-08b-direct-3`, `e4-frozen-08b-cot-3`); the other three tasks keep their 512-token results, where few answers were cut off (MuSiQue 0 and 113 of 500; CLUTRR 7 and 144 of 900; MedCalc 55 and 244 of 548, the last worth re-checking).

The E3 pilot scores eight-sample agreement and whole-answer P(True) on fixed U2 predictions. It carries over U2's group-disjoint calibration and reports the direct cost of the extra samples and scoring passes. The E4 frozen B1/B2 controls can run before the final E1 and E2 models are selected.

The V100 queue now uses shorter limits for the five E3 pilots, the two E1 decomposer training jobs and the E2 action-field screen. E4 runs as independent one-GPU jobs for the two 0.8B arms and the 4B arm, respectively. The comparison runs locally after both sets of outputs are fetched and verified. [E4 split specification](../experiments/10-unified/specs/make_e4_split.py)

E5 will need a risk definition and a calibration procedure that account for complete problem groups and the search over thresholds. Its guarantees apply under the assumptions of that procedure. E6–E8 depend on the prior model or signal choices. The original E9 reproduction requires the teammate’s generator and trained judge. An independent paired-world run can proceed from the documented design. E10 needs a fresh reservation and a frozen evaluation protocol before inference.

</details>
