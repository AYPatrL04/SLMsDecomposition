# Small Language Models for Long Reasoning Chains: Results Report

*Status: December 10, 2026, 4:30 pm PST. New since the last update (Section 11.63, run status, no new scored results): scheduled at the user's request are the final version's third seed on the held-out panels (three V100 jobs, queued; ~6–9 pm) and Gemma 3 1B's self-consistency and P(True) on development (A6000 GPU 0, started 4:10 pm; ~3:30–5 am December 11). 2a seed 2's held-out jobs were cut off at their time limits and resubmitted with longer limits (CLUTRR ~6–8 pm, MathGAP ~7–9 pm). 3:30 pm (Section 11.62): **the final version's third seed keeps the trained wording ("to match" 99.5%) but reads two of the three held-out frames at only 75–82%** (seeds 17 and 2: 95–99%). Its other tasks are within 2.5 points of the first two seeds. **Gemma 3 1B repeats the formal result** (development): its pipeline beats Gemma's direct and reasoning-first fine-tunes by 53–91 points on MathGAP and MedCalc (Gemma B3-CoT MathGAP 2.2%). It is level with Qwen on MathGAP and 6–13 points lower on CLUTRR, MedCalc and MuSiQue. **2a, the whole-passage translator, two seeds:** 10.6 (MathGAP) and 19.8 (CLUTRR) points below the per-sentence final version. It is level on the plainest wording and falls 25–38 points behind on the deepest and longest passages, without truncation. Held-out seed 17 shows the same (−13.7, −17.9). **Held-out endpoint 3b on the formal tasks** (now computed): the final version leads B3 by 6.0–63.6 points and B3-CoT (two seeds) by 8.2–82.2 points on every task, and the archived formal-only B5 by 0.5–1.1 (level on MathGAP). 2a seed 2's held-out jobs run on the V100 until about 4 pm. 9:20 pm December 9 (Section 11.61, run status, no scored comparison yet): the Gemma pipeline evaluation finished. The selected checkpoint (7,500 updates) scores 93.2% MathGAP, 79.0% CLUTRR, 96.7% ProofWriter, 68.1% MedCalc and 23.6% MuSiQue on development. Paired comparisons with Gemma's whole-question controls and the Qwen final version have not been run yet. All eight descriptive held-out V100 jobs (B3-CoT seed 2; 2a seed 17) are done and fetched, and scoring on the Mac is pending. 2a seed 2 is evaluating checkpoints (~11:30 pm – 12:15 am December 10), then Gemma B3-CoT MathGAP (~12:30–4:30 am) and the final version's seed 3 (~4–8:30 am). 2:15 pm (Section 11.60, run status): 2a seed 17 finished (checkpoint 1,000 selected: MathGAP 82.7%, CLUTRR 66.1%; the comparison with the final version waits for seed 2). The Gemma pipeline evaluation is running (~7–11 pm), then 2a seed 2 (~12:30–4:30 am December 10), Gemma B3-CoT MathGAP (~4–9 am) and the final version's seed 3 (~7:30 am – 12:30 pm). 1:30 pm (Section 11.59, held-out, descriptive): **two held-out reading results reverse development claims:** on 1,000 held-out 2WikiMultiHopQA questions B3-CoT beats the pipeline by 3.0 points (0.8 to 5.1), and on held-out MuSiQue routing the pipeline's least confident questions to the 4B no longer beats the 4B (+2.2, −1.2 to +5.6), while routing from E1-d-CoT does (+4.5, 1.1 to 7.9). Pointing's chance comparator counts every labelled element of the question (the paper had said path elements); with path elements only, all 20 tests still hold but CLUTRR's lower bound is +0.24, below the margin. Amendments 4–7 overstated that nothing held-out had been read (MuSiQue 3b had been); a correction note was added and the paper updated. 10:30 am (Section 11.58, development): **B3-CoT seed 2 replicates seed 17** (first version − B3-CoT +50.4, +9.4, +11.2, +50.5 points; every interval above zero). **Gemma whole-question controls:** direct answers 15.3% MathGAP and 15.5% MedCalc, reasoning first 14.6% MedCalc. **E11 option 3:** the 0.8B co-trained on child reads and parent questions is nearly as good a child solver as the reader (62.5% against 65.3%; E1-d 46.7%), and as the reader’s fallback adds +3.6 (0.0 to +7.2) on the assessment half; it barely touches merged-hop questions. 2a was cut to three checkpoints and restarted at 9:45 am after another user’s job left GPU 0; the Gemma pipeline evaluation is queued next (~7–10 pm), then 2a seed 2 (~4–10 am December 10). 12:40 am (Section 11.57, development): **E13, re-reading MedCalc's least confident value with the other seed's translator, adds about 2 points** (assessment +1.8, −1.4 to +5.0, and +2.7, 0.0 to +5.5; repairs 9/5 and 8/2), about a third of the +7-point ceiling of knowing that value. The MedCalc-only translator and sampling add nothing. B3-CoT seed 2's CLUTRR training is done; the Gemma solver is on its last segment. 12:25 am (Section 11.56, run status, no new scored results): the A40 cluster was dropped (nothing started there in six hours). E8 moved to the A6000, the MedCalc reread to the V100 (finished 12:17 am), and B3-CoT seed 2 was added on the V100. 2a seed 17 finishes about 4 am and seed 2 about 9:30 am; the Gemma solver about 1:30 am and most Gemma controls by 5 am. 9:40 pm December 8 (Section 11.55, held-out): **E10 is scored; all 20 Holm-corrected tests hold** (accuracy against the task-specific translators, ranking against self-consistency, pointing, selective risk; MuSiQue and 2WikiMultiHopQA ranking and pointing). CLUTRR is close on ranking and pointing. Structural refusal alone meets the risk targets on three formal tasks, and the frozen pointer reaches only 12–13% of CLUTRR failures. The weakest translated line, a rule recorded beforehand, repairs 39–73% of failures when replaced by its gold line, against 3–15% for a random line. 5:35 pm (Section 11.54, run status, no new scored results): E10 is 24 of 35 jobs done, 5 running and 6 queued, complete most likely during December 9; E11 option 3 finishes training about 6:30 pm; the final version's third seed then resumes its scoring on the A6000 (about 10–11 pm); E8's Gemma translator is trained and its solver is resubmitted on its own at 5:42 pm (about 9:30–10:30 pm). 12:05 pm (Section 11.53, progress, no new scored results): E10 inference is 13 of 35 jobs done (all final-version answers in; still blind); the final version's third seed is fully trained (its scoring resumes this evening); E8 is training the final version's recipe on Google Gemma 3 1B on A40 GPUs (segment 5 of 10), with Gemma B3 and B3-CoT planned; a small A40 allocation is set up as a new GPU resource. 11:10 pm December 7 (Section 11.52): E11 option 1 fails. A 0.8B trained only on whole MuSiQue questions solves 46.7% of gold child hops against the reader's 65.3%, is worse than the reader on every hop in the pipeline (fit 33.6% against 40.8%, tripping E11's stop rule), and as a fallback adds +1.6 (−0.8 to +4.4), none of it on merged-hop questions; calibrating its confidence does not help. Sixth teammate review adopted (E10 scored once at the end; held-out routing from E1-d/E1-d-CoT pre-specified; freeze verification ignores macOS sidecars). E10's final-version runs are all fetched. 1:40 pm (Section 11.51): first held-out E10 results (MuSiQue, 641 questions): the whole-question 0.8B trained on the gold hops scores 54.3%, **8.0 points above E1's pipeline (46.3%; +2.7 to +13.2)**; answering directly it scores 50.4% (+4.1, inconclusive), so the development lead of the direct model does not hold. The abstract now quotes the held-out numbers. The pending E10 jobs were resubmitted as 35 one-GPU jobs (amendment 2); the frozen analysis choices are confirmed. 12:55 pm (Section 11.50): **E1-d, the 0.8B fine-tuned on whole MuSiQue questions answering directly, scores 51.6% on E1's assessment half, 10.0 points above the pipeline (+3.2 to +17.2)** and 3.2 above E1-d-CoT (inconclusive), level with the 4B at 512 tokens, at a quarter of the pipeline's time, and it ranks its answers better (AURC 0.306 against 0.349). The gold hops add nothing; the abstract now says so. E1-d's held-out arm is launched (E10 amendment 1). 10:10 am (Section 11.49): **E10 is frozen and launched** (receipt `experiments/10-unified/e10/freeze.json`, 9:57 am). Held-out panels: 1,280 fresh MathGAP passages, 1,800 fresh CLUTRR stories, 8,008 ProofWriter test questions, MedCalc's 1,100 test items and MuSiQue's 641-question split; references kept off the cluster. Ten V100 jobs submitted (the final version per seed, self-consistency, task-specific translators, B3, B3-CoT, B5, E1's MuSiQue pipeline, E1-d-CoT, the 4B at 8,192); E1-d and E7 follow. 9:15 am (Section 11.48, fifth teammate review): E5 with the producing adapter's own score alone certifies the same four formal tasks as the two-seed score (one exception: V100 seed 2 ProofWriter only at 20%); the path-matched code-only control E10 asks for (the hybrid's own lines, path-based eligibility, no retry) equals the final version on MathGAP and ProofWriter and trails it by 0.4–0.9 points on CLUTRR and MedCalc, so the learned fallback adds little and B5's ProofWriter losses came from whole-theory rejection; B5's two MathGAP wins per seed come from a missing graph-shape check and separate translation passes, not a bug; Table 1 now shows the final version on the V100. 6:25 am (Section 11.47): E3 and E5 on the final version with both seeds. The translator's own probability ranks answers better than 8-sample self-consistency on MathGAP, ProofWriter and MedCalc and worse on CLUTRR, where wrong answers vary across samples (6 of 21 unanimous); the second adapter adds at most 0.005 AURC. Learn-then-Test now certifies thresholds on all four formal tasks with both seeds (first version: two). The path-matched code-only control trails the final version by 0.0–2.4 points, again mostly through malformed lines; B3's second seed leaves the final version 9.6–63.4 points ahead. The abstract's self-consistency sentence changed. 4:45 am (Section 11.46): the final version on the V100 gives the same answers as on the A6000 (99.1–100% identical on the formal tasks), and on one GPU type it leads the frozen 4B at 8,192 tokens on MathGAP by 36.8 points over two seeds (CI +33.2 to +40.6), above even the 4B's ceiling if every cut-off answer were right; MuSiQue stays 20.3 points below. December 6, 11:05 pm (Section 11.45, fourth teammate review): routing MuSiQue questions from E1-d-CoT to the frozen 4B under the same fit-half rule never beats the 4B alone (all intervals include zero), while the pipeline's cascade does at every budget; head to head the two cascades cannot be separated (11 of 12 intervals include zero), so the pipeline's routing edge is its sharper ranking, not complementarity. ProofWriter under the all-theory rule: the first version's scores beat B5's abstention over the whole curve (AURC 0.005 cross, 0.014 own, against 0.031), replacing the stale "up to 44% coverage". Abstract changed: token probability, even the producing adapter's alone, is credited for local-error detection (a second seed adds little), and the accuracy advantage is stated as limited to formal execution, with the MuSiQue result (a hop-trained whole-question 0.8B is 6.8 points more accurate). Table 1's MuSiQue row, Section 11.41's AUROC gap (7.0–14.3, not 8.7–11.1) and FUTURE's arm names fixed. E2-d now runs on the V100 (job 56299325, started 11:04 pm, about 3–5 am December 7). 7:35 pm (Section 11.44): E1-d-CoT, the matched 0.8B trained on E1-d's MuSiQue questions to write the gold hops before answering, scores 48.4% on E1's assessment half, **6.8 points above E1's pipeline** (41.6%; +0.8 to +12.8) at 40% of its time, level with the frozen 4B at 512 tokens (48.8%) and 11.2 below it at 8,192. It writes the gold hop count on 82% of questions (the decomposer 72%). Ranking: the pipeline separates its answers more sharply (AUROC 0.81 against 0.73 on E1-d-CoT's whole output) but has the same AURC (0.349 against 0.344). Pointing: E1-d-CoT's least probable hop line is at chance (66.7% against 64.9%); the pipeline's weakest read is above chance on questions with the gold hop count (84.9–88.4% against 71.0%; post hoc); neither names the first wrong hop. E1-d (direct) still pending, so whether the traces or the data help is open. Paper, FUTURE and web report updated; abstract unchanged. 4:55 pm (Section 11.43, diagnostic): on MuSiQue the 0.8B hop reader is not the limit. A frozen 4B as hop reader in the same pipeline scores 34.8% against 34.6% with the 0.8B reader (the 4B answering whole questions: 57.0%); E1's reader fits 98.1% of its training reads but 68.2% of new ones; surface form costs every system 10–14 points, the 4B as much. The losses are in decomposition (wrong hop count on 28% of questions) and hop-to-hop handoff. 2:05 pm: B4 over the 4B's finished 8,192-token reasoning still ranks near chance (AUROC 0.48–0.58) and below the 4B's whole-output score on every task (0.60–0.68), so Section 11.34's conclusion holds (Section 11.41); self-consistency checked per item, it misses the current translator's systematic errors (Section 11.42). 1:20 pm (Section 11.42, preliminary, one seed): on the current recipe, cross-scoring ranks answers better than 8-sample self-consistency on MathGAP, ProofWriter and MedCalc (CLUTRR and MuSiQue inconclusive) at 3–10% of its added time; the second seed adds nothing over the translator's own probability; waiting for seed 2 before any paper change. 8:55 am (Section 11.41): the frozen 4B with its cut-off answers rerun at 8,192 output tokens scores 54.9% on MathGAP (25.9% at 2,048), level with the first version (54.8%; −4.0 to +3.9), so the first version can no longer be shown ahead of the 4B there; the first version still leads on CLUTRR (+20.4, now closed in its favour), ProofWriter (+23.8) and MedCalc (+9.5). On MuSiQue the 4B reaches 57.0% (59.6% on E1's assessment half, 18.0 above E1's pipeline), and routing the pipeline's least confident questions to it still beats it alone (63.2% against 59.6%, +1.2 to +6.4, at 40.1 against 42.7 seconds per question). Paper updated; abstract unchanged. E1-d-CoT moved to GPU 0 at 8:43 am. 11:55 pm December 5 (Section 11.40): the user's revisions of E10 and FUTURE_EXPERIMENTS are consistent with the evidence (two points to settle before the freeze: the GPU type of the thresholds, and the code-only control); E1-d-CoT, the matched reasoning-trained 0.8B for MuSiQue (E1-d's questions, prompts and 16,640 updates, gold hop traces as targets), is training on A6000 GPU 1 and moves to GPU 0 after the E3 rerun. 9:10 pm (Section 11.39): after a third teammate review, (1) the CLUTRR answer AUROC of 0.96 counted refused stories as score 0; among answered items it is 0.62, below B3's 0.70, so the paper now claims lower selective risk (AURC lower on every formal task), not better ranking; (2) whole-question arms now save the whole-output score and ProofWriter's all-theory rule is in the code; (3) on MuSiQue, answering with the pipeline and sending its least confident questions to the frozen 4B beats the 4B alone at about its compute (53.6% against 48.8% at 512 tokens, +1.2 to +8.4; 59.2% against 55.2% at 2,048, +1.6 to +6.8), added to the paper and abstract; (4) the E3 and E5 rerun on the final version is running on the A6000 (started 9:05 pm, about 11 am December 6). 8:50 pm (Section 11.38): B3-CoT's own hop lines, scored with its adapter, also point at the wrong hop on 2WikiMultiHopQA: its least probable hop line is a wrong one in 84.8% of wrong answers against 57.6% by chance (+14.4 to +38.6; all 500: 76.6% against 55.1%), level with the pipeline's reading hops (83.3–90.0% against 60.8%). So on that task the structure adds nothing measurable over a 0.8B trained to write the same hop lines (accuracy, ranking and hop-level pointing are level); the paper and abstract say so. 8:35 pm (Section 11.37): a teammate review found that reasoning-first baselines were scored by the probability of their last line ("Answer: X"), which B3-CoT copies from the line before. Rescored on the whole output from the same saved generations, B3-CoT on 2WikiMultiHopQA ranks its answers as well as the pipeline (AURC 0.073 against 0.080; difference −0.017 to +0.031), so the earlier claim that the pipeline ranks far better there (0.080 against 0.246) is withdrawn, in the paper and abstract too; on that task the pipeline adds localization only. The formal-task results, the comparison with B3 (direct answers) and B4 are unaffected; the frozen 4B on E7 still ranks below the pipeline (−0.035, −0.072 to −0.002). E10 now scores reasoning-first baselines on their whole output. 8:30 pm (Section 11.36): the matched V100 run of E7 repeats the A6000 replica: the trained pipeline scores 78.6% (78.8% with the comparison fix), +34.0 over the frozen 0.8B (+29.4 to +39.0; goal met) and +11.8 over the frozen 4B (+7.6 to +16.0); its weakest cross-scored element points at a wrong one in 64.3% of wrong answers against 43.6% by chance (+2.4 to +39.5), so criterion 1 holds on the matched platform; ranking again fails (combined 0.140 against final 0.081). 6:35 pm: E7-B3, the matched whole-question control on 2WikiMultiHopQA (A6000, finished 5:52 pm): the 0.8B fine-tuned on the same 8,000 questions whole, with the pipeline's 2,000 updates, scores 79.2% when trained to write the gold hops first, level with the pipeline (+1.0, −1.8 to +3.7), and 67.6% answering directly (−10.6). So the pipeline's 11.6-point lead over the frozen 4B there comes from task supervision, not from the structure. ~~What the structure adds is ranking and pointing: the pipeline's final-hop probability ranks answers far better (AURC 0.080 against 0.246; difference −0.166, −0.241 to −0.104; most confident half 5.0% wrong against 27.7%), while the whole-question model's answer probability ranks below chance (AUROC 0.42); the pipeline reads 7.5 times more input tokens.~~ (ranking part withdrawn at 8:35 pm: it scored only B3-CoT's last line; Section 11.37) 4:00 pm: after a teammate review, and with the non-formal pointing margin set to "above chance" by the user, criterion 2 is restated before the E10 freeze (on multi-hop tasks the final hop's probability is the ranking score; no claim that the weakest element beats it), and E7-B3, the matched whole-question control on 2WikiMultiHopQA, is running on the A6000 (started 3:45 pm). 3:35 pm: E7 on 2WikiMultiHopQA, replicated on the A6000 (development), now with two answering seeds: both score 78.2% (two-seed mean +11.6 over the frozen 4B, +7.7 to +15.6), pointing is above chance for both (63.3% and 62.5% against 45%), and ranking fails for both. The pipeline trained on 2WikiMultiHopQA with the first version's budget scores 78.2% on 500 dev questions, 33.0 points above the frozen 0.8B (+28.1 to +37.7; goal met) and 11.6 above the frozen 4B (+7.6 to +15.8), mostly on compositional and inference chains; comparisons run in code. Its weakest element (cross) points at a wrong one in 63.3% of wrong answers against 45.1% by chance (+1.1 to +35.6; 70.1% against 44.1% on all 500), so criterion 1 holds on a non-formal task in development for the first time. Ranking fails: the final hop's own probability (AURC 0.080) beats "combined" (0.139). Zero-shot (first version, trained on MuSiQue) scores 23.2%. The matched V100 runs are queued. Section 11.35 (11:40 am): pointing at the earliest low-confidence element (first below a fit-half threshold, or where the running product of scores drops below it) finds errors no better than pointing at the weakest element, on any of the five tasks; on MuSiQue neither is above chance, also when only root errors (not inherited hop errors) count. Section 11.34 (10:20 am): E1's revised evaluation fails its pre-set rule. The best choices on the fit half (first version's decomposer, the larger seed-17 reader, greedy selection) score 41.6% on the assessment half, level with the first version (42.0%) and 7.2 points below the frozen 4B at 512 tokens (−14.4 to −0.8; 13.6 below it at 2,048 tokens). The paper follows Fallback A: MuSiQue is an accuracy gap to the 4B. B4, the post-hoc claim gate over the frozen 4B's reasoning scored by the same 0.8B adapters, ranks answers near chance (AUROC 0.48–0.58), below the 4B's own answer probability on every task. Section 11.33 (9:50 am): rank-32 version's second seed scores 36.0% on MuSiQue (seed 17: 39.2%), so seed for seed the final version is not below it on MuSiQue (+0.4), and over two seeds each the gap is −0.9 (−2.7 to +0.8); MedCalc now shows a small cost instead (−3.5 seed for seed, −1.9 over both seeds, −3.6 to −0.3); the user chose the two-seed reading, so the final version passes and is the recipe for E10. B3-CoT, the matched V100 result: the 0.8B fine-tuned on gold step-by-step reasoning with B3's budget scores 4.3% (MathGAP), 56.3% (CLUTRR), 86.7% (ProofWriter) and 21.9% (MedCalc), 9.8–50.5 points below the first version on every formal task and below direct-answer tuning on three of them. Section 11.32 (December 4, 11:15 pm): final version's second seed repeats the wording fix ("to match" 99.8%, held-out frames 95.0–98.7%) and also the MuSiQue drop: 2.8 points below the rank-32 version, 2.5 points averaged over both seeds (−5.0 to −0.3), past the pre-set 2-point limit, so by the rule set beforehand the final version's recipe needs a MuSiQue-preserving change or falls back to E2-c (the user chose to decide after the rank-32 version's seed 2, which is running). Seed 2's MathGAP is 88.8% (seed 17 94.6%); the difference is other wordings and graph shape, not polarity. E1's readers are selected and add nothing on their own (41.6% and 40.8% against the first version's 42.0%). Section 11.31 (8:00 pm): the frozen 4B reasoning first with 2,048 output tokens scores 53.2% on MuSiQue (46.0% at 512 tokens; 55.2% on E1's assessment half, against 48.8%) and 25.9%, 30.8%, 70.9% and 60.6% on MathGAP, CLUTRR, ProofWriter and MedCalc, 10.8–36.6 points below the first version (still cut off on 67% of MathGAP and 42% of CLUTRR items). B5 reread: a learned step lies on the first version's answer path for only 5 of the 144 items the first version alone gets right; the rest, including all 121 on ProofWriter, come from B5 rejecting a whole translation over a malformed line the first version does not need, so B5 does not isolate the fallback (Section 11.29 corrected). At matched coverage, U2's scores beat B5's own abstention clearly only on CLUTRR (because U2 answers fewer questions) and on ProofWriter up to the 44% coverage they reach; on MathGAP the cross-score is worse than the own score. Section 11.30 (12:30 pm): with 2,048 output tokens the frozen 0.8B still scores about 0% on MathGAP (cut off on 77–83% of passages) and 49–54% on ProofWriter, 43–48 points below the first version. E7's frozen controls repeated on the V100 agree with the local GPU within 1.8 points, so E7's goal there is at least 54.6%. B4's post-hoc gate over B3's direct answers has only the answer to score and ranks worse than B3's own probability on every task. Section 11.29 (11:45 am): B5, the formal-only pipeline (first version's translator and code solvers with no learned fallback), is never right where the first version is wrong; the first version leads by 0.0 (MathGAP, identical answers), 2.1 (CLUTRR), 3.0 (ProofWriter) and 0.7 points (MedCalc). Section 11.28 (8:50 am): final version's polarity counterexamples fix MathGAP's held-out wording. The three held-out frames are read correctly 97.5–99.5% of the time (rank-32 version: 1–6%), "to match" 99.8% (rank-32 version: 7.2%), and MathGAP rises to 94.6%, 11 points above the task-specific translator. CLUTRR and MedCalc keep the rank-32 version's gains, but MuSiQue falls 2.2 points (interval includes zero), one question past the pre-set 2-point limit; both second seeds now run on the A6000 (final version's first). The full E9 factorial finds that literal action fields beat signed equations by 33 points for the frozen 4B, with no clear interaction with scope. Section 11.27 (December 4, 2:05 am) covers B3, the matched whole-question fine-tunes and the fair accuracy bar, plus E5 and E7. Still running: B3-CoT, the 0.8B fine-tuned on gold step-by-step reasoning with B3's budget (launched about 11:40 pm: an early replica on A6000 GPU 1 until 7 am, and the matched V100 runs, 5 training and 12 evaluation jobs; first interim result, A6000 CLUTRR: 56.2%, below B3's 63.0% and the first version's 67.6%); the frozen 4B rerun at 8,192 tokens, resplit into 14 one-GPU jobs; and on the V100 cluster (watchers paused from about 3:40 am until the cluster login is renewed) the revised E1 evaluation, B4 over the frozen 4B, E1's whole-question control (the 4B rerun covers the 1,337 questions cut off at 2,048 tokens; only 3 are repetition loops, so the MathGAP and CLUTRR comparisons with the first version stay open until it finishes). Section 11.12 lists every study. Development results are labelled as such; pre-registered tests used unseen data.*

For the design, see the [experiment plan](LEARNED_PIPELINE_EXPERIMENT_PLAN.md); for the frozen tests, see the [analysis specification](../experiments/1-ladder/LADDER_ANALYSIS_SPEC.md).

## How this report is organised

The section numbers are kept stable because the plan, the READMEs and the web report cite them.

**Names of our pipeline versions** (renamed December 6; run folders and file names keep the old codes):
- **First version** (formerly U1): one shared 0.8B translator, LoRA rank 16 on attention only, plus one shared 0.8B step solver, with code executing formal steps ("the hybrid" in the paper's Table 1). Run folders `u1-*`.
- **Rank-32 version** (formerly E2-b): the same with a larger shared adapter, rank 32 on attention and MLP, two epochs. Run folders `e2-capacity-*`.
- **Final version** (formerly E2-d): the rank-32 version trained with 400 extra MathGAP sentences reworded so that "more" can go with having fewer; the recipe for the held-out test (E10). Run folders `e2-polarity-*`, `e3e5-e2d-*`.
- **Action-field version** (formerly E2-a): a diagnostic translator writing action fields with the sign set by code; not pursued.
- Other study codes (U0, U2, E1–E10, B1–B5) are unchanged; E2-c (per-task adapters) was an option never run.

| Part | Sections | What it covers |
|---|---|---|
| Component ladder (P1–P5, November 22–25) | 1–10 | One 4B adapter replaces programmed parts of a MathGAP solver one at a time; three seeds; Holm-corrected confirmation |
| Translation: the model only translates, code solves | 11.1–11.11, 11.13 | CLUTRR, ProofWriter and MedCalc; choice among sampled translations; rules first; fresh test sets |
| Reliability: knowing when to stop and where it went wrong | 11.7, 11.8, 11.16 | The risk–coverage ledger, pointing at the wrong sentence, sampling only where unsure |
| Step solving with the structure supplied | 11.14 | B0: trained and frozen step solvers at 0.8B, 2B and 4B; the step checks (SBD, SBD2, SBD3) |
| Design reading | 11.15 | Model, code or both for each part, and the smallest neural setup |
| The graph built from translations, end to end | 11.17–11.19, 11.21, 11.22 | G0/G1 (graph checks and review), C1-dev (solver on translated graphs), TR1 (re-translation), B1 (pre-registered, fresh passages), C1S (seeds) |
| A task code cannot solve | 11.20, 11.23 | MuSiQue: frozen-model pilot (D0) and the unified pipeline |
| One pipeline across five task families | 11.23, 11.24 | U0 (one format), the first version (one translator and one step solver), U2 (which signal predicts failure), MuSiQue retrieval and hop controls |
| First development wave for the paper plan | 11.25 | E1 decomposer (MuSiQue), E3 standard uncertainty baselines, E2 higher-capacity translator, the "to match" analysis and the action-field diagnostic the action-field version (MathGAP), E4 protocol fix and frozen 0.8B controls, outside reviews and the resulting plan changes (final version, revised E1 evaluation, E10 split) |
| Matched baselines and calibration (December 4) | 11.27 | E4 B3 (whole-question fine-tunes with the first version's update budget), E5 (Learn-then-Test calibration), E7 frozen controls on 2WikiMultiHopQA, and an 8-item E9 pilot |
| The MathGAP fix and the E9 factorial (December 4) | 11.28 | Final version polarity counterexamples (held-out frames, all tasks, against B3 on one GPU type) and the full 128-world E9 factorial |
| The formal-only baseline (December 4) | 11.29 | E4 B5: first version's translator and code solvers without the learned fallback, paired with the first version on four formal tasks |
| Three more V100 runs (December 4) | 11.30 | The frozen 0.8B at 2,048 tokens (MathGAP, ProofWriter), E7's frozen controls repeated on the V100, and B4's gate over B3's formal answers |
| The frozen 4B, B5 reread, matched coverage (December 4) | 11.31 | The frozen 4B at 2,048 tokens on all five panels; what actually separates B5 from the first version; abstention rules compared at equal coverage |
| Final version's second seed (December 4) | 11.32 | The wording fix and the MuSiQue drop both repeat; seed 2's lower MathGAP comes from other wordings |
| E7 on 2WikiMultiHopQA (December 5) | 11.36 | The trained pipeline above the frozen 4B (78.2% against 66.6%, A6000, development), but a reasoning-trained whole-question 0.8B with the same budget matches it (79.2%; *on 1,000 held-out questions it is 3.0 points more accurate, Section 11.59*) and, scored on its whole output, ranks its answers as well (AURC 0.073 against 0.080); pointing above chance, the first non-formal task to show it; ranking below the final hop's probability |
| Audit of reasoning-first baselines' answer score (December 5) | 11.37 | Last-line scoring understated B3-CoT and the frozen 4B; rescored on the whole output, B3-CoT ties the pipeline on 2WikiMultiHopQA ranking; formal-task and B3 comparisons unchanged |
| B3-CoT's hop lines as an error pointer (December 5) | 11.38 | On 2WikiMultiHopQA a whole-question 0.8B's own weakest hop line points at the wrong hop as well as the pipeline's (84.8% against 57.6% by chance); the structure adds nothing measurable there |
| Third teammate review (December 5) | 11.39 | CLUTRR AUROC counted refusals (0.62 among answered items); two code fixes; on MuSiQue, routing the pipeline's least confident questions to the 4B beats the 4B alone (+4.0 to +4.8; development only: *on the 641 held-out questions it does not, +2.2, −1.2 to +5.6, Section 11.59*); E3 and E5 rerun on the final version launched |
| E10/FUTURE revisions reviewed; E1-d-CoT launched (December 5) | 11.40 | The revisions hold; settle threshold platform and the code-only control before the freeze; the matched reasoning-trained MuSiQue control is training on the A6000 |
| Earliest-error pointing (December 5) | 11.35 | First or cumulative low-confidence element against the weakest, scored on root errors; no gain on any task |
| E1's revised MuSiQue evaluation; B4 over the 4B (December 5) | 11.34 | E1: all arms level with the first version and 6–7 points below the 4B at 512 tokens, so E1 fails. B4: the post-hoc claim gate ranks near chance |
| Rank-32 version's second seed; B3-CoT (December 5) | 11.33 | Seed for seed, the final version is not below the rank-32 version on MuSiQue; a small MedCalc cost; the reasoning-trained 0.8B stays 9.8–50.5 points below the first version on every formal task |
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
- **First version: one 0.8B translator against each task's own translator:**
  - CLUTRR +0.9 points;
  - MedCalc −2.0;
  - ProofWriter −2.2;
  - **MathGAP −29.5**: a held-out wording is lost to interference between tasks, and adding the 814 capped MathGAP examples changes nothing.
- **Formal steps stay in code.** Letting the 0.8B do kinship composition costs 30.7 points.
- **MuSiQue:** the unified 0.8B pipeline reaches 34.6% (selected checkpoints; 38.8% for the full-epoch pair), against 20.2% for a frozen 0.8B and 46.0% for a frozen 4B at 512 output tokens (53.2% at 2,048 tokens; Section 11.31).
- **Where the MuSiQue gap comes from** (development controls, Section 11.23):
  - giving each hop all paragraphs instead of the top ten changes little (39.4% against 38.0%; +1.4, −1.0 to +4.0) at 86% more input tokens;
  - the gold decomposition adds 5.6 points (to 44.4%);
  - gold answers to the earlier hops add another 11.8 (to 56.2%);
  - guaranteeing the supporting paragraph adds 1.0 (57.2%).

  So the losses are mostly in decomposition and in errors carried from hop to hop. Reading itself still misses a third of hops (67.1% of reads right).
- **U2, which signal predicts failure:** two-seed cross-scoring had the higher AUROC at every boundary, for example MuSiQue reads 0.845 against 0.699 and 0.703 for the synthetic and real-error 0.8B verifiers. It also ranked answers better on CLUTRR, MedCalc and MuSiQue. The verifiers ranked better only on MathGAP (AURC 0.192 against 0.219), and pointed at errors half as often there (21.1% against 42.9%). On learned ProofWriter rule steps the synthetic verifier's AUROC was 0.001: it was confident on exactly the failed steps. The real-error verifier (1.6% real pairs) showed no consistent gain over the synthetic one.

**First development wave for the paper plan (11.25, December 3).**
- **E1, MuSiQue decomposer:** training on all 19,938 answerable questions adds nothing over the first version (assessment half 39.2% and 44.0% for two seeds against the first version's 42.0%; every interval includes zero). The frozen 4B scores 48.8% on that half at 512 output tokens, which is E1's pre-set bar, and 55.2% at 2,048 tokens (Section 11.31).
- **E3, standard uncertainty baselines:** two-seed cross-scoring beats 8-sample self-consistency on MathGAP (AURC 0.219 against 0.275); the other four comparisons are inconclusive. It needs 5–15 times less added batch time. P(True) is the weakest signal on every task. On ProofWriter, self-consistency's lead comes from code-produced "Unknown" answers that the pipeline does not score. Counting every theory sentence for those answers (dev check, no extra compute) cuts cross-scoring's ProofWriter AURC from 0.0125 to 0.0050, against 0.0090 for self-consistency (inconclusive), though self-consistency still answers more questions at each target error.
- **E2, higher-capacity unified translator:** on the same GPU it beats the first version on CLUTRR (+15.7 points), MedCalc (+9.5), ProofWriter (+1.7) and MuSiQue (+4.6), but MathGAP falls to 46.2%, against the first version's 55.0% and the task-specific translator's 83.5%. The loss is one held-out wording: "X would need N more to match Y" (X has fewer) is read correctly 7% of the time, against 32% for the first version and 89% for the task-specific translator. Fixing only that wording would put F1 near 91%. Neither more data nor more capacity in one shared adapter recovers it.
- **Action-field version, relation phrase copied into fields and signed by code (diagnostic):** MathGAP falls to 32.0%, 22.8 points below the first version on the same GPU (the other four tasks within about 2 points). The table maps "to match" to the right sign, but the translator copies the familiar cue "more" instead (1,035 of about 1,080 facts; 0% right at every checkpoint). It also writes phrases the table lacks ("surplus of"), and corrupts names in 32-step passages. Moving the sign into code does not help while the model cannot recognise the held-out phrase.
- **E4, frozen 0.8B on the five dev panels (512 output tokens):** far below the first version on every task with either prompt: MathGAP 0.0% / 0.1% (direct / reasoning first; the first version 54.8%), CLUTRR 5.2% / 8.8% (67.3%), ProofWriter 44.6% / 33.4% (96.6%), MedCalc 0.9% / 16.2% (71.4%), MuSiQue 16.4% / 20.4% (34.6%). Even at 512 tokens, most MathGAP answers (915 and 943 of 960) and many ProofWriter answers are cut off while still reasoning, so those rows are lower bounds set by the output limit.
- **E4 B3, the same 0.8B fine-tuned to answer whole questions (same source problems, matched optimizer updates; Section 11.27):** MathGAP 26.0%, CLUTRR 63.3%, ProofWriter 89.2%, MedCalc 15.7%. The pipeline (first version) leads by 28.8, 4.0 (−8.1 to 0.0), 7.3 and 55.7 points. Training alone closes most of the gap to the frozen model on CLUTRR (8.8% → 63.3%) and ProofWriter (44.6% → 89.2%). On MathGAP B3 learned to answer "0" (750 of 960 passages; 248 of its 250 right answers are zeros), and on MedCalc it learned no calculators. Its answer probability ranks its own answers far worse than the pipeline's cross-score (answer AUROC 0.63 / 0.70 / 0.50 against 0.86 / 0.96 / 0.88 on MathGAP, CLUTRR and MedCalc), but it is 7–28 times cheaper per item in batch time.
- **E5, a finite-sample guarantee (Learn-then-Test, 90% family-wise confidence; dev, Section 11.27):** thresholds qualify only on CLUTRR (10% target: 54.2% answered at 4.1% observed error; 20%: 69.4% at 5.6%) and MedCalc (20%: 45.1% at 0%). MathGAP, ProofWriter and MuSiQue get no qualifying threshold at any target, so "risk control" can be claimed at most for those two tasks.
- **E7, frozen controls on 2WikiMultiHopQA (500 dev questions; local Apple-silicon GPU; Section 11.27; repeated on the V100 within 1.8 points, Section 11.30, where the 0.8B scores 44.6% reasoning first, so E7's goal is at least 54.6%):** frozen 0.8B 21.6% exact match directly and 46.4% reasoning first; frozen 4B 67.6% reasoning first (+21.2 points over the 0.8B, +17.0 to +25.3). The 4B nearly solves comparison questions (92–93%) but not compositional and inference chains (38–47%), which is where a decomposed pipeline has room. The pipeline's pre-set goal is at least 56.4% (the frozen 0.8B plus 10 points). **Pipeline result (A6000 replica, Section 11.36):** trained on 2WikiMultiHopQA with the first version's budget, the pipeline scores 78.2%, +33.0 over the frozen 0.8B (+28.1 to +37.7) and +11.6 over the frozen 4B (+7.6 to +15.8) on the same GPU type; its cross-scored weakest element points above chance (63.3% against 45.1%, +1.1 to +35.6), but the final hop's probability ranks answers better than any weakest-element score. **Matched V100 run** (8:30 pm): 78.6%, +11.8 over the frozen 4B (+7.6 to +16.0), pointing 64.3% against 43.6% (+2.4 to +39.5), ranking again below final. **Matched whole-question control (E7-B3):** the 0.8B fine-tuned whole on the same questions with the same budget to write the gold hops first scores 79.2%, level with the pipeline (+1.0, −1.8 to +3.7), so the accuracy comes from task supervision; scored on its whole output it also ranks its answers as well (AURC 0.073 against the pipeline's 0.080; Section 11.37 corrects an earlier 0.246 that scored only its last line), and its own weakest hop line points at the wrong hop as well as the pipeline's (Section 11.38), so on this task the structure adds nothing measurable.
- **Final version, polarity counterexamples (one seed; dev; Section 11.28):** rewording 400 MathGAP training sentences into three frames where "more" goes with having fewer fixes the held-out wording. Three frames never trained on are read correctly 97.5–99.5% of the time (rank-32 version 1.2–5.8%), "to match" 99.8% (7.2%), and MathGAP reaches 94.6% (rank-32 version 46.3%, task-specific 83.5%). CLUTRR 84.6% and MedCalc 79.9% keep the rank-32 version's gains; MuSiQue is 2.2 points lower (−4.8 to +0.4), which misses the pre-set 2-point limit by one question. **Seed 2 (Section 11.32)** repeats the fix ("to match" 99.8%, held-out frames 95.0–98.7%) and the drop: MuSiQue −2.8 against the rank-32 version, −2.5 averaged over both seeds (−5.0 to −0.3), and MathGAP 88.8%. On the same GPU type seed 17 beats B3 on all four formal tasks (CLUTRR +21.6, +17.8 to +25.2).
- **E9, representation × scope (128 paired worlds; dev; Section 11.28):** for the frozen 4B, literal action fields beat signed equations by 33.2 points of answer accuracy (+24.8 to +41.8), and a context window costs 11.3 points. The interaction is not clear (+6.3, −5.9 to +18.4), with or without the pilot worlds. The frozen 0.8B completes almost no chains in either format.
- **E4 at 2,048 tokens, and B4 over B3 (dev; Section 11.30):** four times the output room leaves the frozen 0.8B at 0.2% / 0.6% on MathGAP (still cut off on 77–83% of passages) and lifts ProofWriter to 53.9% / 48.6%, still 43–48 points below the first version. B4's post-hoc gate over B3's direct answers has only the answer to score; it ranks those answers worse than B3's own probability on every task (AUROC 0.41–0.64 against 0.50–0.84). The planned B4 test, over the frozen 4B's reasoning, is running.
- **E4 B5, the formal-only pipeline (first version's translator and code solvers, one parse retry, no learned fallback; dev; Section 11.29):** MathGAP 54.8%, CLUTRR 65.2%, ProofWriter 93.6%, MedCalc 70.6%. The first version is never wrong where B5 is right. It leads by 0.0, 2.1, 3.0 and 0.7 points; the last three intervals exclude zero. On MathGAP the two give identical answers on all 960 passages. The translator and the code carry the accuracy. The comparison does not isolate the learned fallback, though: a learned step is on the first version's answer path for only 5 of the 144 items the first version alone gets right, and the rest come from B5 rejecting a whole translation over one malformed line (Section 11.31).
- **E4 B2, the frozen 4B reasoning first at 2,048 tokens (dev; Section 11.31):** MathGAP 25.9%, CLUTRR 30.8%, ProofWriter 70.9%, MedCalc 60.6%, MuSiQue 53.2%. The first version leads on all four formal tasks by 10.8 to 36.6 points (the 4B is still cut off on 67% of MathGAP and 42% of CLUTRR items) and trails on MuSiQue by 18.6.
- **Abstention at matched coverage (dev, descriptive; Section 11.31):** against B5's own abstention, U2's scores are clearly better only on CLUTRR at 70% coverage (5.6% against 9.9% error, because U2 answers fewer questions) and on ProofWriter up to the 44% coverage they reach; on MathGAP the cross-score is worse than the weakest-line own score (17.7% against 15.6% at 50% coverage); on MedCalc all are within 1 point.
- **Outside reviews (December 3):** every checkable claim was checked against the data. Confirmed: E1's queued evaluation did not match the revised plan (replaced); ProofWriter's code-produced "Unknown" answers carry no pipeline score (E3 corrected); MuSiQue's unused questions overlap heavily with development (E10 redefined around 641 clean questions in 322 groups). Rejected: "rank-32 version beats the task-specific translators on four of five tasks" (two), and comparing dev and test MedCalc numbers. The paper is now centred on error localization and selective answering.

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

Twenty-five studies have finished since the evening of November 28, and none is running. The latest are the first version (one 0.8B translator and one 0.8B step solver across five task families), U2 (which signal predicts failure) and two MuSiQue development runs on paragraph retrieval and hop controls (Sections 11.23–11.24). Before them came C1-dev (11.18), TR1 (11.19), D0 on MuSiQue (11.20), B1 on translated graphs, pre-registered, where all four tests hold (11.21), and C1S (11.22). The last two were G1, the neural half of the review of graphs built from translated facts (V100 cluster, all ten jobs fetched by 10:09 pm on November 30; Section 11.17), and the step-solving readiness stage B0 (A6000 server, first GPU; its last run fetched at 1:00 am on December 1; Section 11.14), which restarted at 7 am on November 30 after its first runs exposed a gap in the training data. Each was written into the plan before its results existed; the pre-registered ones fixed their tests in advance.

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
| First version: one translator and one step solver across five task families | 46, 47 | Exploratory, development only | **Done** (trained on the A6000 server December 1; evaluated on the V100 cluster December 2): unified vs task-specific translators MathGAP −29.5, CLUTRR +0.9, ProofWriter −2.2, MedCalc −2.0 points; the uncapped MathGAP mixture changes nothing; learned kinship execution −30.7 against code; MuSiQue 34.6% vs frozen 0.8B 20.2% and frozen 4B 46.0%; Sections 11.23–11.24 | – | Whether one small pipeline transfers across task types (Gates 1 and 2) |
| U2: which signal predicts failure | 46, 47 | Exploratory, development only | **Done** (V100 cluster, December 2): two-seed cross-scoring has the higher AUROC at every boundary (MuSiQue reads 0.845 against 0.699–0.703 for the 0.8B verifiers) and the better ranking on CLUTRR, MedCalc and MuSiQue; the verifiers rank better only on MathGAP (AURC 0.192 vs 0.219) and point at errors half as often; Section 11.23 | – | Gate 3 |
| MuSiQue development runs: paragraph retrieval and hop controls | 47 | Exploratory, development only | **Done** (A6000 server and V100 cluster, December 2): all paragraphs 39.4% vs top ten 38.0% (frozen 4B 45.6% on the same GPU); gold decomposition +5.6 points, gold bridge answers +11.8 (56.2%), guaranteed support +1.0 (57.2%); Section 11.23 | – | Why the unified pipeline trails the frozen 4B on MuSiQue |
| E1: MuSiQue past the frozen 4B (readers, decomposers, whole-question control, cross-scored hop selection) | FUTURE_EXPERIMENTS E1 | Exploratory, development only | **Decomposers done** (V100 cluster, December 3, 5:54 and 6:17 am): assessment half 39.2% and 44.0% against the first version's 42.0% and the frozen 4B's 48.8% on the same questions; no gain; Section 11.25. The frozen 4B at 2,048 output tokens scores 55.2% on the assessment half (Section 11.31). **Revised evaluation done** (8:34 am December 5): greedy 41.6% on the assessment half, level with the first version and 7.2 points below the 4B at 512 tokens; E1 fails its rule (Section 11.34). **Readers done and selected** (V100 cluster, December 4, 9:20 and 9:34 pm; the midpoint checkpoint for both seeds, fit half 40.0% and 36.4%; assessment half with the first version's decomposer 41.6% and 40.8% against the first version's 42.0%, so the readers alone add nothing). Whole-question control training; the revised evaluation (`e1-cross-dev-2`: decomposer chosen among the first version, both E1-b seeds and the rank-32 version on the fit half, candidate recall, greedy / two-candidate / sampled selection) queued; the original `e1-cross-dev-1` was cancelled | Reader part 1 done (2:14 pm and about 2:20 pm December 3); part 2 about 15 h after a node frees up; whole-question control about December 7 | Whether a 0.8B pipeline can pass the frozen 4B on a task code cannot solve (Gate 2) |
| E4 B3-CoT: the 0.8B fine-tuned on gold step-by-step reasoning, B3's budget | FUTURE_EXPERIMENTS E4 | Exploratory, development only | **Launched** about 11:40 pm December 4 after a review asked for a reasoning-trained baseline. A6000 GPU 1: one run training and scoring CLUTRR, MedCalc, ProofWriter, MathGAP in turn (stopped at 6:55 am if unfinished). V100 cluster: `e4-b3cot-{task}-s17-1` training, then three evaluation shards per task | **Done** (V100, all four tasks by 9:39 am December 5): MathGAP 4.3%, CLUTRR 56.3%, ProofWriter 86.7%, MedCalc 21.9%; the first version leads by 50.5, 11.0, 9.8 and 49.5 points (Section 11.33) | Whether the structure beats a 0.8B trained to reason, not only one trained to answer directly |
| E2: MathGAP transfer loss (action-field format, higher capacity, per-task adapters) | FUTURE_EXPERIMENTS E2 | Exploratory, development only | **Higher capacity done** (A6000 server, 11:43 am December 3): against same-GPU the first version, MathGAP −8.8 points (46.2%), CLUTRR +15.7, MedCalc +9.5, ProofWriter +1.7, MuSiQue +4.6. The MathGAP loss is one held-out wording, "X would need N more to match Y", now read correctly 7% of the time (first version 32%, task-specific 89%); Section 11.25. **Action-field diagnostic (action-field version) done** (V100 cluster, 2:57 pm): MathGAP 32.0%, −22.8 points against same-GPU the first version; "to match" 0% right, because the translator copies "more" as the phrase (Section 11.25). **final version done** (A6000, 3:26 am December 4): held-out frames 97.5–99.5% (rank-32 version 1–6%), "to match" 99.8%, MathGAP 94.6% (+48.3 against the rank-32 version, +11.0 against task-specific); CLUTRR and MedCalc unchanged against the rank-32 version; MuSiQue −2.2 (CI −4.8 to +0.4), one question past the pre-set 2-point limit (Section 11.28). **Both second seeds run on GPU 0 (user's decision, 8:35 am).** **final version seed 2 done** (10:26 pm December 4): "to match" 99.8%, held-out frames 95.0–98.7%, MathGAP 88.8%, MuSiQue −2.8 against the rank-32 version (two-seed mean −2.5, −5.0 to −0.3), past the 2-point limit again (Section 11.32). **rank-32 version seed 2 done** (about 9:30 am December 5): MuSiQue 36.0% (seed 17: 39.2%); seed for seed the final version is +0.4 on MuSiQue and −3.5 on MedCalc; over two seeds each −0.9 and −1.9 (Section 11.33) | Decided: two-seed reading, the final version passes (user, 9:55 am December 5) | Whether one unified translator keeps MathGAP's held-out wording (Gate 1) |
| E3: standard uncertainty baselines (pilot: self-consistency, P(True)) | FUTURE_EXPERIMENTS E3 | Exploratory, development only | **Done** (V100 cluster, December 2–3): cross-scoring beats 8-sample self-consistency on MathGAP and is inconclusive on the other four tasks, at 5–15 times less added batch time; P(True) weakest everywhere; ProofWriter's code-produced "Unknown" answers carry no pipeline score; Section 11.25 | – | Whether our check beats the uncertainty methods reviewers expect |
| E4: frozen whole-question controls (0.8B direct and reasoning first, 4B reasoning first) | FUTURE_EXPERIMENTS E4 | Exploratory, development only | **0.8B arms done** (V100 cluster, about 5:15 pm and 6:25 pm December 3; 512 output tokens): frozen 0.8B far below the first version on every task (MathGAP 0.0% / 0.1%, CLUTRR 5.2% / 8.8%, ProofWriter 44.6% / 33.4%, MedCalc 0.9% / 16.2%, MuSiQue 16.4% / 20.4%, direct / reasoning first), but most MathGAP and many ProofWriter answers are cut off at 512 tokens, so those are lower bounds. The old 4B job timed out at 11:39 am without saving anything. The 4B rerun was resubmitted at 9:50 pm with 2,048 output tokens (two three-GPU jobs, six shards), and both 0.8B arms at about 10:05 pm on MathGAP and ProofWriter at 2,048 tokens; **0.8B reruns at 2,048 tokens done** (4:00 and 7:34 am December 4): MathGAP 0.2% / 0.6% (still cut off on 736 and 796 of 960), ProofWriter 53.9% / 48.6% (+9.3 and +15.2 over 512 tokens); Section 11.30. **4B at 2,048 tokens done** (V100 cluster, 5:53 and about 6:40 pm December 4): MathGAP 25.9%, CLUTRR 30.8%, ProofWriter 70.9%, MedCalc 60.6%, MuSiQue 53.2% (46.0% at 512 tokens); the first version leads on the four formal tasks by 10.8–36.6 points and trails on MuSiQue by 18.6; Section 11.31. **8,192-token rerun of the 1,337 cut-off questions** (plus 30 finished ones as a greedy-decoding control) launched 10:15 pm December 4 as two three-GPU jobs (`e4-frozen-4b-cot-4a`, `-4b`, 8-hour limit); `e4_frozen_dev.py splice` puts its answers in place of the cut-off ones. If every cut-off answer were right, the 4B would reach 93.3% on MathGAP and 72.3% on CLUTRR, above the first version, so those two comparisons are open until then. **8,192-token rerun done** (14 one-GPU jobs, fetched by 8:49 am December 6): MathGAP 54.9%, CLUTRR 46.9%, ProofWriter 72.8%, MedCalc 61.9%, MuSiQue 57.0%; level with the first version on MathGAP (−0.1), the first version ahead on the other three formal tasks; Section 11.41 | Done | The frozen rows of Table A |
| E4 B3: whole-question 0.8B fine-tunes with the first version's update budget | FUTURE_EXPERIMENTS E4 | Exploratory, development only | **Done** (V100 cluster, 10:23–11:56 pm December 3; fetched 12:30 am December 4): MathGAP 26.0%, CLUTRR 63.3%, ProofWriter 89.2%, MedCalc 15.7%; the first version leads by 28.8, 4.0 (CI −8.1 to 0.0), 7.3 and 55.7 points; MathGAP B3 collapsed to answering "0". **Scored again on the A6000** (1:53 am December 4) for a same-GPU comparison: rank-32 version beats B3 by 20.2 points on CLUTRR (first version by 4.6); Section 11.27. B4 over B3's formal answers done (12:09 am December 4): with no reasoning to split, the gate scores only the answer and ranks it worse than B3's own probability on every task (Section 11.30); B4 over the frozen 4B running (started about 6:40 pm December 4); B4 over B3's MuSiQue answers waits for E1's whole-question control; B5 done, Section 11.29 | B4 over the 4B by about midnight December 4 | Table A's matched-supervision row (paper criterion 4) |
| E4 B5: formal-only pipeline (first version's translator and code solvers, one parse retry, no learned fallback) | FUTURE_EXPERIMENTS E4 | Exploratory, development only | **Done** (V100 cluster, 11:07–11:34 pm December 3; MathGAP resumed after a timeout, 10:33–10:57 am December 4): MathGAP 54.8%, CLUTRR 65.2%, ProofWriter 93.6%, MedCalc 70.6%; the first version leads by 0.0, 2.1, 3.0 and 0.7 points, never behind on any item; Section 11.29. Reread: a learned step decides only 5 of the 144 items the first version alone gets right; the rest is B5's whole-translation rejection rule, so B5 does not isolate the fallback (Section 11.31) | – | Table A's formal-only row; how much the learned fallback adds |
| E5: finite-sample calibration (Learn-then-Test) on U2's outputs | FUTURE_EXPERIMENTS E5 | Exploratory, development only | **Done** (CPU, December 3; reproduced byte for byte December 4): qualifying thresholds only on CLUTRR (10% and 20% targets) and MedCalc (20%); none on MathGAP, ProofWriter or MuSiQue; Section 11.27 | – | Whether the paper may say "risk control" |
| E7: second multi-hop dataset (2WikiMultiHopQA) | FUTURE_EXPERIMENTS E7 | Exploratory, development only | Data prepared (500 dev questions, 484 evidence groups). **Frozen controls done** (local Apple-silicon GPU, 1:11 am December 4): 0.8B 21.6% direct and 46.4% reasoning first; 4B 67.6% reasoning first; the 4B is at 92–93% on comparison questions and 38–47% on compositional and inference chains; Section 11.27. **V100 copy done** (2:54 am December 4): 21.2%, 44.6% and 66.8%, within 1.8 points of the local GPU (no interval excludes zero), so the pipeline arms run on the V100 against these controls; goal at least 54.6%; Section 11.30. The trained pipeline arms are next. **A6000 replica done** (2:30 pm December 5; Section 11.36): trained pipeline 78.2%, +33.0 over the frozen 0.8B and +11.6 over the frozen 4B (66.6%); pointing (cross) 63.3% against 45.1% by chance (+1.1 to +35.6); combined AURC 0.139 against final 0.080 (ranking goal not met); zero-shot 23.2%. Second answering seed: 78.2% again. **E7-B3** (5:52 pm): B3-CoT 79.2% (level with the pipeline), B3 67.6%; ranking also level once B3-CoT is scored on its whole output (0.073 against 0.080; Section 11.37). **Matched V100 done** (fetched 8:28 pm): 78.6%, +11.8 over the 4B, pointing 64.3% against 43.6% (+2.4 to +39.5), combined 0.140 against final 0.081 | Done; E10's held-out panel next | Whether localization holds on a second non-formal task (paper criterion 1) |
| E9: representation × scope factorial on paired worlds | FUTURE_EXPERIMENTS E9 | Exploratory, development only | **Prompt matched in two passes on the 8-item pilot** (December 4): the 4B's equation-target cells went from 0/8 to 6/8 worlds (action-target 8/8). **Full 128-pair run done** (A6000 GPU 1, 1:53–3:08 am; the V100 copy was cancelled before it started): for the frozen 4B, action fields +33.2 points over equations (+24.8 to +41.8), window −11.3, interaction +6.3 (−5.9 to +18.4), the same without the pilot worlds; the frozen 0.8B completes almost no chains; Section 11.28 | – | Whether the representation or the scope drives the 4B's advantage |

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

**Model sizes in B1.** HB1 and HB2 compare solvers on the same translated graphs. HB3 and HB4 use the 2B and 4B sentence scores in addition to the 0.8B solver's output. These are pre-registered mixed-size reliability results. The all-0.8B replication is specified in [the E10 draft](E10_PREREGISTRATION.md). [Frozen B1 scorer](../experiments/8-b1-translated/analysis/verify_b1.py)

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

### 11.23 First version development results and the two checks before U3 (December 2, 2026)

These comparisons use the same development inputs and V100 inference protocol. The full-epoch seed-17 translator and solver are the `u1-tr-final` pair. Macro development selection chose translator checkpoint 3,000 and solver checkpoint 1,000. The U2 reviewers score predictions from those selected checkpoints.

**MathGAP.** The single-task 0.8B translator with code execution reached 84.3% on 960 items. With the same execution approach, the full-epoch the first-version translator reached 46.7% (−37.6 percentage points, paired 95% CI [−40.3, −34.9]). Checkpoint 3,000 reached 54.8% (−29.5 points, CI [−32.3, −26.8]). All three reached 100% on F0. On F1/F2 the single-task translator reached 84.7%/68.1%, the full-epoch the first-version translator reached 22.2%/17.8%, and checkpoint 3,000 reached 36.9%/27.5%. The transfer loss is concentrated in the looser wordings.

**Kinship.** With translator checkpoint 3,000 held fixed, code composition reached 67.3% and the selected learned composer reached 36.7% on 900 items. The gain was 30.7 points (paired 95% CI [27.6, 33.7]). Both arms used the code-built reasoning path. The single-task translator with code reached 66.4%. The first version should retain code composition for kinship.

**MuSiQue.** The full-epoch the first version pair reached 38.8% exact match and 46.2% token F1 on 500 questions. Frozen 0.8B reached 16.4% EM with direct answering and 20.2% with CoT. The paired gain over same-size CoT was 18.6 points (95% CI [13.8, 23.4]). Frozen 4B CoT reached 46.0% EM and 53.8% F1, leaving the first version 7.2 points behind in EM (paired 95% CI [−12.0, −2.2] for the first version minus frozen 4B). Matching 46.0% takes 36 net additional correct answers on this panel. Exceeding it takes 37. The gain over frozen 0.8B is for the full supervised pipeline. It combines task training, question decomposition and filtered hop reading.

#### MuSiQue Gate 2 error attribution

The replay partitions the 306 final-answer misses by the first issue visible in the saved trace. Five had invalid decompositions. In 248 the next predicted hop could not be aligned to the annotated template under conservative positional matching. Two reached an aligned hop that did not run. Among the first wrong answers on aligned hops, the annotated supporting paragraph had been retrieved in 44 cases and was absent in seven. The 248 unaligned cases include both wrong decompositions and legitimate rephrasings. In a single-reviewer sample of 24, 14 had a clear semantic or dependency error, five were plausible paraphrases and five were ambiguous. The sample takes the lowest SHA-256 hashes of `u1-hop-semantic-review|` followed by the case ID. In one clear case, the prediction used the county as the city whose council term was requested.

Replaying the top-10 word-overlap filter with annotated hop questions and gold prior answers retrieved the annotated paragraph for 799 of 842 hops (94.9%). It retrieved every annotated support in 265 of 306 missed cases (86.6%). In the actual traces, among aligned hops with correct answers to their bridge dependencies and the annotated support available, 87 of 148 reached 0.8 token F1 against the annotated answer (58.8%). This puts decomposition and answer extraction ahead of retrieval depth as candidates for a controlled test of final-answer accuracy. [Trace replay and per-case labels](../experiments/10-unified/results/u1-hops-misses.json)

#### MathGAP intervention

The intervention restores all 814 MathGAP translation examples excluded by the 8,000 cap. The seed-17 translator still trains for one epoch with the same LoRA settings, moving from 34,503 to 35,317 examples and from 4,313 to 4,415 scheduled optimizer updates. The other task rows are identical. Both full-epoch translators ran on the A6000 server with one fixed solver and identical dev cases. This compares the practical full-epoch recipes, including the extra updates. [Run spec](../experiments/10-unified/specs/u1-mathgap-uncapped.json)

Both arms answered 449 of 960 MathGAP cases correctly (46.8%). The paired change was 0.0 points (95% CI [−0.8, +0.8]), with nine gains and nine losses. F1 gained three answers and F2 lost three. Kinship gained 7.3 points in this run (paired 95% CI [4.9, 9.9]), a single-seed cross-task effect. The cap change did not address the MathGAP transfer loss. The completed V100 the first version comparison reinforces the translator bottleneck. With the selected translator fixed, code, the unified solver, and the task-specific B0 solver reached 54.8%, 55.3%, and 55.2%, respectively. [Paired intervention results](../runs/a6000/u1-mathgap-uncapped-1/out/comparison.json) · [Selected the first version comparison](../runs/v100/u1-v100-eval-1/out/u1-evaluation.json)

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

The selected the first version pair reached 34.6% EM, compared with 38.8% for the earlier full-epoch pair and 46.0% for frozen 4B CoT on V100. The next two experiments use the same 500 development questions. The A6000 server run compares top-10 retrieval and all available paragraphs with the original full-epoch adapters. It includes a same-GPU frozen 4B CoT arm. Readouts are paired EM, token F1, AURC, coverage and observed error at dev-calibrated thresholds, and inference cost. This tests whether the plan’s fallback to all paragraphs improves final answers with predicted decompositions. [Retrieval spec](../experiments/10-unified/specs/u1-musique-retrieval-dev.json)

With predicted decompositions on the A6000 server, all paragraphs reached 39.4% EM versus 38.0% for the top ten (difference +1.4 points, paired 95% CI [−1.0, +4.0]). Frozen 4B CoT on the same GPU reached 45.6%. Giving the hop reader all paragraphs increased input tokens per item by 86% and run wall time by 35%. [Retrieval results](../runs/a6000/u1-musique-retrieval-dev-1/out/comparison.json)

On the V100 cluster, the original full-epoch solver with gold decomposition and generated bridges reached 44.4% EM with the top ten and 44.2% with all paragraphs. Compared with the archived 38.8% predicted-decomposition run on the same V100 protocol and cases, the annotated questions raised EM by 5.6 points (paired 95% CI [2.2, 9.4]). Supplying gold bridge answers raised the top-ten result by another 11.8 points to 56.2% (paired 95% CI [9.0, 15.0]). That intervention also increased annotated support recall from 91.5% to 96.0%. Guaranteeing access to the support with gold bridges added 1.0 point to 57.2% final-hop EM, and 889 of 1,324 individual reads met the 0.8 token-F1 criterion (67.1%). These oracle controls quantify the effect of bridge quality and the remaining reading errors. [Attribution results](../runs/v100/u1-musique-hop-controls-dev-1/out/controls/comparison.json)

### 11.24 First version across all five task families: summary (plan Sections 46–47; development only)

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

### 11.25 First development wave for the paper plan: E1 decomposer, E3 uncertainty baselines, E2 capacity and action fields (December 3, 2026; development only)

The first wave of [FUTURE_EXPERIMENTS.md](FUTURE_EXPERIMENTS.md) was launched on the evening of December 2. These runs were fetched by 7:54 am PST on December 3, the rank-32 version's final evaluation at 11:50 am and the action-field version's at about 4:35 pm. Two outside reviews of the results arrived the same day; what they changed is at the end of this section. Everything here is development data.

**The V100 cluster is draining (December 3).** Since 7:17 am PST the administrators have been draining 46 of the shared GPU partition's nodes for a kernel update. Running jobs continue, but no new job starts until the nodes return. At 9:16 am the scheduler guessed starts of about 10:50 pm on December 3 for the action-field version's evaluation and about 9:30 pm on December 4 for the E4 0.8B reruns. These guesses move as nodes come back.

| Part | Status (December 3, 9:30 pm PST) |
|---|---|
| E1-b: decomposer trained on all answerable questions, two seeds | Done |
| E1-a readers, E1-d whole-question control | Readers: part 1 of 2 done for both seeds (2:14 pm and about 2:20 pm); both part-2 jobs wait for a node (cluster drain, no start estimate) and need about 15 hours once started. Whole-question control: update 3,768 of 16,640 at 9:27 pm (about 300 an hour over the last three hours), so about December 5–6 |
| E1 evaluation | **Replaced** (below, "Outside reviews"). The revised `e1-cross-dev-2` was submitted at 1:02 pm and starts after both reader selections. It chooses the reader, then the decomposer among the first version, both E1-b seeds and the rank-32 version on the fit half, measures candidate recall, and compares greedy, two-candidate and sampled selection. The original `e1-cross-dev-1` was cancelled |
| Rank-32 version: higher-capacity unified translator | **Done** (A6000 server, 11:43 am). Final weights selected and scored against same-GPU the first version and task-specific controls (below). Seed 2 (`e2-capacity-s2-1`) is queued on the same GPU behind the final version |
| Final version: polarity counterexamples (new) | Training on A6000 GPU 0 finished at 8:02 pm. Checkpoint 2,500 scored by 9:24 pm (about 80 minutes per checkpoint); 5,000, 7,500 and the final weights follow, then selection and the held-out-frame panels, so all 14 steps about 2:30–3 am December 4. Seed 2 follows, about 4 pm December 4 |
| Action-field version: action-field format | **Done** (V100 cluster, all 13 steps by 2:57 pm; fetched and audited about 4:35 pm). Diagnostic result below |
| E3: self-consistency and P(True) pilots, five tasks | Done; reading corrected after review (E3 section) |
| E4: frozen whole-question controls | The first 0.8B direct arm had a protocol fault (below). **Both 0.8B reruns are done** (about 5:15 pm and 6:25 pm; fetched 9:30 pm; results below). The old frozen 4B job **timed out at 11:39 am** and saved nothing. Its 512-token rerun was replaced at 9:50 pm by a 2,048-token rerun in two three-GPU jobs (six shards), which wait for nodes. **Both 0.8B arms at 2,048 tokens on MathGAP and ProofWriter are done** (4:00 and 7:34 am December 4; Section 11.30) |

#### E1-b: more decomposition data does not help

**What ran.** The question → hop-lines decomposer was trained on all 19,938 answerable MuSiQue training questions (no 8,000 cap; attention and MLP LoRA, two epochs; seeds 17 and 2). It was paired with the first version's full-epoch reader, and midpoint or final weights were chosen on a fixed 250-question fit half (both seeds chose the final weights). The other 250 questions, the assessment half, are read out. All arms below ran on the V100 cluster at float32 on the same questions. Intervals are paired bootstraps.

| Half | First version full-epoch pair | Decomposer, seed 17 | Decomposer, seed 2 | Frozen 4B, reasoning first |
|---|---|---|---|---|
| Fit (250) | 35.6% | 36.0% (+0.4; −4.4 to +5.2) | 36.8% (+1.2; −2.8 to +5.2) | 43.2% |
| Assessment (250) | 42.0% | 39.2% (−2.8; −7.2 to +1.6) | 44.0% (+2.0; −2.8 to +6.8) | **48.8%** |

Differences in brackets are against the first version on the same questions.

- **No gain over the first version.** Every interval against the first version includes zero, and the two seeds move in opposite directions on the assessment half. Gold decompositions are worth +5.6 points (Section 11.23), but 2.5 times as much gold decomposition data does not recover them.
- **The assessment half is easier than the fit half** for every system. The frozen 4B scores 48.8% there, not 46.0%. Seed 2's 44.0% is 4.8 points behind the 4B on the same questions (−11.6 to +2.0). E1's success bar is therefore the frozen 4B on the same half; FUTURE_EXPERIMENTS.md was corrected accordingly.
- **Next.** E1-a (the uncapped reader) and E1-c (choosing each hop's answer by cross-score) are the remaining levers. The oracle controls put most of the gap in errors carried from hop to hop (+11.8 points with gold bridge answers).

#### E3: standard uncertainty baselines on the same answers

**What ran.** Each pilot scores U2's fixed the first version answers with two standard baselines:
- **self-consistency:** 8 sampled whole runs; confidence is the share that agree with the fixed answer;
- **P(True):** the same 0.8B asked whether the fixed answer is correct.

These are compared with the signals already measured in U2:
- **own:** the pipeline's own token probabilities, by the weakest element;
- **cross:** two-seed cross-scoring;
- **final:** the final step's probability.

Every signal is scored on the assessment half of U2's group-disjoint split. Intervals come from 2,000 paired bootstrap resamples of problem groups. AURC: lower is better.

| Task (assessment n) | Final step | Own | Cross | Self-consistency (8) | P(True) | Cross − self-consistency (95% CI) | Self-consistency's extra compute |
|---|---|---|---|---|---|---|---|
| MathGAP (384) | 0.382 | **0.198** | 0.219 | 0.275 | 0.528 | **−0.057** (−0.080 to −0.032) | 12× cross-scoring's |
| CLUTRR (360) | 0.084 | 0.091 | 0.089 | **0.077** | 0.112 | +0.012 (−0.007 to +0.035) | 14× |
| ProofWriter (1,612) | 0.013 | 0.013 | 0.013 | **0.009** | 0.022 | +0.003 (−0.006 to +0.014) | 15× |
| MedCalc (219) | 0.132 | 0.078 | **0.077** | 0.085 | 0.302 | −0.008 (−0.030 to +0.012) | 5× |
| MuSiQue (200) | 0.454 | 0.499 | 0.456 (0.437 combined) | 0.440 | 0.541 | +0.016 (−0.041 to +0.070) | 5× |

The compute ratio is self-consistency's added batch time per item over cross-scoring's (for example MathGAP 21.5 s against 1.8 s).

- **Cross-scoring beats self-consistency on MathGAP; the other four comparisons are inconclusive.** Self-consistency's point estimates are lower on CLUTRR, ProofWriter and MuSiQue, but every interval includes zero. These intervals do not show parity either: that needs a non-inferiority test with a margin fixed in advance (planned for E10).
- **The compute ratio is added batch time for the check.** Cross-scoring's cost counts both of its teacher-forced scoring passes (the producing model and its peer) on every translated line and learned step, against self-consistency's eight extra generations. It is not end-to-end time.
- **E3's pre-set rule** ("ours has lower ranking error on at least four of five tasks") **is not met.** The supportable claim is a MathGAP win and inconclusive results elsewhere, at 5–15 times less added batch time. Unlike self-consistency, cross-scoring also scores each sentence and step, so it can point at the error.
- **P(True) is the weakest signal on every task.** Its answer-level AUROC is below 0.5 on three tasks (MathGAP 0.36, CLUTRR 0.38, MedCalc 0.45; ProofWriter 0.52, MuSiQue 0.64), and cross-scoring beats it significantly on MathGAP, CLUTRR, ProofWriter and MedCalc. This is further evidence that a 0.8B cannot review itself.
- **Own probability edges out two-seed cross-scoring on MathGAP** (0.198 against 0.219; difference +0.021, +0.012 to +0.031). On MuSiQue the reverse holds (cross 0.456 against own 0.499; −0.043, −0.083 to −0.002). So no single model score wins everywhere. The paper should report both, and not claim that cross-scoring always beats the model's own probability.
- **Combined differs from cross only on MuSiQue.** Combined multiplies the weakest translation score by the weakest execution score, using the cross-score where one exists (otherwise the model's own probability). On the four code-executed tasks there is no learned step, so it equals cross. There it has the lowest point estimate, 0.437, and beats own (−0.061, −0.098 to −0.021). Its lead over the final step (0.454) is not significant (−0.017, −0.079 to +0.049). Against the final step, the pipeline's signals win clearly only on MathGAP (−0.163) and MedCalc (−0.055).
- **Correction (December 3, noon): the "final step" column reads different things by task.** Code makes the answer in the hybrid pipeline, so on MathGAP, CLUTRR, MedCalc and ProofWriter this signal is the last translated line's probability (usually the query), not an answer probability. Only on MuSiQue (498 of 500 items) is it a real final step. Also, 1,998 of ProofWriter's 4,004 answers are a code-produced "Unknown" with no translated line or learned step on the path. The pipeline's signals give them no score, so they rank last as one block, but self-consistency and P(True) score every one (corrected from an earlier note that said no method scores them). They hold 107 of the 137 errors.

On the assessment half (AURC; lower is better):

| ProofWriter items | n (errors) | Final | Own | Cross | Self-consistency | P(True) |
|---|---|---|---|---|---|---|
| All | 1,612 (45) | 0.0129 | 0.0128 | 0.0125 | **0.0090** | 0.0219 |
| Scored by the pipeline | 844 (16) | 0.0024 | 0.0022 | **0.0017** | 0.0057 | 0.0124 |
| Code-produced "Unknown" | 768 (29) | – | – | – | **0.0125** | 0.0488 |

On the "Unknown" block, random order gives 0.0378. So self-consistency's overall lead on ProofWriter comes entirely from answers the pipeline does not score. On the answers it does score, cross-scoring's AURC is a third of self-consistency's. Both issues are to be fixed before the full E3 (FUTURE_EXPERIMENTS.md, E3).

**A score for the "Unknown" answers (dev check, December 3; no pipeline code changed).** An "Unknown" answer means the proof search found no proof, so no premise is on its path, and any theory sentence could have changed the outcome. Four fallback rules were compared on U2's outputs and the E3 pilot, on the same 60/40 group split. Every rule reuses the per-sentence scores already in U2's outputs, so none needs extra compute:
- **baseline:** the current rule ("Unknown" answers unscored, ranked last);
- **all-theory:** every theory sentence counts as on the path;
- **rules only:** only the sentences translated into rules;
- **entity + rules:** sentences naming the queried entity, plus rules.

| Rule | Fit AURC (cross) | Assessment AURC: cross / own / self-consistency | Cross − self-consistency (95% CI) | Cross on the 768 "Unknown" answers (self-consistency 0.0125) | Pointing at the error (cross) |
|---|---|---|---|---|---|
| Baseline | 0.0151 | 0.0125 / 0.0128 / 0.0090 | +0.0035 (−0.0059 to +0.0136) | unscored (0.0378, random order) | 16 of 45 wrong answers eligible |
| **All-theory** | 0.0104 | **0.0050** / 0.0136 / 0.0090 | −0.0040 (−0.0113 to +0.0018) | **0.0119** | all 45 eligible; 84.4% hit against 13.4% by chance |
| Rules only | 0.0141 | 0.0084 / 0.0135 / 0.0090 | −0.0006 (−0.0082 to +0.0068) | 0.0281 | 64.4% |
| Entity + rules | 0.0100 | 0.0048 / 0.0135 / 0.0090 | −0.0043 (−0.0118 to +0.0016) | 0.0106 | 84.4% |

- **All-theory cuts cross-scoring's ProofWriter AURC by 2.5 times** (0.0125 to 0.0050). It beats own probability (−0.0086, −0.0159 to −0.0024) and lets cross-scoring point at the wrong sentence in every wrong answer. Against self-consistency the point estimate now favours cross-scoring, but the interval includes zero, so this is still inconclusive.
- **Self-consistency still answers more questions at every target error.** Cutoffs are set on the fit half:

  | Target error | Self-consistency covers (error) | All-theory cross-scoring covers (error) |
  |---|---|---|
  | 1% | 93.5% (0.86%) | 58.7% (0.21%) |
  | 2% | 96.0% (1.03%) | 83.1% (0.82%) |
  | 5% | 100% (2.79%) | 90.9% (1.64%) |

  Cross-scoring ranks better, but its fit-half cutoffs are too cautious: its actual error falls far below the target. The old pipeline score covered only 44.1% at any target.
- **"Final" is not a fair comparison under the fallback.** For "Unknown" answers it becomes the last theory sentence's probability, an arbitrary line, and gets worse (0.0129 to 0.0212).
- **All-theory is the chosen rule.** It was preferred after the assessment half was seen. Entity + rules is marginally better on the fit half (0.0100 against 0.0104), but all-theory needs no text heuristics. It is recorded as a choice made on development data, and it is fixed now, before the full E3 and the held-out test, which test it.
- **When it goes in:** a three-line change in `unified_eval.py` (when a ProofWriter graph uses no premise, every theory sentence counts as on the path). It goes in after the running first-wave jobs finish, because they hash the pipeline code. It also changes the online gate (a weak line can now stop an "Unknown" answer) and E6's off-path counts, and both are reported with it.

Source: `experiments/10-unified/analysis/e3_proofwriter_unknown_fix.py` and `experiments/10-unified/results/e3_proofwriter_unknown_fix.json` (written by an outside review; rerun here with byte-identical output).

#### Rank-32 version: a higher-capacity translator gains on four tasks and loses more on MathGAP

**What ran.** One unified translator with a rank-32 LoRA on attention and MLP projections was trained for two epochs (10,000 updates) on task-balanced updates of the original the first version mixture (A6000 server, seed 17). It was evaluated with the first version's solver and code for every formal step. Checkpoints 2,500, 5,000 and 7,500 and the final weights were scored on all five tasks. The first version and the four task-specific translators were rerun on the same A6000 (`e2-capacity-eval-1`, finished 11:43 am PST on December 3). The final weights had the highest macro accuracy (69.4%, against 67.1–68.3% for the checkpoints) and were selected. Selection used the same dev panels reported here, so these numbers are not held-out estimates.

**Final weights against the same-GPU controls** (paired bootstraps over problem groups):

| Task | Rank-32 version final | First version | Rank-32 version − first version (95% CI) | Task-specific | Rank-32 version − task-specific (95% CI) |
|---|---|---|---|---|---|
| MathGAP (960) | 46.2% | 55.0% | **−8.8** (−10.6 to −7.0) | 83.5% | **−37.3** (−40.2 to −34.6) |
| CLUTRR (900) | 83.2% | 67.6% | **+15.7** (+12.7 to +18.7) | 66.9% | **+16.3** (+13.2 to +19.3) |
| ProofWriter (4,004) | 97.9% | 96.2% | +1.7 (+0.4 to +3.2) | 98.7% | −0.8 (−1.8 to +0.3) |
| MedCalc (548) | 80.3% | 70.8% | **+9.5** (+5.8 to +13.1) | 73.0% | **+7.3** (+3.5 to +11.1) |
| MuSiQue (500) | 39.2% | 34.6% | +4.6 (+1.2 to +8.2) | – | – |

- **Four tasks gain over the first version.** The rank-32 version now beats the task-specific translators on CLUTRR and MedCalc and ties them on ProofWriter. This is one training seed, and two the first version retrains differed by 7.3 points on CLUTRR (Section 11.24), so the CLUTRR gain needs a second seed before it is claimed.
- **MuSiQue on E1's halves.** The rank-32 version's translator also writes MuSiQue's hop lines. With the first version's reader on the A6000 it scores 34.4% on the fit half and 44.0% on the assessment half, against 30.4% and 38.8% for the first version on the same GPU. That ties E1-b seed 2 and is still 4.8 points under the frozen 4B's 48.8% (V100, so across GPU types). The rank-32 version is therefore one of the four decomposers the revised E1 evaluation chooses among.
- **MathGAP falls a further 8.8 points below the first version** (9 passages only the rank-32 version gets right, against 93 the other way). Template wording (F0) stays at 100%; the held-out loose wordings fall to 23.1% (F1) and 15.6% (F2), against the first version's 37.5% and 27.5% and the task-specific translator's 83.8% and 66.9%.

**Every checkpoint, all five tasks** (A6000):

| Checkpoint | MathGAP | MathGAP F1 / F2 | CLUTRR | ProofWriter | MedCalc | MuSiQue |
|---|---|---|---|---|---|---|
| 2,500 | 46.7% | 23.4% / 16.6% | 78.3% | 97.3% | 76.6% | 36.4% |
| 5,000 | 47.2% | 23.8% / 17.8% | 80.9% | 97.1% | 79.7% | 36.6% |
| 7,500 | 45.7% | 21.6% / 15.6% | 83.9% | 95.3% | 78.6% | 35.6% |
| Final (10,000; selected) | 46.2% | 23.1% / 15.6% | 83.2% | 97.9% | 80.3% | 39.2% |

- **Training longer helps the other tasks, not the held-out wordings.** CLUTRR rises from 78.3% to 83–84% and MuSiQue reaches 39.2% at the final weights, while MathGAP's F1 and F2 never recover.
- **This fits the decision in FUTURE_EXPERIMENTS.md, E2:** no further tuning of the shared adapter for MathGAP. Neither more data (Section 11.24) nor more capacity in one shared adapter recovers the held-out wording. The remaining options are the action-field version (a literal action-field format that leaves the sign to code) and E2-c (one shared base with per-task adapters).

#### Why MathGAP fails: one held-out wording, read literally

**What was measured.** Every translated sentence of the F1 and F2 panels was compared with its gold canonical facts (signed, order-insensitive), and grouped by construction and tag. The question rewrite was checked for the held-out "short of" question form. Accuracy is the share of sentences translated exactly right. All rows ran on the A6000; the V100 runs of the task-specific translator and the first version give the same sentence-level numbers (89% and 32% on "to match").

| Translator | F1 | F2 | "X would need N more to match Y" (1,082) | "Compared with Y, X lacks N" | Pronouns | Two facts in one sentence | Unstated unit | "How many … short of Y is X?" (101) | All other wordings |
|---|---|---|---|---|---|---|---|---|---|
| Task-specific | 83.8% | 66.9% | **89%** | 97% | 95% | 98% | 99% | 90% | 100% |
| First version | 37.5% | 27.5% | **32%** | 97% | 89% | 91% | 94% | 88% | 100% |
| Rank-32 version, checkpoint 2,500 | 23.4% | 16.6% | **1%** | 95% | 87% | 91% | 91% | 94% | 100% |
| Rank-32 version, checkpoint 5,000 | 23.8% | 17.8% | **12%** | 93% | 89% | 90% | 93% | 56% | 100% |
| Rank-32 version, checkpoint 7,500 | 21.6% | 15.6% | **5%** | 92% | 88% | 90% | 92% | 47% | 100% |
| Rank-32 version, final | 23.1% | 15.6% | **7%** | 94% | 88% | 90% | 92% | 61% | 100% |

- **One wording carries the loss.** "Mia would need 12 more mugs to match Charlotte" means Mia has 12 *fewer*. The rank-32 version nearly always writes "Mia has 12 mugs more than Charlotte." The scoring script's own count agrees: 1,100 of 1,220 such facts have their sign flipped, with 2 other errors.
- **It decides most answers.** The wording appears 1.8 times per F1 passage and 1.5 times per F2 passage, nearly always on the path to the answer, and one flipped sentence makes the answer wrong. In F1, 220 of the rank-32 version's 250 wrong passages have no other error on the path and a correct question. If only this wording were read correctly, F1 would rise to about 91% for the rank-32 version and 98% for both first version and the task-specific translator; F2 would rise to about 54% for the rank-32 version, 56% for the first version and 78% for the task-specific translator.
- **It is not general fragility to new wording.** Every wording seen in training is 100% correct for every translator. "Surplus" and "total" were held out too and are also 100%.
- **Same result on both GPU types.** The drop from the first version to the rank-32 version is not a platform effect.

**Hypotheses** (from these numbers; not yet tested):
1. **The training data teaches "more" → "more than", with no counterexample.** "To match" and "lacks" are held out of every training set (`HELD_OUT` in `src/slm_decomposition/fuzzy.py`). In every trained wording that contains "more", the subject has more; checked the same afternoon, none of the 1,613 clauses with "more" in the translator mixture's MathGAP prompts translates to "fewer". "To match" is the only phrase where "more" goes with having fewer, so reading it right takes the sentence's meaning, not a word-to-word rule. Fitting the data harder strengthens the rule: 89% for the MathGAP-only translator, 32% for the first version, 1–12% for the rank-32 version. In T1a, the fine-tuned 2B and 4B read it worse (68% and 44%) than the fine-tuned 0.8B (89%).
2. **The task-specific 89% was fragile, not a prior that later got erased.** The untuned 0.8B reads "to match" correctly only 31% of the time with 8 worked examples (T1a probe, plan Section 13.14). Fine-tuning on MathGAP alone lifted it to 89%, but that did not survive larger models, the five-task mixture or more capacity. This fits Section 11.24: restoring the capped MathGAP data changed nothing.
3. **The "short of" question is a smaller case of the same pattern.** "How many mirrors short of Ava is Isabella?" gets its two names swapped. It is also held out, and falls from 88–94% to 47–61% at the rank-32 version's later checkpoints. It costs about 20 passages per wording.
4. **F2 also loses to errors that add up over long passages.** Pronouns, two facts in one sentence, unstated units and "lacks" (89% in F2) are each right about 90% of the time, but D16–D32 passages contain many of them. 47 of the rank-32 version's F2 passages end without an answer (invalid graph or no chain), against 44 for the task-specific translator. Even with "to match" fixed, F2 would stay near 54%.

**What would test them:**
- **Action-field version** showed what moving the sign into code buys: nothing for "to match", because the translator does not copy the phrase (next subsection). Its conversion table hand-codes the held-out wordings, so it was a **diagnostic only**, never the MathGAP fix.
- **Counterexample wordings: now running as the final version** (A6000 GPU 0, since 12:51 pm). Six new frames where "more" or "extra" goes with having fewer were written into `src/slm_decomposition/polarity.py` before training. A hash split trains three ("needs another N to equal", "With N more, X would have as many as Y", "If X were given N more, X and Y would be even") and holds out three ("It would take N more for X to reach Y", "X must collect N more before catching up with Y", "Only with N extra would X tie with Y"), plus "to match".
  - 400 MathGAP training sentences are reworded (replaced, not added), so the budget matches the rank-32 version exactly.
  - The primary readout is sentence accuracy on the three held-out frames, on copies of the F1/F2 dev panels with all 1,220 "to match" clauses reworded into them. The split happened to put the frame closest to "to match" into training, so a recovery on "to match" alone counts as weak evidence.
  - Success, fixed before training: "to match" and the held-out frames each at 80% or more, and no other task more than 2 points below the rank-32 version.
  - The "short of" question edit was taken out after review and is a separate arm, so the final version tests one change.
- **Seed check:** score "to match" in the existing MathGAP-only seed runs, to see whether 89% is typical or one lucky seed.
- **Repair without retraining:** in G1, other translators' probabilities flagged flipped comparisons with AUROC 0.95–0.99 (Section 11.17). Flipping a comparison when they prefer the other direction could recover much of F1.

#### Action-field version: copying the relation phrase does not recover the held-out wording (diagnostic)

**What ran.** The action-field version writes each MathGAP fact as literal fields, `Action: {"subject", "other", "phrase", "amount", "unit"}`, copying the relation cue from the sentence into `phrase`. A fixed code table (`src/slm_decomposition/action_fields.py`) turns the phrase into a signed relation. The table lists the held-out phrases too ("to match" and "lacks" → fewer, "surplus" → more), which the translator never sees in training. Everything else follows the first version: same capped mixture (7,065 MathGAP statement prompts rewritten into the field format), same recipe, one seed (17), trained and scored on the V100 cluster. Checkpoints 1,000–4,000 and the final weights were scored on the dev panels, and checkpoint 4,000 was selected by macro accuracy (61.0%). The first version and the task-specific translators were re-scored in the same job; their MathGAP audit matches the earlier V100 audit exactly.

**Selected weights against the same-job controls** (paired bootstraps over problem groups):

| Task | Action-field version | First version | Action-field version − first version | Task-specific | Action-field version − task-specific |
|---|---|---|---|---|---|
| MathGAP | 32.0% | 54.8% | **−22.8** (−25.2 to −20.4) | 84.3% | **−52.3** (−54.9 to −49.7) |
| CLUTRR | 69.2% | 67.3% | +1.9 (−0.7 to +4.6) | 66.4% | +2.8 (+0.2 to +5.3) |
| ProofWriter | 97.5% | 96.5% | +1.0 (0.0 to +2.2) | 98.7% | −1.2 (−2.3 to −0.1) |
| MedCalc | 72.4% | 71.4% | +1.1 (−1.1 to +3.3) | 73.4% | −0.9 (−4.4 to +2.4) |
| MuSiQue | 33.8% | 34.6% | −0.8 (−3.4 to +2.0) | — | — |

The format change touches only MathGAP prompts, and the other four tasks stay within about 2 points of the first version.

**MathGAP by wording, every checkpoint** (sentence accuracy on F1 and F2; columns as in the table above):

| Translator | F0 | F1 | F2 | "would need N more to match" | "lacks" | "surplus" | Pronouns | Two facts | Unstated unit | "short of" question | All other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Task-specific | 100% | 84.7% | 68.1% | 89% | 97% | 100% | 95% | 98% | 99% | 90% | 100% |
| First version | 100% | 36.9% | 27.5% | 32% | 97% | 99% | 89% | 91% | 94% | 88% | 100% |
| Action-field version, checkpoint 1,000 | 95.0% | 17.2% | 2.5% | **0%** | 95% | 77% | 62% | 70% | 85% | 90% | 99% |
| Action-field version, checkpoint 2,000 | 80.3% | 5.3% | 0.6% | **0%** | 29% | 51% | 70% | 55% | 78% | 80% | 96% |
| Action-field version, checkpoint 3,000 | 82.5% | 10.6% | 7.2% | **0%** | 95% | 49% | 78% | 77% | 84% | 53% | 96% |
| Action-field version, checkpoint 4,000 (selected) | 82.5% | 9.4% | 4.1% | **0%** | 91% | 15% | 79% | 75% | 83% | 29% | 94% |
| Action-field version, final | 81.6% | 10.0% | 6.6% | **0%** | 82% | 55% | 81% | 75% | 84% | 48% | 96% |

**Three failures** (counts for checkpoint 4,000 unless stated):
1. **It copies the familiar cue, not the held-out one.** For "Mia would need 12 more mugs to match Charlotte" it writes `"phrase": "more"` in 1,035 of about 1,080 facts (and "need" in 36), so the table gives the wrong sign. The table's entry for "to match" is never used. The scoring script's count agrees: 1,087 of 1,220 such facts flipped, 133 with other errors. This holds at every checkpoint (0%).
2. **It writes phrases the table does not list.** It writes "surplus of" 947 times (the table has "surplus"), "need" 87 times and "compared with" 19 times. Such a line cannot be converted, so its fact is dropped and the chain breaks. 235 of the 237 F1 passages and 240 of the 249 F2 passages that end with no chain contain such a line. "Surplus", which the first version reads 99% right, falls to 15%.
3. **It corrupts names in long passages.** Julian becomes "julia", Caleb "aleb", "calib" or "calab", Stella "stell" or "stellata", Aaron "aron". All 56 F0 failures are 32-step passages with a corrupted name; the 8- and 16-step F0 passages are 100% right. The corruption grows with training: 11 of the 64 32-step F0 passages at checkpoint 1,000, 62 of 64 at checkpoint 4,000. The first version and the task-specific translator never do this. One possible cause, untested: the format writes names lowercased inside JSON, which splits them into different tokens from the passage.

The held-out "short of" question, still written as free text, also degrades with training (90% to 29%).

**Reading.**
- **Moving the sign into code does not help while the translator cannot recognise the held-out phrase.** The table had the right sign for "to match"; the translator gave it the wrong phrase. This is hypothesis 1 above seen from another side: the obstacle is reading the unseen wording, not writing its sign.
- **A strict phrase table adds failures on wordings that free text handles.** A looser lookup (for example, accepting "surplus of" for "surplus") would fix failure 2, but choosing that rule after seeing these results is post-hoc and would only be a labelled diagnostic.
- **Decision:** The action-field version is not pursued. The final version (teaching the meaning with counterexample wordings) and E2-c (per-task adapters) remain the MathGAP options.
- **Caveats:** one seed, development panels, and the field format changes the decoding of every MathGAP line, so failures 2 and 3 belong to this format, not to the shared adapter.

#### E4: frozen whole-question controls (a protocol fault fixed; 0.8B results)

The first direct arm allowed 32 output tokens. The frozen 0.8B ignored "End with 'Answer: <answer>'" and began explaining ("Based on the provided text, we can determine…"), so 5,462 of 6,912 answers were cut off:
- MathGAP 0% (all 960 cut off);
- ProofWriter 0% (3,981 of 4,004);
- MedCalc 0% (137 cut off, 374 more without a parseable answer);
- CLUTRR 4.3% (375 cut off);
- MuSiQue 16.4% (9 cut off; the same as D0).

This measures output format, not reasoning, so the arm is **not used**. Its reasoning-first companion hit the 6-hour job limit before saving anything, because the script kept every generation in memory until all 6,912 were done.

The script was fixed on December 3 at 8:10 am PST:
- both arms now allow 512 output tokens, the same as the frozen 4B's reasoning-first arm;
- generations are saved every 128 questions, so a job cut off at its time limit resumes;
- each arm is split into three shards on three GPUs and merged in panel order (a merge test on the old outputs reproduced their scores exactly).

The two 0.8B arms were resubmitted with a 12-hour limit (`e4-frozen-08b-direct-2`, `e4-frozen-08b-cot-2`). The frozen 4B reasoning-first arm (`e4-frozen-4b-dev-1`) still runs the old script: it saves nothing until it finishes, and has a 9-hour limit (until about 11:40 am PST). It used the same 512-token limit, so its result is comparable if it finishes. A checkpointed three-shard rerun (`e4-frozen-4b-cot-2`, 24-hour limit) is queued with a Slurm dependency that starts it only if the old job fails or times out.

**Outcome:** the old 4B job timed out at 11:39 am without saving anything, so both original E4 reservations were lost. The dependency released the checkpointed rerun, which still waits for a node.

**The 0.8B reruns (done December 3, about 5:15 pm and 6:25 pm).** Both arms ran the frozen 0.8B on the same five development panels as the first version on the V100 cluster, with 512 output tokens, three shards each, merged in panel order. Accuracy at full coverage (cut-off and unparseable answers count as wrong):

| Task (items) | First version, same panels | Frozen 0.8B, direct | Cut off | Frozen 0.8B, reasoning first | Cut off |
|---|---|---|---|---|---|
| MathGAP (960) | 54.8% | 0.0% | 915 | 0.1% (0.0 to 0.3) | 943 |
| CLUTRR (900) | 67.3% | 5.2% (3.9 to 6.8) | 7, plus 265 with no parseable answer | 8.8% (7.0 to 10.7) | 144 |
| ProofWriter (4,004) | 96.6% | 44.6% (43.0 to 46.1) | 919 | 33.4% (31.6 to 35.2) | 1,821 |
| MedCalc (548) | 71.4% | 0.9% (0.2 to 1.8) | 55, plus 378 with no parseable answer | 16.2% (13.3 to 19.3) | 244 |
| MuSiQue (500) | 34.6% | 16.4% (13.2 to 19.6) | 0 | 20.4% (16.8 to 24.0) | 113 |

- **The frozen 0.8B is far below the first version on every task with either prompt**, so E4's B1 goal ("the hybrid beats B1 everywhere it applies") holds on dev by wide margins.
- **MuSiQue reproduces D0** (16.4% and 20.4%, against 16.4% and 20.2% in Section 11.20), a check that the new script matches the old protocol.
- **The 512-token limit still decides MathGAP and much of ProofWriter.** Even when told to end with the answer, the frozen 0.8B works through the passage step by step; on 8- to 32-step MathGAP passages it is still going at 512 tokens (915 and 943 of 960 cut off). Of the answers it did finish, it got 0 of 41 (direct) and 1 of 17 (reasoning first) right on MathGAP, and 58.4% and 61.2% on ProofWriter. These two rows are therefore lower bounds set by the output limit, not the model's ceiling.
- **Reasoning first helps where the answer fits** (MedCalc +15.3 points, MuSiQue +4.0, CLUTRR +3.6) and hurts on ProofWriter, where it doubles the cut-offs (1,821 against 919).
- **Cost:** 4.9 GPU-hours (direct) and 6.8 GPU-hours (reasoning first) across three V100s.
- **Consequence for the 4B bar (B2).** The checkpointed 4B rerun uses the same 512-token limit. The 4B also reasons at length, so on MathGAP and ProofWriter it will likely be cut off too, and B2 is the primary size bar for Table A. **Changed at 9:50 pm:** the 512-token 4B rerun (`e4-frozen-4b-cot-2`, never started) was cancelled and resubmitted with 2,048 output tokens as two three-GPU jobs (`e4-frozen-4b-cot-3a` and `-3b`, six shards in all, 14-hour limit, saved every 128 questions); the six parts are merged locally. `e4_frozen_dev.py` gained `--max-tokens` (default 512, so the 0.8B runs are unchanged). So that B1 matches, both 0.8B arms were resubmitted at about 10:05 pm on MathGAP and ProofWriter only, with 2,048 tokens (`e4-frozen-08b-direct-3`, `e4-frozen-08b-cot-3`; three GPUs each, 7- and 10-hour limits, merged on the server). The limits were cut at about 10:20 pm from the 24 and 48 hours first requested, using the measured times: per shard, the 512-token 0.8B runs spent about 1.4 h (direct) and 1.6–1.8 h (reasoning first) on MathGAP and ProofWriter; a longer limit scales batches that were cut off by up to 4 times; and the frozen 4B took about 2.2 times as long as the 0.8B on the same MuSiQue reasoning prompt (67 against 31 minutes). That gives bounds of about 5.5 h, 8.3 h and 12.4 h. A job that runs over keeps its saved chunks and resumes. The script's new `--tasks` option keeps only those panels; a merge of the existing 0.8B parts with the updated script reproduces their outputs and summary byte for byte.

#### Outside reviews (December 3) and what changed

Two outside reviews of these results arrived on December 3. Each claim was checked against the data before anything changed. All changes below were made before the runs they affect produced data.

**Claims checked and confirmed:**
- **E1's queued evaluation did not match the revised plan.** It fixed the seed-17 decomposer and reader as primary and seed 2 as peer, instead of choosing among the decomposers on the fit half.
- **ProofWriter's unscored answers.** All 1,998 items without a pipeline score are code-produced "Unknown" answers, and self-consistency and P(True) score every one. This correction is in the E3 section above; an earlier note in this report said no method scored them.
- **MuSiQue overlap.** 137 of the 250 E1 assessment questions share a single-hop question with the fit half. The 675 unused questions that share none with the 500 form only 341 connected groups. 641 of them also share no supporting paragraph, and 548 also share no answer.
- **The E3 compute ratio** already counts both of cross-scoring's teacher-forced passes. It is added time for the check, not end-to-end time; the text now says so.

**Claims rejected or narrowed:**
- **"rank-32 version beats the task-specific translators on four of five tasks."** It beats them on two (CLUTRR, MedCalc), ties ProofWriter and loses MathGAP by 37 points. MuSiQue has no task-specific translator to compare with.
- **"rank-32 version's 80.3% on MedCalc beats the 18-candidate pool's 79.8%."** The 79.8% is the 1,100-item test set with a 0.8B+4B pool (Section 11.13); the 80.3% is the 548-item dev panel, greedy. They are not compared.
- **"Harder fitting amplifies the 'more' shortcut" as an established cause.** The missing counterexample is checked (above); that it causes the failure is the hypothesis the final version tests.
- **"Cross-scoring ties self-consistency on four tasks."** Those comparisons are inconclusive, not ties. Parity needs a non-inferiority test with a margin fixed in advance.

**A later review (same afternoon)** proposed and tested a score for ProofWriter's "Unknown" answers (E3 section above). Its analysis reproduced exactly. Its coverage claim was narrowed (self-consistency still covers more at every target), and so was its "beats final" claim (the fallback degrades that baseline).

**Changes made (details in FUTURE_EXPERIMENTS.md and PAPER_OUTLINE.md):**
- **E1:** `e1-cross-dev-1` was cancelled and replaced by `e1-cross-dev-2`, which runs in this order:
  1. chooses the reader;
  2. chooses the decomposer among the first version, both E1-b seeds and the rank-32 version on the fit half;
  3. measures candidate recall at every hop before any scorer is tuned (is the greedy answer, the peer's answer or any of 4 samples right);
  4. compares greedy, two-candidate and sampled selection with the same pair;
  5. reads out once on the assessment half.

  Before submission, the read prompts that recall rebuilds from the outputs matched an earlier run's generation ledger exactly (635 of 635).
- **E2:** The rank-32 version's recipe is the candidate for the unified translator, pending seed 2 (queued). The final version (above) replaces the action-field version as the main MathGAP test, and the action-field version becomes a diagnostic (its result, the same day: "to match" 0% right, MathGAP −22.8 points against the first version). Per-task adapters (E2-c) are the fallback.
- **E3:** comparisons with self-consistency are reported as a MathGAP win and inconclusive elsewhere. ProofWriter is reported over all items, with scored and "Unknown" answers broken out. Code-produced "Unknown" answers get a defined score before the held-out test. "Final step" is renamed "last-line probability" where code makes the answer.
- **E10 (held-out test):**
  - the primary MuSiQue split is the 641 questions sharing no single-hop question or supporting paragraph with any development question, resampled by connected group (322 groups);
  - the 548 that also share no answer are a sensitivity check;
  - all 1,917 unused questions are a secondary test of new combinations of seen components.
  - Power is recomputed before any margin is fixed. Even with 641 independent questions the interval is about ±4.3 points, so a 3-point win over the 4B is not detectable there.
- **E6:** early stopping is compared with full execution at the same cutoff, reporting end-to-end time per item and agreement on accepted answers. The pipeline translates and scores every line before executing, so stopping can only save execution.
- **The paper:** centred on error localization and selective answering, where the pre-registered evidence is strongest (CLUTRR fresh set 6, MathGAP B1). One adapter across tasks, parity with the 4B, and compute saved by stopping early stay secondary until tested. The outline's acceptance percentages are replaced by explicit criteria for a main version and two fallbacks.

Sources:
- `runs/v100/e1-decomposer-{s17,s2}-selection/out/evaluation/` (selection and assessment);
- `runs/v100/u1-sweep-tr-b-1/out/translator-adapter` and `runs/v100/u1-baselines-c-1/out/cot-4b` (same-half baselines);
- `runs/v100/e3-u1-*-pilot-1/out/uncertainty/comparison.json` and `experiments/10-unified/results/e3_pilot_intervals.json` (from `experiments/10-unified/analysis/e3_intervals.py`);
- `runs/a6000/e2-capacity-gpu1-early-1/out/comparison.json` and `runs/a6000/e2-capacity-eval-1/out/{selected.json,comparison.json}` (checkpoints, final weights and same-GPU controls);
- `experiments/10-unified/results/e2_wording_audit.json` (from `experiments/10-unified/analysis/e2_wording_audit.py`; sentence-level audit of every translator above);
- `runs/v100/e4-frozen-08b-dev-1/out/direct-0.8b/summary.json`;
- Final version and the rank-32 version seed 2: `src/slm_decomposition/polarity.py` (frames, training data, held-out-frame panels; data in `runs/local/future-e2d/`) and `experiments/10-unified/specs/make_e2_followup_specs.py`;
- revised E1 evaluation: `experiments/10-unified/analysis/evaluate_e1.py` (`choose`, `frozen`, `arms`, `report`) and `experiments/10-unified/specs/e1-cross-dev-2.json`;
- MuSiQue overlap and groups: `experiments/10-unified/analysis/e10_musique_overlap.py`.

### 11.26 E4, E7 and E9 dispatch (December 3, 2026)

The E1 reader first stages completed for seeds 17 and 2. Their continuation and the revised selection run are queued. On the A6000 server, the final version seed-17 translator finished 10,000 updates and is evaluating its checkpoints. The action-field run and the one-seed capacity run still show MathGAP deficits of 22.8 and 8.8 points versus the first version on their respective devices.

- **E4 B3** runs four whole-question 0.8B fine-tunes on the first version training parents, with 1,966 MathGAP, 1,285 CLUTRR, 1,985 ProofWriter and 654 MedCalc optimizer updates. These approximate the per-task the first version update exposure. The prompts and answer supervision have different token costs, which the trainer records. The MuSiQue control continues under E1-d. [E4 job specification](../experiments/10-unified/specs/make_e4_followup_specs.py)
- **E4 B4 and B5** are in the V100 queue. B4 keeps the base predictions fixed, extracts claims from raw reasoning, and checks those claims with both U2 solver seeds. It includes an archived 0.8B pilot before the full B2/B3 analysis. B5 shares the first version’s translator and uses task-specific formal solvers. It retries a failed parse once and retains the pre-retry answer for comparison. [B4 implementation](../experiments/10-unified/analysis/e4_claim_gate.py) · [B5 implementation](../experiments/10-unified/analysis/e4_formal.py)
- **E7** prepared 500 2WikiMultiHopQA development questions in 484 evidence groups and queued the frozen baselines. Gold hop-IR replay matched 469 answers, including 451 with a mapped supporting paragraph for every read hop. The 31 conversion rejections remain in the 500-question end-to-end evaluation. The fine-tuning inputs contain 18,101 decomposition and 53,816 reader examples. [E7 data preparation](../experiments/10-unified/analysis/make_e7.py)
- **E9** queued an independent 128-pair factorial comparing both representations and both scopes at 0.8B and 4B. The historical trained judge is unavailable. This run uses its own frozen three-way judge and scores the same candidate claims with two U2 seeds. [E9 implementation](../experiments/10-unified/analysis/e9_factorial.py)
- **E10** has a draft freeze receipt. Final settings, calibration thresholds and hashes follow the E1 and E2 development decisions. Held-out inference awaits the signed receipt. [E10 draft](E10_PREREGISTRATION.md)

### 11.27 E4 B3, E5 calibration, E7 frozen controls and an E9 pilot (December 4, 2026; development only)

Four new sets of results arrived overnight:
- the four B3 jobs of E4 (V100 cluster, 10:23–11:56 pm December 3; fetched with verification at 12:30 am);
- a CPU analysis for E5;
- the frozen arms of E7 (0.8B and 4B), run on a local Apple-silicon GPU (MPS, bfloat16; done 1:11 am);
- an 8-item E9 pilot on the same GPU.

Each was checked against its raw outputs before being written up. The B3 comparison with the first version was recomputed independently from the per-item outputs: point estimates and discordant counts match `runs/local/future-e4-dispatch/e4-b3-vs-u1.json` exactly, and the intervals differ only in the third decimal, from the bootstrap draw (the values below are the recomputed ones). E5 was rerun and its output matched byte for byte. The same CPU session also rebuilt the E3 intervals, the 512-token E4 merges and the E7 data manifest; each matched its archived file byte for byte.

#### E4 B3: the matched whole-question fine-tune is the fair bar, and the pipeline still leads

**What ran.** For each formal task, the same Qwen3.5-0.8B was LoRA-tuned (first version's settings, seed 17) to answer the whole question directly ("Answer: …"), using the same training problems that first version's translator and solver were built from. It ran for as many optimizer updates as the first version spent on that task (MathGAP 1,966, CLUTRR 1,285, ProofWriter 1,985, MedCalc 654), which means repeated passes over the problems (about 10 on MathGAP). Each tuned model was scored on the first version's development panels on the V100 cluster.

| Task (items) | B3 | First version hybrid | B3 − first version (95% CI) | Only B3 right / only the first version right | Frozen 0.8B, better prompt (512 tokens) |
|---|---|---|---|---|---|
| MathGAP (960) | 26.0% (22.0 to 30.3) | 54.8% | **−28.8** (−33.6 to −23.7) | 103 / 379 | 0.1% |
| CLUTRR (900) | 63.3% (60.1 to 66.4) | 67.3% | −4.0 (−8.1 to 0.0) | 156 / 192 | 8.8% |
| ProofWriter (4,004) | 89.2% (87.8 to 90.7) | 96.6% | **−7.3** (−9.3 to −5.4) | 124 / 418 | 44.6% |
| MedCalc (548) | 15.7% (12.6 to 18.8) | 71.4% | **−55.7** (−60.2 to −51.1) | 16 / 321 | 16.2% |

**Ranking its own answers** (assessment half of the same group-disjoint split as E3; AUROC of the answer score for right against wrong answers):

| Task | B3 answer probability: AURC / AUROC | First version two-seed cross-score: AURC / AUROC |
|---|---|---|
| MathGAP | 0.749 / 0.63 | 0.219 / 0.86 |
| CLUTRR | 0.254 / 0.70 | 0.089 / 0.96 |
| ProofWriter | 0.028 / 0.84 | 0.0125 / 0.67\* |
| MedCalc | 0.781 / 0.50 | 0.077 / 0.88 |

\*The pipeline's ProofWriter AUROC is depressed by the code-produced "Unknown" answers it leaves unscored, which tie as one block (Section 11.25); the all-theory rule fixes this before E10. AURC mixes accuracy and ranking, so B3's higher AURC partly reflects its lower accuracy; AUROC isolates ranking.

**Cost per item** (batch time): B3 0.10, 0.05, 0.05 and 0.18 seconds; the first version 2.90, 1.08, 1.04 and 1.29 seconds (MathGAP, CLUTRR, ProofWriter, MedCalc). The pipeline costs 7–28 times as much per answer.

**Reading.**
- **Training, not the pipeline, closes most of the gap to the frozen model on CLUTRR and ProofWriter.** CLUTRR rises from 8.8% frozen to 63.3% with whole-question tuning, against 67.3% for the pipeline; ProofWriter from 44.6% to 89.2%, against 96.6%. Earlier comparisons with the frozen model therefore overstated what the pipeline itself adds. On CLUTRR its accuracy lead over matched tuning is 4 points, at the edge of significance.
- **MathGAP: whole-question tuning learned the base rate, not arithmetic.** B3 answers "0" on 750 of 960 passages; 248 of its 250 right answers are zeros (315 gold answers are zero), so only 2 non-zero answers are right. Its accuracy is flat across depth and wording (21–31% on every panel), while the first version gets 100% on the template wording.
- **On the two longest held-out-wording panels B3 beats the first version** (D32-F1 26.6% against 14.1%; D32-F2 26.6% against 4.7%): first version's flipped "to match" sentences make it worse than guessing the most common answer there.
- **MedCalc: 654 updates of whole-question tuning do not teach the calculators** (15.7%, the same as the frozen model reasoning first). The pipeline's code calculators are what carry this task.
- **The pipeline's clearest advantage is in knowing when it is wrong.** Its cross-score separates right from wrong answers far better than B3's own probability on MathGAP, CLUTRR and MedCalc (AUROC 0.86–0.96 against 0.50–0.70), and only the pipeline can point at the sentence responsible. *(Corrected December 5, 9:00 pm, after a teammate review: these AUROCs count the pipeline's refused items, unanswered because a graph failed its code checks, as score 0. Among answered items the cross-score AUROC is 0.82, 0.62 and 0.86 on MathGAP, CLUTRR and MedCalc, so on CLUTRR it is below B3's 0.70; there the advantage comes from refusing 106 of 360 stories. AURC, which treats refusals as abstentions, is lower for the pipeline on every task.)*
- **Caveats.**
  - One seed, development panels.
  - Direct answers only. A reasoning-first tuned arm would be a stronger bar on CLUTRR, at a cost.
  - Matching optimizer updates does not match tokens: B3's targets are a few tokens per problem.
  - MuSiQue's matched control is E1-d, still training.

**For the paper.** This is criterion 4 of PAPER_OUTLINE.md (baselines with matched supervision). The accuracy claim against B3 holds on MathGAP, ProofWriter and MedCalc, but not clearly on CLUTRR, so the paper should lead with reliability: ranking, localization and abstention. Raw accuracy against tuned whole-question models is not the lead claim. B4 (a claim gate over B2/B3 reasoning) and B5 (a formal-only pipeline) are queued.

Sources: `runs/v100/e4-b3-{quantity,kinship,rules,calculator}-s17-1/out/eval/` (outputs and summaries), `runs/v100/u1-v100-eval-1/out/hybrid` (first version), `runs/v100/u2-v100-eval-1/out/full` (cross-scores), `experiments/10-unified/analysis/e4_whole_sft.py` (build and evaluation).

#### E5: a finite-sample guarantee holds only on CLUTRR and MedCalc

**What ran.** `experiments/10-unified/analysis/e5_group_calibration.py` applies Learn-then-Test to U2's fixed outputs with the combined score. Development groups are split three ways: to propose cutoffs, to calibrate them, and to assess. Calibration draws one question per independent group: a MathGAP problem, a ProofWriter theory, a MedCalc note, or a MuSiQue cluster of questions sharing a single-hop question or supporting paragraph. It then tests, with an exact binomial test, whether the error among accepted answers is below the target. The family-wise level is 10%, with a Holm correction over all 153 task × cutoff × target tests. The split differs from E3's, so the assessed counts differ slightly.

| Task (assessed; calibration groups) | Target 5% | Target 10% | Target 20% | Without a guarantee, at the 10% target: answered / observed error |
|---|---|---|---|---|
| MathGAP (384; 96) | none | none | none | 41.9% / 11.2% |
| CLUTRR (360; 270) | none | **54.2% / 4.1%** | **69.4% / 5.6%** | 70.0% / 5.6% |
| ProofWriter (1,612; 72) | none | none | none | 44.1% / 0.1% |
| MedCalc (233; 107) | none | none | **45.1% / 0.0%** | 54.9% / 3.1% |
| MuSiQue (207; 78) | none | none | none | 0.5% / 0% |

Cells with a guarantee give the answered share and the observed error on the assessment groups.

**Reading.**
- **A guarantee needs many independent groups and a low error rate.** CLUTRR has both. ProofWriter's errors are rare, but one question per theory leaves only 72 calibration draws, too few to certify any target. MathGAP's error is too high near the top of its ranking, and its empirical thresholds overshoot their targets (9.2% observed at 5%, 11.2% at 10%). MuSiQue is answered almost nowhere.
- **Decision (PAPER_OUTLINE.md, Section 7 fallback):** the paper says "selective prediction with development-calibrated thresholds" and reports observed error against the target on held-out data. It claims a finite-sample guarantee only for CLUTRR (10% and 20%) and MedCalc (20%), and only if E10 confirms them.

#### E7: frozen controls on 2WikiMultiHopQA (all three arms done, 1:11 am December 4)

The frozen models ran on the 500 prepared development questions (484 evidence groups) on a local Apple-silicon GPU (MPS, bfloat16). They used the same E4 script, prompts and 512-token limit. All three arms used identical inputs and references (same hashes), batch size 4 and pinned model revisions. A rescore from the saved outputs reproduces every summary exactly.

| Frozen arm | Exact match (95% CI) | Token F1 | Cut off at 512 tokens | Wall time |
|---|---|---|---|---|
| 0.8B, direct | 21.6% (18.1 to 25.3) | 30.7% | 0 (24 answers unparseable) | 7.4 min |
| 0.8B, reasoning first | 46.4% (42.0 to 50.8) | 54.5% | 63 | 26.4 min |
| 4B, reasoning first | **67.6%** (63.3 to 71.8) | 76.8% | 33 | 65.8 min |

Paired differences (2,000 resamples of evidence groups):
- **4B minus 0.8B, both reasoning first: +21.2 points** (+17.0 to +25.3). On 124 questions only the 4B is right; on 18 only the 0.8B.
- **0.8B, reasoning first minus direct: +24.8 points** (+20.5 to +29.3); 145 against 21.

**By question kind** (125 questions each; exact match for 0.8B direct / 0.8B reasoning first / 4B reasoning first):

| Kind | 0.8B direct | 0.8B reasoning first | 4B reasoning first | 4B cut off |
|---|---|---|---|---|
| Comparison | 35.2% | 77.6% | 92.8% | 0 |
| Bridge comparison | 41.6% | 68.8% | 92.0% | 1 |
| Inference | 1.6% | 12.0% | 47.2% | 13 |
| Compositional | 8.0% | 27.2% | 38.4% | 19 |

The 31 questions whose gold hops could not be converted to hop lines (kept in the denominator) score 12.9%, 35.5% and 58.1%. The other 469 score 22.2%, 47.1% and 68.2%.

**Reading.**
- **E7's bar is the frozen 4B at 67.6%,** far above its MuSiQue counterpart (46.0%). The datasets differ, and so does the platform, so the two are not compared as numbers. E7's pre-set goal is for the trained 0.8B pipeline to beat the frozen 0.8B by at least 10 points, so it needs at least 56.4% here; matching the 4B is a bonus.
- **The 4B's lead comes from comparison questions, which it nearly solves** (92–93%). Those are lookups of two facts followed by a comparison: a dates or numbers comparison that code can execute exactly, as for the formal tasks. The pipeline can reach the 4B only if its lookups are about as reliable as the 4B's on these questions.
- **Compositional and inference questions are hard even for the 4B** (38.4% and 47.2%). These are two-hop chains like MuSiQue's, and they hold 32 of the 4B's 33 cut-offs. This is where a decomposed pipeline has room to win, and where errors carried from hop to hop decided MuSiQue (Section 11.23).
- **The 512-token limit still matters, but bounds the result by only a little.** If every cut-off answer were right, the 4B would reach at most 74.2% and the 0.8B reasoning first 59.0%. No rerun is planned unless the pipeline comes within that margin.
- **Platform.** These numbers come from different hardware and precision than the V100 tables. The E7 pipeline arms must run on the same platform as these controls, or the controls must be repeated on the V100 (`e7-frozen-dev-1`, queued there). The local run took 1 h 40 min for all three arms.

#### E9: an 8-item pilot of the representation × scope factorial

Four paired worlds, one at each depth (8, 12, 16, 24), were run with the local paired-world generator (`runs/local/future-e9/paired-worlds`, 128 worlds). The generator was rebuilt here; the teammate's original is not available. Each world was run with both representations (equation, literal action fields) and both scopes (target sentence only, a window of context), with a 4B or 0.8B producer and both U2 0.8B seeds as scorers. Complete answers right, of 8:

| Producer | Equation, target | Equation, window | Action, target | Action, window |
|---|---|---|---|---|
| 0.8B | 0 | 0 | 0 | 0 |
| 4B | 0 | 0 | 8 | 6 |

- **Only the 4B with the action format answers.** The 0.8B's action lines are 79% faithful per relation but never all right within a world.
- **The comparison is confounded by format.** The action prompt includes a worked serialization example and the equation prompt does not. The 0.8B's equation arm hit the 128-token limit on 90 of 136 claims, and its window arm often returned both sentences.
- **Before the full 128-pair run** (`e9-paired-worlds-1`, queued on the V100 cluster), the equation prompt needs a matched worked example. Otherwise the factorial measures prompt quality, not representation.
- This is exploratory, and too small for any estimate.

#### B3 on the A6000: same-GPU comparison with the rank-32 version (December 4, 1:53 am)

The four V100-trained B3 adapters were scored on the A6000 (GPU 1, `e4-b3-eval-a6000-1`) on the development panels of `e2-capacity-eval-1`, which are byte-identical to the V100 panels. This puts B3 on the same GPU type as the A6000 controls. B3 reproduces across GPU types: 98.5–99.7% of items have the same correctness on both, and accuracy moves by at most 1.1 points.

| Task | B3 (A6000) | First version − B3 (95% CI) | Rank-32 version − B3 | Task-specific − B3 |
|---|---|---|---|---|
| MathGAP | 27.1% | +27.9 (+22.9 to +32.7) | +19.2 (+14.4 to +23.8) | +56.5 (+51.2 to +61.4) |
| CLUTRR | 63.0% | +4.6 (+0.3 to +8.6) | **+20.2** (+16.3 to +24.0) | +3.9 (−0.2 to +7.9) |
| ProofWriter | 89.1% | +7.0 (+5.1 to +9.2) | +8.7 (+7.0 to +10.5) | +9.5 (+7.9 to +11.2) |
| MedCalc | 15.7% | +55.1 (+50.4 to +59.7) | +64.6 (+60.0 to +68.8) | +57.3 (+52.4 to +61.7) |

- **The teammate's point holds on one GPU type.** With the rank-32 version's translator, the pipeline beats the matched whole-question model on CLUTRR by 20.2 points, not 4. The rank-32 version beats B3 on all four formal tasks.
- **Caveat:** The rank-32 version is one seed, selected on these same panels, and two the first version retrains differed by 7.3 points on CLUTRR. The claim waits for E2's second seed (final version's or the rank-32 version's, depending on the final version's result).

#### Plan changes after a teammate review (December 4, about 1:40 am)

A teammate reviewed the plan in light of these results. Each point was checked against the data before anything changed.

| Recommendation | Check | Change |
|---|---|---|
| Fix E9's prompt before the 128-pair run | Confirmed, and the confound is larger than "format": the action prompt's worked example is the held-out "to match" sentence itself, and the equation prompt has no example and no "only the line after 'Sentence:'" rule. The 4B's equation failures were format (82 of 136 lines unparseable, 8 wrong) | Fixed in two passes on the 8-item pilot. First pass: the same worked sentence and a one-line instruction (0.8B equation-target 0/8 → 4/8 worlds). The 4B still answered "None" for sentences already in canonical form. Second pass: scope wording mirroring the action prompt and "copy a canonical sentence unchanged". 4B equation-target: 6/8 worlds, 134 of 136 lines right (action-target 8/8). The window cells stay at 0/8 worlds, but their remaining errors are scope effects rather than format: the 4B merges the earlier sentence into the fact (8 lines), and the 0.8B repeats it (104 lines). The V100 run (`e9-paired-worlds-1`, job 56224320) was cancelled before it started; the full run moved to A6000 GPU 1 (`e9-paired-worlds-a6000-1`, started 1:53 am, about 2–4 h). The 4 pilot worlds are part of the 128, so the analysis is reported with and without them |
| Make E2's second seed depend on the final version | Confirmed: if the final version passes, E10 needs the final version's peer seed, not the rank-32 version's | `e2-capacity-s2-1` taken off the A6000 queue at 1:38 am before it started. After the final version: pass → `e2-polarity-s2-1` (new spec, differs only in seed); fail → `e2-capacity-s2-1`, then E2-c. The final version was at step 5 of 14 at 1:38 am |
| Frame B3's lower cost in Table A | Confirmed, with two corrections. B3 writes about 4–8 output tokens, not one. "rank-32 version's 83.2% on CLUTRR makes the margin +20" mixes GPU types (A6000 against V100) and uses one the rank-32 version seed selected on these panels | PAPER_OUTLINE.md wording rule: report B3's accuracy, cost and error-detection AUROC together; compare an E2 translator with B3 only on one GPU type |
| Rerun E5 after the E2 decision and the ProofWriter fix | Confirmed, with a limit. Under Holm over 153 tests, certifying δ = 0.05 / 0.10 / 0.20 needs at least 143 / 70 / 33 accepted calibration groups with zero errors; MathGAP has 96 and ProofWriter 72, so neither can certify 5% whatever the translator | Rerun planned before the E10 freeze. Proposed (development only): fixed-sequence testing over cutoffs within each task × target with Bonferroni over 15 pairs, which needs 98 / 48 / 23 |
| Reserve a large clean E7 held-out split | Confirmed and drawn. 5,901 unused dev questions share no supporting article with the 500-question panel or the E7 training subset (5,112 groups, the largest 9). Only 116 bridge-comparison questions qualify | Draft 1,000-question panel (all 116 bridge comparisons, then 295 compositional, 295 inference, 294 comparison; 944 groups, the largest 4) in `runs/local/future-e7/heldout-draft/` from `make_e7_heldout.py`, drawn from metadata only. Strict sensitivity set: 2,635 questions sharing no article with any training question (no bridge comparisons). E10_PREREGISTRATION.md updated; not frozen |
| Tighten E10 endpoint 3 | Confirmed that last-line probability is a strawman on ProofWriter under the all-theory rule (0.0212). Not adopted as proposed: B3's answer probability ranks B3's own answers, so it cannot be a comparator in a same-answer AURC test | Endpoint 3: self-consistency and own weakest-element probability are the primary comparators, and last-line probability is a labelled reference on code-executed tasks. New endpoint 3b compares systems: each system's AUROC on its own answers and risk at matched coverage, with accuracy and time per item alongside |

Sources: `runs/local/mac-dev-20261203/` (`cpu/e5-calibration.json`, `e7-metal/out/`, `e9-metal-pilot/out/`, `cpu/RESULTS.md`, `e9-metal-pilot/RESULTS.md`); `experiments/10-unified/analysis/e5_group_calibration.py`, `e9_factorial.py`, `make_e7.py`.


### 11.28 Final version fixes the MathGAP wording, and the full E9 factorial (December 4, 2026; development only)

Two A6000 runs finished overnight: final version (`e2-polarity-s17-1`, GPU 0, 12:51 pm December 3 to 3:26 am; training 7.2 h, scoring 7.4 h) and the full E9 factorial (`e9-paired-worlds-a6000-1`, GPU 1, 1:53–3:08 am). Both are development results.

#### Final version: polarity counterexamples remove the "to match" failure, including on frames never trained on

Final version is the rank-32 version's recipe (rank 32, two epochs, seed 17, same mixture size) with 400 MathGAP training sentences reworded into three counterexample frames (Section 11.25). Every arm below was scored on the same A6000 GPU type. The final weights were selected (macro accuracy 78.7%; checkpoints 2,500 / 5,000 / 7,500: 73.7% / 75.8% / 78.0%).

Primary readout, sentence accuracy on the three held-out frames (the 1,220 "to match" clauses of the F1/F2 dev panels reworded, gold unchanged):

| Held-out frame | Clauses | Final version | Rank-32 version | First version | Task-specific |
|---|---|---|---|---|---|
| "It would take N more for X to reach Y" | 428 | **99.5%** | 1.2% | 45.3% | 95.8% |
| "X must collect N more before catching up with Y" | 394 | **98.2%** | 5.8% | 5.1% | 26.1% |
| "Only with N extra would X tie with Y" | 397 | **97.5%** | 2.3% | 64.0% | 95.2% |
| "would need N more to match" (original wording) | 1,082 | **99.8%** | 7.2% | 31.9% | 88.8% |

Whole tasks against the rank-32 version (paired, 95% group-bootstrap intervals):

| Task | Final version | Rank-32 version | Final version − rank-32 version | Final version − first version | Final version − task-specific |
|---|---|---|---|---|---|
| MathGAP | 94.6% | 46.3% | **+48.3** (+45.9 to +50.7) | +39.6 (+36.8 to +42.4) | +11.0 (+8.6 to +13.4) |
| CLUTRR | 84.6% | 83.2% | +1.3 (−0.8 to +3.3) | +17.0 (+13.9 to +20.1) | +17.7 (+14.8 to +20.7) |
| ProofWriter | 97.5% | 97.9% | −0.4 (−1.1 to +0.2) | +1.3 (−0.1 to +2.8) | −1.2 (−2.3 to −0.1) |
| MedCalc | 79.9% | 80.3% | −0.4 (−2.7 to +2.2) | +9.1 (+5.8 to +12.6) | +6.9 (+3.3 to +10.6) |
| MuSiQue (hops) | 37.0% | 39.2% | **−2.2** (−4.8 to +0.4) | +2.4 (−1.0 to +6.0) | – |

- **The polarity shortcut is gone.** Each held-out frame is read correctly 97.5–99.5% of the time, against 1–6% for the rank-32 version. The frames were unseen in training, so this is not a near-paraphrase effect (the rule set before training). MathGAP F1 goes from 23.1% to 99.1% and F2 from 15.6% to 85.0%; on the reworded panels, 99.1% and 81.3%.
- **Final version is now the best MathGAP translator**, 11.0 points above the task-specific one, and it keeps the rank-32 version's gains elsewhere: CLUTRR +17.0 and MedCalc +9.1 against the first version.
- **Other wordings improved too:** "lacks" 97.3% (rank-32 version 93.7%), pronoun sentences 96.2% (88.4%), short questions 91.1% (61.4%).
- **What remains on MathGAP is graph shape, not polarity:** F2's 48 wrong passages include 31 graph errors (22 invalid shapes, 9 with no chain) and 2 "to match" errors.
- **The pre-set rule is missed on one point.** "To match" and each held-out frame are far above 80%, but MuSiQue falls 2.2 points below the rank-32 version (37.0% against 39.2%; 18 against 29 discordant questions), past the 2-point limit by one question. The interval includes zero. Read strictly, the rule says the final version fails.
- **Decision (user, 8:35 am):** run both second seeds on A6000 GPU 0: `e2-polarity-s2-1` (final version with seed 2) first, then `e2-capacity-s2-1` (rank-32 version with seed 2). The deviation from the rule is recorded here. Seed 2 shows whether the MuSiQue drop repeats, and gives E10 the peer seed it needs whichever recipe is adopted. E2-c (per-task adapters) is not started.
- **Against B3 on the same GPU type** (Section 11.27's A6000 scoring; panels byte-identical): MathGAP +67.5 (+62.9 to +72.0), CLUTRR +21.6 (+17.8 to +25.2), ProofWriter +8.4 (+6.6 to +10.2), MedCalc +64.2 (+59.9 to +68.4). One seed, selected on these panels.
- **A confirmed claim still needs fresh panels:** new "to match" and held-out-frame passages, generated with new seeds and names and scored once.

#### E9: action fields beat signed equations by 33 points for the frozen 4B; no clear interaction with scope

128 paired worlds (256 questions; depths 8, 12, 16 and 24, 64 questions each; 4,352 claims per cell), the matched prompts of Section 11.27, frozen producers, and the two U2 0.8B seeds plus a frozen 0.8B three-way judge as scorers. Answer accuracy (the whole chain right):

| Producer | Equation, target | Equation, window | Action, target | Action, window |
|---|---|---|---|---|
| 4B | 54.7% | 40.2% | **84.8%** | 76.6% |
| 0.8B | 9.8% | 0.0% | 0.0% | 0.0% |

Effects for the 4B (95% intervals resampling worlds):

| Effect | All 128 worlds | Without the 4 pilot worlds |
|---|---|---|
| Action − equation (answers) | **+33.2** (+24.8 to +41.8) | +32.7 (+24.0 to +41.3) |
| Window − target (answers) | −11.3 (−18.2 to −4.5) | −10.1 (−16.9 to −3.2) |
| Interaction (answers) | +6.3 (−5.9 to +18.4) | +4.8 (−7.7 to +16.9) |
| Action − equation (relations right) | +3.6 (+2.8 to +4.4) | +3.6 (+2.7 to +4.4) |
| Interaction (relations right) | +1.6 (+0.4 to +2.9) | +1.5 (+0.2 to +2.7) |

- **Representation matters a lot; scope matters less; they barely interact.** The pre-set goal, a clear interaction, is not met: for the 4B the answer interaction's interval spans zero. Leaving out the pilot worlds, on which the prompt was tuned, changes nothing.
- **A small per-relation gap compounds over long chains.** With the target sentence alone, relations are right 98.9% of the time as action fields and 96.1% as equations, but over 17 relations per question that is a 30-point answer gap. The gap grows with depth: at depth 24, action-target 90.6% against equation-target 37.5%.
- **The window hurts both formats.** The 4B sometimes folds the earlier sentence into the fact.
- **The frozen 0.8B cannot produce chains in either format.** Its relations are 81–82% right with the target sentence alone, but no world is complete in the action format. With the window, its equation cell collapses (19% of relations right; only 889 of 4,352 claims parse) because it repeats the earlier sentence.
- **Cross-scoring separates right from wrong claims** (AUROC 0.977–0.999 on parseable 4B claims). The frozen three-way judge is too strict to use as a gate: it rejects about 1,100 correct 4B claims per cell (about 27%), so requiring every claim to be "supported" answers at most 7 of 256 questions. It accepts no wrong action-field claim and 4–24 wrong equation claims.
- **Cost:** action fields take about twice the 4B generation time of equations (about 1,275 against 630 batch seconds per cell), because the JSON lines are longer.
- **Scope of the result:** this is a frozen producer with prompts, not a trained translator. It favours literal action fields when the model is not trained. The action-field version (Section 11.25) showed that a trained action-field translator still copied "more" from "to match", and the final version fixes that wording within the equation format.

Sources: `runs/a6000/e2-polarity-s17-1/out/` (`comparison.json`, `wording_audit.json`, `selected.json`); `experiments/10-unified/results/e2d_vs_b3_a6000.json`; `runs/a6000/e9-paired-worlds-a6000-1/out/{0.8b,4b}/summary.json`; `experiments/10-unified/results/e9_readout.json` (from `experiments/10-unified/analysis/e9_readout.py`).

### 11.29 E4 B5: the formal-only pipeline (December 4, 2026; development only)

B5 is the formal-only arm of Table A, after Logic-LM++ and VFR-LLM. It uses the first version's own 0.8B translator and each task's code solver. When a translated line fails the parser, B5 asks the translator once more, with the same output limit. When the solver cannot produce an answer, B5 gives no answer. The first version differs in two respects. When the code cannot run, its learned 0.8B step solver answers instead. And B5 rejects a whole translation if any line still fails the parser after the retry, while the first version answers whenever the lines on its answer path parse. B5 therefore does not measure the learned fallback alone (corrected December 4, 8 pm; route breakdown in Section 11.31). It is not an independent system with its own translator, and it has one retry rather than open-ended self-refinement. MuSiQue has no formal solver, so B5 does not apply there.

All four jobs ran on the V100 cluster, like the first version's comparison run (`u1-v100-eval-1`):
- CLUTRR, ProofWriter and MedCalc: 11:07–11:34 pm December 3;
- MathGAP: hit its 1-hour limit at 896 of 960 passages and was resumed from its saved generations (10:33–10:57 am December 4).

Every item is paired with the first version's answer to the same item. Intervals resample groups (worlds, theories or questions), 2,000 times.

| Task (items) | B5 | First version | B5 − first version (95% CI) | Only B5 right / only the first version right | B5 gives no answer | B5 accuracy on what it answers (first version on the same items) |
|---|---|---|---|---|---|---|
| MathGAP (960) | 54.8% | 54.8% | 0.0 (0.0 to 0.0) | 0 / 0 | 31 (3.2%) | 56.6% (56.6%) |
| CLUTRR (900) | 65.2% | 67.3% | −2.1 (−3.1 to −1.2) | 0 / 19 | 248 (27.6%) | 90.0% (90.8%) |
| ProofWriter (4,004) | 93.6% | 96.6% | −3.0 (−5.1 to −1.2) | 0 / 121 | 148 (3.7%) | 97.1% (97.1%) |
| MedCalc (548) | 70.6% | 71.4% | −0.7 (−1.5 to −0.2) | 0 / 4 | 28 (5.1%) | 74.4% (74.4%) |

- **B5 is never right where the first version is wrong.** The first version is at least as good on every task, and ahead on three. On ProofWriter, CLUTRR and MedCalc the intervals exclude zero. The goal in FUTURE_EXPERIMENTS E4, "beats B5 everywhere it applies", is met on three tasks and tied on MathGAP.
- **First version's 0–3 point lead is mostly not the learned fallback** (corrected December 4, 8 pm; Section 11.31). A learned step lies on the first version's answer path in only 5 of the 144 items the first version alone gets right. The first version answered the other 139 by code:
  - ProofWriter: all 121 are B5 parse failures. The malformed line lies off the first version's answer path, so the first version's code answered without it, while B5 rejected the whole translation;
  - CLUTRR: on the 13 chains B5's solver could not close, every step on the first version's answer path is code. The 1 parse failure is the only item the fallback decided;
  - MedCalc: all 4 are parse failures that first version's step solver read, so these are the fallback's.
- **Five CLUTRR questions differ for another reason.** On these, B5's solver returns a relation one generation further than the first version's, for example "grandfather" where the first version says "father".
- **On MathGAP the two give identical answers on all 960 passages.** In the first version the code answers every MathGAP passage it can, and the step solver never rescues one that B5 misses. MathGAP's 31 unanswered passages (29 without a complete chain, 2 parse failures) are wrong in the first version as well. B5's single retry was used on 2 passages and changed neither.
- **The retry helps only on ProofWriter.** There it repaired 68 items and damaged none: 91.9% → 93.6%. On CLUTRR it repaired 2 of 7 retried items, and on MathGAP and MedCalc it changed nothing.
- **What this means for the paper.** B5 is a strong baseline because it shares the first version's translator. Most of the first version's accuracy comes from the translator and the code. The learned fallback decides at most 5 items here; most of B5's shortfall is its rule of rejecting a whole translation over one bad line. The first version's advantage over B5 is real but small, so Table A should report it as such. B5's own abstention is a selective rule in its own right: on CLUTRR it answers 72.4% of questions at 90.0% accuracy. Section 11.31 compares the first version's ranking with it at the same coverage. That comparison belongs to the risk–coverage readout, not to Table A's accuracy column.
- **Cost:** generation calls and tokens per item are within 1% of the first version's, since the two make the same translator calls. Batch times come from separate jobs and are not compared.

Sources:
- `runs/v100/e4-b5-quantity-1/out/eval/` (MathGAP);
- `runs/local/results-review-20261204/v100/e4-b5-{kinship,rules,calculator}-1/out/eval/` (checksums verified against the folder's `SHA256SUMS`);
- `runs/v100/u1-v100-eval-1/out/hybrid` (first version);
- `experiments/10-unified/results/e4_b5_readout.json`, from `experiments/10-unified/analysis/e4_b5_readout.py`. Its CLUTRR, ProofWriter and MedCalc numbers match `runs/local/results-review-20261204/paired-review.json` exactly;
- `experiments/10-unified/analysis/e4_formal.py` (B5 itself).

### 11.30 Three more V100 runs: the frozen 0.8B at 2,048 tokens, E7's controls on the V100, and B4 over B3 (December 4, 2026; development only)

These three runs finished overnight on the V100 cluster:
- the B4 gate over B3, at 12:09 am;
- E7's frozen controls, at 2:54 am;
- the frozen 0.8B direct arm at 4:00 am and its reasoning-first arm at 7:34 am.

They were fetched to `runs/local/results-review-20261204/v100/`, and their checksums match that folder's `SHA256SUMS`. Every number below was recomputed from the per-item outputs. Where `paired-review.json` in the same folder reports a figure, the two agree exactly.

#### E4 B1: the frozen 0.8B with 2,048 output tokens

At 512 tokens, most frozen 0.8B answers on MathGAP and many on ProofWriter were cut off (Section 11.25). Both arms were therefore rerun on these two tasks with four times the room. Accuracy for direct / reasoning first:

| Task (items) | 512 tokens | 2,048 tokens | Gain (95% CI) | Still cut off at 2,048 | First version |
|---|---|---|---|---|---|
| MathGAP (960), direct | 0.0% | 0.2% | +0.2 (0.0 to +0.5) | 736 (was 915) | 54.8% |
| MathGAP (960), reasoning first | 0.1% | 0.6% | +0.5 (+0.1 to +1.0) | 796 (was 943) | 54.8% |
| ProofWriter (4,004), direct | 44.6% | 53.9% | +9.3 (+8.4 to +10.3) | 280 (was 919) | 96.6% |
| ProofWriter (4,004), reasoning first | 33.4% | 48.6% | +15.2 (+13.9 to +16.7) | 738 (was 1,821) | 96.6% |

- **The longer limit never costs an answer.** The 2,048-token run is right on every item the 512-token run got right: 0 items go the other way in all four rows.
- **MathGAP stays at about zero.** Even the "direct" prompt runs out of room on 77% of passages, because the frozen model reasons at length either way. If every cut-off answer were right, the ceilings would be 76.9% and 83.5%, so the cap is still binding. But on the 164–224 passages where it is not cut off it is almost always wrong: 2 and 6 right answers in all. The frozen 0.8B does not solve MathGAP, with any prompt or limit tried.
- **ProofWriter improves but stays far below the first version.** The gap to the first version is 42.7 points direct (40.8 to 44.6) and 48.0 points reasoning first (46.0 to 49.9).
- **For Table A.** The frozen 0.8B rows use these 2,048-token numbers on MathGAP and ProofWriter, and the 512-token numbers on the other three tasks, where few answers were cut off. The table should note the cut-offs. Reasoning first stays below direct on ProofWriter at both limits.

#### E7: the frozen controls repeated on the V100

The same 500 questions, prompts and 512-token limit as the local Apple-silicon run (Section 11.27), on the V100s that will run the pipeline arms:

| Arm | V100 | Local GPU | V100 − local (95% CI) | Identical answers |
|---|---|---|---|---|
| 0.8B direct | 21.2% | 21.6% | −0.4 (−1.4 to +0.4) | 479 of 500 |
| 0.8B reasoning first | 44.6% | 46.4% | −1.8 (−4.8 to +1.0) | 377 |
| 4B reasoning first | 66.8% | 67.6% | −0.8 (−2.6 to +1.0) | 463 |

- **The platforms agree** to within 1.8 points, and no interval excludes zero. Reasoning-first answers differ more often (123 of 500 for the 0.8B), because long generations drift apart under different precision. The right/wrong verdict changes on far fewer of them (55).
- **On the V100, the 4B leads the 0.8B by 22.2 points** (+18.0 to +26.9), both reasoning first. Reasoning first leads direct by 23.4 (+18.8 to +27.9).
- **By question kind** (V100; 0.8B direct / 0.8B reasoning first / 4B):

  | Kind | 0.8B direct | 0.8B reasoning first | 4B |
  |---|---|---|---|
  | Comparison | 32.0% | 74.4% | 91.2% |
  | Bridge comparison | 43.2% | 64.8% | 90.4% |
  | Compositional | 8.0% | 28.0% | 41.6% |
  | Inference | 1.6% | 11.2% | 44.0% |

  The pattern is the same as on the local GPU.
- **Consequence.** E7's pipeline arms should run on the V100 and use these as their controls. E7's pre-set goal, beating the frozen 0.8B by at least 10 points, then means **at least 54.6%** (V100 0.8B reasoning first, 44.6%, plus 10). The frozen 4B's 66.8% is the stretch bar. Section 11.27's platform caveat is resolved.

#### E4 B4 over B3's formal answers

B4 is the CGRiC-style post-hoc gate. It splits a whole-question answer's reasoning into claims, links them, and has both U2 solver seeds score each claim against the evidence. Its first run used B3's answers on the four formal tasks. B3 is fine-tuned to answer directly and writes only about 5 output tokens. As a result, **every claim graph has a single node, the final answer**, and B4 here reduces to the U2 seeds cross-scoring B3's answer.

Assessment half of the same group-disjoint split as Section 11.27:

| Task | B3 accuracy | B3's answer probability: AURC / AUROC | B4 gate: AURC / AUROC | First version's two-seed cross-score on its own answers: AURC / AUROC (Section 11.27) |
|---|---|---|---|---|
| MathGAP | 26.0% | 0.749 / 0.63 | 0.815 / 0.51 | 0.219 / 0.86 |
| CLUTRR | 63.3% | 0.254 / 0.70 | 0.317 / 0.58 | 0.089 / 0.96 |
| ProofWriter | 89.2% | 0.028 / 0.84 | 0.070 / 0.64 | 0.0125 / 0.67\* |
| MedCalc | 15.7% | 0.781 / 0.50 | 0.858 / 0.41 | 0.077 / 0.88 |

\*Depressed by the unscored "Unknown" block (Section 11.25).

- **On these answers the gate is worse than B3's own probability, on every task.** AUROC falls by 0.09 to 0.20 on each task, and on MedCalc drops below chance.
- **A likely reason the same signal works for the pipeline:** the U2 solvers were trained to score single steps, and judging whether a whole-question answer follows from the full evidence is outside that training. The same seeds rank the first version's own answers at AUROC 0.86–0.96 on MathGAP, CLUTRR and MedCalc (counting refused items as score 0; among answered items 0.82, 0.62 and 0.86). So the signal works when the answer is built step by step, and fails when it is attached afterwards.
- **What this does and does not settle.** B4's planned comparison is over reasoning text with real intermediate claims: the frozen 4B (B2), which is still queued, and B3 on MuSiQue. This run shows only that a post-hoc gate cannot rescue direct answers that carry no reasoning. It is not yet the risk–coverage comparison "at matched base accuracy" in FUTURE_EXPERIMENTS E4. B3's accuracy is far below the first version's on three tasks, so the two cannot be matched there.

Sources:
- `runs/local/results-review-20261204/v100/`:
  - `e4-frozen-08b-{direct,cot}-3/out/`;
  - `e7-frozen-dev-1/out/{0.8b-direct,0.8b-cot,4b-cot}/`;
  - `e4-b4-b3-formal-1/out/{quantity,kinship,rules,calculator}/`;
- the 512-token runs `runs/v100/e4-frozen-08b-{direct,cot}-2/out/`;
- the local E7 run `runs/local/mac-dev-20261203/e7-metal/out/`;
- First version, `runs/v100/u1-v100-eval-1/out/hybrid`;
- `experiments/10-unified/results/e4_e7_review_readout.json`, from `experiments/10-unified/analysis/e4_e7_review_readout.py`.

### 11.31 The frozen 4B at 2,048 tokens, B5 reread, and abstention at matched coverage (December 4, 2026; development only)

These results come from three sources:
- the frozen 4B finished on the V100 cluster (shards 0–2 at 5:53 pm, 3–5 at about 6:40 pm) and was fetched at 6:34 and 6:44 pm;
- B5 was reread against the first version's recorded answer paths;
- a teammate's replay of the saved outputs compared abstention rules at matched coverage.

Every number was recomputed here from per-item outputs:
- my merge of the six 4B shards is byte-identical to the teammate's merged copy in `runs/local/results-review-20261204/e4-frozen-4b-merged/`;
- the matched-coverage numbers match `b5-vs-u2-matched-coverage.json` in that folder to the stated precision.

#### E4 B2: the frozen 4B, reasoning first, 2,048 output tokens

These are the same five V100 panels as the first version's comparison run (`u1-v100-eval-1`). Intervals are paired bootstraps over groups.

| Task (items) | Frozen 4B | Cut off at 2,048 | First version | First version − 4B (95% CI) |
|---|---|---|---|---|
| MathGAP (960) | 25.9% | 647 (67%) | 54.8% | +28.9 (+25.3 to +32.6) |
| CLUTRR (900) | 30.8% | 374 (42%) | 67.3% | +36.6 (+32.7 to +40.2) |
| ProofWriter (4,004) | 70.9% | 214 (5%) | 96.6% | +25.7 (+23.8 to +27.6) |
| MedCalc (548) | 60.6% | 39 (7%) | 71.4% | +10.8 (+5.8 to +15.9) |
| MuSiQue (500) | 53.2% (F1 62.9%) | 63 (13%) | 34.6% | −18.6 (−23.4 to −14.0) |

- **First version beats the frozen 4B on all four formal tasks**, by 10.8 to 36.6 points. On MathGAP and CLUTRR the 4B is still cut off while reasoning on 67% and 42% of items, so those two numbers are lower bounds. ProofWriter and MedCalc are barely capped, so there the gap is real.
- **On MuSiQue the 4B gains 7.2 points from the longer limit**, compared with the earlier 512-token run (`u1-baselines-c-1`, which hit the limit on 140 of 500 questions):

  | Questions | 512 tokens | 2,048 tokens | Gain (95% CI) | Gained / lost |
  |---|---|---|---|---|
  | All 500 | 46.0% | 53.2% | +7.2 (+5.0 to +9.6) | 36 / 0 |
  | E1 fit half (250) | 43.2% | 51.2% | +8.0 (+4.8 to +11.6) | 20 / 0 |
  | E1 assessment half (250) | 48.8% | 55.2% | +6.4 (+3.6 to +9.6) | 16 / 0 |

  Both rows are reported with their budget. The best E1 decomposer so far (seed 2, 44.0% on the assessment half) is 4.8 points below the 4B at 512 tokens and 11.2 points below it at 2,048. E1's pre-set bar was the 512-token run (48.8%); whether it moves to the 2,048-token number is a decision still to be made (FUTURE_EXPERIMENTS E1).
- **Cost:**
  - 30.2 GPU-hours across six V100 shards, with the longest shard taking 5.5 h;
  - peak memory 23.5 GiB;
  - output tokens per item: 1,838 on MathGAP, 1,157 on CLUTRR, 680 on ProofWriter, 666 on MedCalc and 585 on MuSiQue.
- **Next:** B4's post-hoc gate over these reasoning texts (`e4-b4-b2-1`) started after the second half finished.

#### B5 reread: the learned fallback is rarely what separates it from the first version

Section 11.29 credited the first version's lead over B5 to items "the code could not finish, where the first version's step solver answered". The first version's outputs record, for every element, whether code or a learned step produced it and whether it lies on the answer path. Read that way, most of the lead is something else:

| Task | Only the first version right | Learned step on the first version's answer path | First version's answer path all code | B5's failure on those items |
|---|---|---|---|---|
| MathGAP | 0 | – | – | – |
| CLUTRR | 19 | 1 | 18 | 13 unsolved, 5 answered wrong, 1 parse failure (the learned one) |
| ProofWriter | 121 | 0 | 121 | 121 parse failures |
| MedCalc | 4 | 4 | 0 | 4 parse failures |

- **ProofWriter.** In all 121 items, a translated line failed to parse in both pipelines, but in the first version that line is off the answer path, so the first version's code answered without it. B5 rejects the whole translation when any line still fails after its retry.
- **CLUTRR.** The 13 chains B5's solver left unsolved were closed by the first version's code (every step on the first version's path is code). The difference lies in how the two build the graph from the same translations, not in the fallback.
- **So the B5 − first version comparison does not isolate the learned fallback.** It also changes how malformed translations are handled. The fallback decides at most 5 of 6,412 formal items. Most of B5's shortfall comes from its whole-translation rejection rule. A B5 variant that drops only unneeded malformed lines would isolate the fallback.

#### Abstention at matched coverage: B5's own failures against U2's scores

B5 abstains whenever its code fails. This is a selective rule of its own, so it should be compared with U2's rankings at equal coverage. Each system answers the top-scoring share of the assessment half (same 60/40 group split as Section 11.27), and the table gives the error on what it answers. The scores compared are:
- B5's and U2's own score: the weakest translated line's own probability;
- U2's two-seed cross-score.

"–" means the score cannot reach that coverage.

| Task (assessment items) | Coverage | B5 own | U2 own | U2 cross |
|---|---|---|---|---|
| MathGAP (384) | 20% | 5.2% | 5.2% | 11.7% |
| | 50% | 15.6% | 15.6% | 17.7% |
| | 70% | 31.2% | 31.2% | 31.6% |
| CLUTRR (360) | 20% | 1.4% | 2.8% | 2.8% |
| | 50% | 6.1% | 5.6% | 4.4% |
| | 70% | 9.9% | 5.6% | 5.6% |
| ProofWriter (1,612) | 20% | 4.7% | 0.0% | 0.0% |
| | 50% | 3.6% | – | – |
| MedCalc (219) | 50% | 1.8% | 1.8% | 1.8% |
| | 70% | 12.4% | 12.4% | 11.8% |

Maximum coverage and AURC:

| Task | Maximum coverage: B5 | Maximum coverage: U2 | AURC: B5 own | AURC: U2 own | AURC: U2 cross |
|---|---|---|---|---|---|
| MathGAP | 96.6% | 90.6% | 0.200 | 0.198 | 0.219 |
| CLUTRR | 72.2% | 70.0% | 0.095 | 0.091 | 0.089 |
| ProofWriter | 94.0% | 44.2% | 0.031 | 0.013 | 0.013 |
| MedCalc | 95.9% | 95.9% | 0.078 | 0.078 | 0.077 |

- **The reliability edge is narrower than the accuracy tables suggest.** U2 is clearly ahead on CLUTRR at 70% coverage (5.6% against 9.9%), and on ProofWriter at low coverage (0.0% against 4.7% at 20%), but there its scores stop at 44.2%. That point is U2's whole scored set (it scores 70.0% of questions), so both U2 scores coincide there. The gain is in which questions U2 answers, not in how it ranks them.
- **On MathGAP the cross-score is worse than the own score at 20–50% coverage** (11.7% against 5.2% at 20%), and its AURC is higher (0.219 against 0.198). B5 and the first version give identical MathGAP answers, and the two own scores rank them almost the same. On MedCalc all three are within about 1 point.
- **ProofWriter's U2 scores reach only 44.2% coverage**, because the 849 code-produced "Unknown" answers on the assessment half carry no score (Section 11.25). B5's own score covers 94.0%.
- **Status:** descriptive, development only, no intervals. The planned test compares own scoring, cross-scoring and formal abstention on the final 0.8B pipeline, with intervals (FUTURE_EXPERIMENTS E3/E4).

Sources:
- `runs/v100/e4-frozen-4b-cot-{3a,3b}/` (fetched by the follow-up watcher), merged to `runs/v100/e4-frozen-4b-cot-merged/` with `e4_frozen_dev.py merge`;
- the 512-token 4B, `runs/v100/u1-baselines-c-1/out/cot-4b`;
- E1's halves, `runs/local/future-e1/manifest.json`;
- U2, `runs/v100/u2-v100-eval-1/out/full`;
- `experiments/10-unified/results/e4_frozen_4b_readout.json`, from `experiments/10-unified/analysis/e4_frozen_4b_readout.py`;
- the route breakdown, the `only_u1_right_by_u1_route` field of `experiments/10-unified/results/e4_b5_readout.json`;
- the teammate's replay, `runs/local/results-review-20261204/b5-vs-u2-matched-coverage.json`.

### 11.32 Final version's second seed: the wording fix repeats, and so does the MuSiQue drop (December 4, 2026; development only)

`e2-polarity-s2-1` is the final version's recipe with seed 2 and nothing else changed (A6000 GPU 0, about 8:35 am to 10:26 pm December 4; fetched and verified 10:30 pm). Selection picked the final weights again (macro accuracy 77.8%; checkpoint 7,500 77.7%). It was scored on the same A6000 panels as seed 17 (byte-identical), with the rank-32 version seed 17 and the first version as baselines.

Held-out wording, sentence accuracy:

| Wording | Clauses | Seed 17 | Seed 2 | Rank-32 version (seed 17) |
|---|---|---|---|---|
| "would need N more to match" | 1,082 | 99.8% | **99.8%** | 7.2% |
| "It would take N more for X to reach Y" (held out) | 428 | 99.5% | **98.4%** | 1.2% |
| "X must collect N more before catching up with Y" (held out) | 394 | 98.2% | **98.7%** | 5.8% |
| "Only with N extra would X tie with Y" (held out) | 397 | 97.5% | **95.0%** | 2.3% |
| "lacks" | 1,129 | 97.3% | 91.6% | 93.7% |
| pronoun sentences | 1,006 | 96.2% | 93.7% | 88.4% |

Whole tasks (paired with the same questions; 95% group-bootstrap intervals):

| Task | Seed 17 | Seed 2 | Rank-32 version | First version | Seed 2 − rank-32 version | Mean of both seeds − rank-32 version |
|---|---|---|---|---|---|---|
| MathGAP | 94.6% | 88.8% | 46.2% | 55.0% | +42.5 (+39.8 to +45.1) | +45.4 (+43.0 to +47.8) |
| CLUTRR | 84.6% | 86.0% | 83.2% | 67.6% | +2.8 (+0.7 to +5.0) | +2.1 (+0.3 to +3.8) |
| ProofWriter | 97.5% | 99.0% | 97.9% | 96.2% | +1.1 (+0.4 to +1.9) | +0.4 (−0.2 to +0.9) |
| MedCalc | 79.9% | 78.6% | 80.3% | 70.8% | −1.6 (−4.4 to +1.1) | −1.0 (−3.2 to +1.3) |
| MuSiQue | 37.0% | 36.4% | 39.2% | 34.6% | **−2.8** (−5.8 to 0.0) | **−2.5** (−5.0 to −0.3) |

- **The polarity fix repeats.** "To match" is 99.8% for both seeds, and each held-out frame is 95.0% or more, against 1–6% for the rank-32 version. This part of the final version's bar is met by both seeds.
- **The MuSiQue drop repeats too.** Seed 2 is 2.8 points below the rank-32 version (21 against 35 discordant questions), past the 2-point limit. Averaged over both seeds the drop is 2.5 points, and that interval now excludes zero. Both seeds are still 1.8–2.4 points above the first version on MuSiQue. The comparison is with the rank-32 version's seed 17 only; the rank-32 version's seed 2 (`e2-capacity-s2-1`, running since 10:30 pm) will show how much of the gap is the rank-32 version's own seed variation.
- **By the rule set on December 4 at 1:38 am, the final version's recipe needs a MuSiQue-preserving change or falls back to E2-c.** This is the case the rule anticipated ("if seed 2 repeats the MuSiQue drop beyond 2 points"). No change has been launched. **Decision (user, 11:30 pm):** wait for the rank-32 version's seed 2 (about 11:30 am December 5) before choosing between a MuSiQue-preserving change and E2-c.
- **Seed 2's MathGAP is 5.8 points lower than seed 17's (−7.4 to −4.2), and the loss is not polarity.** No seed-2 passage fails on "to match" on F1, and 2 of 320 do on F2, as for seed 17. The losses are other wordings and graph shape: "lacks" 91.6% (seed 17 97.3%, the rank-32 version 93.7%), pronouns 93.7%, and 42 F2 graph errors (seed 17 31). Seed 2's checkpoint 5,000 read F1 at 99.4% and "lacks" at 96.0%; the final weights fell to 93.4% and 91.6%, but were chosen because the macro average across all five tasks was 0.08 points higher. MathGAP is still 5.2 points above the task-specific translator (+2.6 to +7.7).
- **Seed 2 also beats B3 on all four formal tasks** (same A6000 scoring as Section 11.28): MathGAP +61.7 (+57.0 to +66.4), CLUTRR +23.0 (+19.4 to +26.8), ProofWriter +9.9 (+8.2 to +11.6), MedCalc +63.0 (+58.6 to +67.0).
- **The two seeds agree on 87–98% of questions per task**, so the final version now has the peer seed E10's two-seed cross-scoring needs, if its recipe is kept.

Sources: `runs/a6000/e2-polarity-s2-1/out/` (`comparison.json`, `wording_audit.json`, `selected.json`); `experiments/10-unified/results/e2d_two_seed_readout.json` (from `experiments/10-unified/analysis/e2d_two_seed_readout.py`, which also pairs both seeds with B3's A6000 outputs in `runs/a6000/e4-b3-eval-a6000-1`).

### 11.33 Rank-32 version's second seed: the MuSiQue "drop" is mostly seed variation; B3-CoT interim (December 5, 2026; development only)

`e2-capacity-s2-1` is the rank-32 version's recipe with seed 2 (A6000 GPU 0, about 10:30 pm December 4 to about 9:30 am December 5; fetched and verified 9:39 am). Selection picked the final weights (macro 71.7%). It was scored on the same A6000 panels as both final version seeds and the rank-32 version seed 17 (byte-identical).

| Task | Rank-32 version s17 | Rank-32 version s2 | Final version s17 | Final version s2 | First version | Final version s2 − rank-32 version s2 | Rank-32 version s2 − rank-32 version s17 | Mean of the final version − mean of the rank-32 version |
|---|---|---|---|---|---|---|---|---|
| MathGAP | 46.2% | 56.2% | 94.6% | 88.8% | 55.0% | +32.5 (+29.6 to +35.3) | +10.0 (+8.1 to +12.1) | +40.4 (+37.9 to +42.7) |
| CLUTRR | 83.2% | 86.3% | 84.6% | 86.0% | 67.6% | −0.3 (−2.3 to +1.7) | +3.1 (+0.9 to +5.4) | +0.5 (−0.9 to +1.9) |
| ProofWriter | 97.9% | 97.9% | 97.5% | 99.0% | 96.2% | +1.1 (+0.4 to +2.0) | 0.0 (−0.9 to +0.9) | +0.4 (−0.1 to +0.9) |
| MedCalc | 80.3% | 82.1% | 79.9% | 78.6% | 70.8% | **−3.5** (−6.0 to −1.1) | +1.8 (−0.7 to +4.6) | −1.9 (−3.6 to −0.3) |
| MuSiQue | 39.2% | 36.0% | 37.0% | 36.4% | 34.6% | +0.4 (−2.2 to +2.8) | **−3.2** (−6.2 to −0.2) | −0.9 (−2.7 to +0.8) |

- **The MuSiQue drop was mostly the rank-32 version's seed 17 scoring high.** The rank-32 version's two seeds differ by 3.2 points on MuSiQue; seed for seed, the final version seed 2 is 0.4 points *above* rank-32 version seed 2, and over both seeds the final version is 0.9 points below (−2.7 to +0.8).
- **MedCalc now shows a small cost.** Seed for seed, the final version seed 2 is 3.5 points below the rank-32 version seed 2, past the 2-point limit; over both seeds the gap is 1.9 points (−3.6 to −0.3), inside the limit but with an interval that excludes zero.
- **Reading the pre-set rule.** It was written for one seed of each ("no other task more than 2 points below the rank-32 version"). Each final version seed misses it against its matching the rank-32 version seed on one task (seed 17 on MuSiQue, −2.2; seed 2 on MedCalc, −3.5), different tasks each time and within the rank-32 version's own seed-to-seed spread (up to 3.2 points). Averaged over two seeds each, every other task is within 2 points. **Decision (user, about 9:55 am December 5): the two-seed reading applies,** so the final version passes and is the recipe for E10 with seeds 17 and 2 as peers; E2-c is not run. The reading was chosen after both seeds were seen, and is reported as such.
- **Rank-32 version's own gains replicate.** Against the first version, the rank-32 version seed 2 gains 18.7 points on CLUTRR (seed 17: 15.7) and 11.3 on MedCalc (9.5); on MuSiQue only 1.4 (4.6).
- **Rank-32 version seed 2 still fails the held-out wording.** "To match" is read correctly 37.5% of the time (seed 17: 7.2%), and F1 is 41.6%. Its MathGAP is 10 points higher than seed 17's, but the final version stays 32.5 points above it seed for seed, so the counterexamples' effect does not depend on the seed.

#### B3-CoT interim: the A6000 replica (three of four tasks)

The A6000 run (`e4-b3cot-a6000-1`, GPU 1, 11:38 pm December 4) trained and scored CLUTRR, MedCalc and ProofWriter, and was stopped at 9:39 am while scoring MathGAP (640 of 960 done) because it had run past the 7 am window for GPU 1 (the Mac slept, which paused the 6:55 am stop). Its adapters are A6000-trained, so the matched V100 runs decide. A6000 panels:

| Task | B3-CoT | B3 (direct) | First version | First version − B3-CoT | B3 − B3-CoT | Cut off | Output tokens per item |
|---|---|---|---|---|---|---|---|
| CLUTRR | 56.2% | 63.0% | 67.6% | +11.3 (+7.2 to +15.4) | +6.8 (+3.1 to +10.7) | 32 | 148 |
| MedCalc | 22.3% | 15.7% | 70.8% | +48.5 (+43.8 to +53.1) | −6.6 (−10.6 to −2.6) | 111 (at 3,645) | 1,037 |
| ProofWriter | 86.5% | 89.1% | 96.2% | +9.6 (+7.6 to +11.7) | +2.6 (+1.4 to +3.9) | 6 | 48 |

- **Training the 0.8B to reason in text does not close the gap.** The first version leads on all three tasks by 9.6 to 48.5 points. Reasoning text is worse than direct answers on CLUTRR and ProofWriter and better on MedCalc, where 111 answers were still reasoning at the limit.

#### B3-CoT, the matched V100 result (all four tasks)

All 17 V100 runs finished overnight (training 12:41–3:44 am, with MathGAP's two segments 51 and 49 minutes; evaluation shards through 9:39 am) and were fetched at about 9:56 am, when the cluster login was renewed. Shards were merged with `e4_whole_sft.py merge`. Same V100 panels as the first version and B3:

| Task | B3-CoT | B3 (direct) | First version | First version − B3-CoT | B3-CoT − B3 | Cut off (limit) | Output tokens per item | Answer AUROC, B3-CoT / B3 |
|---|---|---|---|---|---|---|---|---|
| MathGAP | 4.3% | 26.0% | 54.8% | +50.5 (+48.1 to +53.0) | −21.8 (−26.4 to −17.3) | 268 (4,096) | 1,663 | 0.49 / 0.63 |
| CLUTRR | 56.3% | 63.3% | 67.3% | +11.0 (+7.0 to +15.1) | −7.0 (−10.8 to −3.2) | 14 (2,048) | 106 | 0.60 / 0.70 |
| ProofWriter | 86.7% | 89.2% | 96.6% | +9.8 (+7.8 to +11.8) | −2.5 (−3.8 to −1.2) | 7 (2,048) | 49 | 0.44 / 0.82 |
| MedCalc | 21.9% | 15.7% | 71.4% | +49.5 (+44.9 to +53.8) | +6.2 (+2.0 to +10.0) | 115 (3,645) | 1,052 | 0.70 / 0.56 |

- **The structure beats a 0.8B trained to reason, on every formal task.** By the rule fixed before the run, every first version − B3-CoT interval lies above zero, so the paper may say the structure beats reasoning-trained fine-tuning on all four tasks (development data, one seed).
- **Reasoning text does not help this model.** It is worse than direct answers on MathGAP, CLUTRR and ProofWriter and better only on MedCalc, where the gold explanations walk through the formula. ~~Its answer probability also ranks its answers worse than B3's on three tasks.~~ *Corrected December 5, 8:35 pm (Section 11.37):* that AUROC scored only the last line, "Answer: X". Scored on its whole output, B3-CoT's AUROC is 0.83, 0.79, 0.80 and 0.77 (MathGAP, CLUTRR, ProofWriter, MedCalc), above B3's on three tasks; the pipeline's lower AURC on every task (Section 11.37) comes mostly from its accuracy.
- **MathGAP: the reasoning has the right form but follows the wrong chains.** Accuracy is 6–14% at 8 updates and 0–2.3% at 16 and 32. 166 of the 268 cut-off answers are repeating loops (tail compression ratio below 0.15), typically restarting the search for a person after reaching an impossible value.
- **The A6000 replica agrees within 0.4 points** on CLUTRR (56.2%), MedCalc (22.3%) and ProofWriter (86.5%).

Sources: `runs/a6000/e2-capacity-s2-1/out/` (`comparison.json`, `wording_audit.json`, `selected.json`); `experiments/10-unified/results/e2_same_seed_readout.json` (from `experiments/10-unified/analysis/e2_same_seed_readout.py`); B3-CoT: `runs/v100/e4-b3cot-merged/{task}` (merged from `runs/v100/e4-b3cot-{task}-eval-{1,2,3}`), `experiments/10-unified/results/e4_b3cot_readout.json` (from `experiments/10-unified/analysis/e4_b3cot_readout.py`); A6000 replica outputs copied from the server before its fetch.

### 11.34 E1's revised evaluation: no MuSiQue lever closes the gap to the frozen 4B (December 5, 2026; development only)

`e1-cross-dev-2` (V100 cluster, 6:31–8:34 am December 5; fetched 10:03 am) ran the revised E1 evaluation fixed on December 3: choose the reader, then the decomposer, on the 250-question fit half; compare greedy, two-candidate cross-scored and sampled hop selection with the chosen pair; read out once on the 250-question assessment half against the first version and the frozen 4B (512 output tokens, run in the same job: 48.8%, as before).

**Choices on the fit half.** Reader: seed 17's midpoint (40.0%; seed 2 36.4%), with seed 2 as its peer. Decomposer: first version's own (40.0%), ahead of E1-b seed 2 (39.6%), the rank-32 version (36.4%) and E1-b seed 17 (34.4%); E1-b seed 2 is its peer. Selection arm: greedy. Two-candidate selection repaired 6 hops and damaged 8 on the fit half, failing the 2:1 rule; the sampled arm therefore had no threshold and did not run.

**Assessment half** (250 questions, exact match, paired 95% intervals):

| Arm | Accuracy | − frozen 4B (512 tokens) | − first version |
|---|---|---|---|
| Greedy (primary) | 41.6% (35.6–47.6) | −7.2 (−14.4 to −0.8) | −0.4 (−4.8 to +4.4) |
| Two-candidate (not adopted) | 42.8% | −6.0 (−13.2 to +0.4) | +0.8 (−3.6 to +5.2) |
| First version | 42.0% | | |
| Frozen 4B, 512 tokens | 48.8% | | |
| Frozen 4B, 2,048 tokens (Section 11.31) | 55.2% | | |

- **E1 fails its pre-set rule.** Success needed more than 48.8% with the interval above zero; partial, 44.8–48.8%. The chosen pipeline is 7.2 points below the 4B at 512 tokens, and 13.6 below it at 2,048 tokens. The 8,192-token 4B result, which the user made E1's bar, is still running and can only widen the gap. *(December 6, Section 11.41: at 8,192 tokens the 4B scores 59.6% on the assessment half, 18.0 points above the pipeline, −25.2 to −11.2.)*
- **None of the three levers helps.** The larger readers (selected December 4), the retrained decomposers and cross-scored hop selection all leave the pipeline level with the first version (−0.4 points, −4.8 to +4.4).
- **Two-candidate selection repaired 7 hops and damaged 2 on the assessment half**, the reverse of the fit half (6 and 8). Too few hops change for either half to be read on its own; the rule fixed on the fit half stands.
- **Candidate recall:** the right hop answer is among the candidates for 81.5% of assessment hops, against 74.5% for greedy alone, so better selection could recover at most about 7 points of hops.
- **Abstention on MuSiQue does not help here either.** In this run the cross-score ranks worse than the final step's probability (AURC 0.383 against 0.349), and E1's success criterion also asked for the reverse. `evaluate_e1.py` computed only "final" and "cross"; every other score is recomputed below from the saved outputs.

#### E1 verification on CPU: every score, and pointing (December 5, about 11 am)

`experiments/10-unified/analysis/e1_verification_readout.py` recomputes, from the fetched outputs, "own", "combined" (weakest decomposition line × weakest hop, as in U2), and the cross and own minima over the reading hops only ("step") or the decomposition lines only ("translation"), with paired group-bootstrap intervals against "final" and pointing. Paths are short: 1.0 decomposition line and 2.4 reading hops per answer.

AURC on the assessment half, chosen (greedy) arm, 250 questions (lower is better):

| Score | AURC | − final (95% CI) | Answer AUROC |
|---|---|---|---|
| Final (last hop's own probability) | **0.349** | | 0.81 |
| Own, hops only | 0.357 | +0.008 (−0.035 to +0.054) | 0.80 |
| Combined | 0.372 | +0.023 (−0.029 to +0.076) | 0.78 |
| Cross, hops only | 0.378 | +0.030 (−0.022 to +0.081) | 0.77 |
| Cross (lines and hops) | 0.383 | +0.035 (−0.020 to +0.092) | 0.77 |
| Own (lines and hops) | 0.396 | +0.048 (−0.009 to +0.105) | 0.78 |
| Cross, decomposition line only | 0.449 | +0.100 (+0.035 to +0.164) | 0.67 |

- **No score fixes the gap; none beats "final" in this run.** Every interval but the decomposition-only ones includes zero, so the earlier "cross is worse" is not significant either. The two-candidate and the first version arms show the same pattern.
- **Why this run differs from U2.** On U2's MuSiQue half (200 questions), hops-only cross was the best score (0.408 against final's 0.454, combined 0.437). Here the final step's own probability is much stronger (AUROC 0.81), with the larger seed-17 reader: the bar moved, not the scores.
- **The decomposition line's score is the weak part:** alone it ranks worst (0.449), so including it in the minimum hurts.

Pointing (only 41 of the 146 wrong answers have a path element labelled wrong; the rest are wrong without an attributable element):

| Score, chosen arm | Pointing | Chance | Difference (95% CI) | n |
|---|---|---|---|---|
| Cross or combined, any path element (the pre-defined metric) | 68.0% | 63.3% | +4.7 (−9.3 to +19.3) | 25 |
| Own, any path element | 56.5% | 64.5% | −8.0 (−20.3 to +5.1) | 23 |
| Cross, hops only (chance over labelled hops) | 93.3% | 77.2% | +16.1 (+6.1 to +26.1) | 30 |
| Own, hops only | 89.3% | 79.2% | +10.1 (−1.8 to +21.4) | 28 |
| U2's MuSiQue half, cross, hops only | 85.7% | 88.1% | −2.4 (−11.9 to +7.1) | 21 |

- **Criterion 1 is not met on MuSiQue in development data.** With the pre-defined metric the weakest element points at a wrong one 68% of the time against 63% by chance (interval includes zero). Restricted to reading hops, the cross-score is above chance in this run (+16 points) but not on U2's half (−2), so even that post-hoc variant does not hold up across runs. n is 21–30 wrong answers.
- **Chance is high on MuSiQue** (63–88%) because a wrong first hop usually makes the later hops wrong too, so a random path element is often wrong. A root-cause definition (the earliest wrong hop) would separate scores better, but it is not the metric fixed in advance.
- **Consequence:** the paper's Main and Fallback A versions both need criterion 1 on a non-formal task. MuSiQue does not show it in development data; E7 (2WikiMultiHopQA) and E10 remain. If neither shows it, the pre-set consequence is Fallback B (formal tasks only).
- **Consequence (pre-set):** the non-formal claim becomes "a constructive graph lifts a 0.8B by 14–18 points over its frozen self on MuSiQue", and the paper follows Fallback A of `PAPER_OUTLINE.md`: MuSiQue is reported as an accuracy gap to the 4B, with localization and selective answering shown on it anyway.

Sources: `runs/v100/e1-cross-dev-2/out/` (`comparison.json`, `choose/choice.json`, `arms/assessment-recall.json`).

#### E4 B4 over the frozen 4B: the post-hoc claim gate ranks near chance

`e4-b4-b2-1` (V100, 12:25–1:34 am December 5) extracted a claim graph from each frozen-4B reasoning text (2,048 output tokens; 7–9 claims per answer), scored every claim with the same two 0.8B adapters, and ranked answers by the weakest claim (the CGRiC-style gate). Assessment half of U2's split; answer AUROC (higher is better):

| Task | 4B accuracy | 4B's own answer probability | B4 claim gate | Pipeline (U2) own / cross, same questions |
|---|---|---|---|---|
| MathGAP | 25.9% | 0.55 | 0.48 | 0.86 / 0.82 |
| CLUTRR | 30.8% | 0.58 | 0.52 | 0.63 / 0.62 |
| ProofWriter | 70.9% | 0.61 | 0.57 | 0.91 / 0.92 |
| MedCalc | 60.6% | 0.59 | 0.58 | 0.86 / 0.86 |
| MuSiQue | 53.2% | 0.65 | 0.54 | 0.76 / 0.77 |

- **Scoring claims extracted after the fact does not work with 0.8B scorers.** The gate is near chance (0.48–0.58) and below the 4B's own answer probability on every task (the column above scores the 4B's last line; scored on its whole output the 4B's AUROC is 0.68, 0.59, 0.63, 0.72 and 0.62, so the gate stays below it everywhere; Section 11.37) (AURC also equal or worse: for example MuSiQue 0.382 against 0.299).
- **The pipeline's scores rank its own answers far better** (0.62–0.92), but on different answers and different accuracy levels, so this is not a matched-accuracy comparison; the AUROCs are the fair part.
- **Caveat:** the 4B texts are the 2,048-token ones, cut off on 67% of MathGAP and 42% of CLUTRR items (unanswered, unscored). The 8,192-token rerun will give longer, finished reasoning; B4 over those texts would be the cleaner test. *(December 6: the 8,192-token texts are in, Section 11.41; B4 over them has not been run.)*

Sources: `runs/v100/e4-b4-b2-1/out/{task}`; `experiments/10-unified/results/e4_b4_4b_readout.json` (from `experiments/10-unified/analysis/e4_b4_4b_readout.py`).

### 11.35 Earliest low-confidence element against weakest element, as an error pointer (December 5, 2026; development only, CPU)

Question (user, December 5): every node of the graph has a value and a confidence score, so could the earliest low-confidence node find the root error, to fix it right after that step or later? Stage 1 tests the pointing half on the saved outputs, with no new runs (`experiments/10-unified/analysis/earliest_error_pointing.py`).

**Rules**, applied to wrong answers with path elements in production order (translated lines by sentence, then steps as executed): *weakest* (the current rule); *first*, the first element whose score falls below τ; *cumulative*, the first element at which the running product of scores falls below τ (both fall back to the weakest element when nothing crosses τ). τ is chosen on the fit half from a fixed grid (0.3–0.999) to maximize root pointing there, and read once on the assessment half. **Targets:** a wrong element (the metric used so far), and a *root* error: wrong, with no labelled-wrong ancestor. On the formal tasks every wrong translated line is a root; on MuSiQue a hop that read a wrong bridge from an earlier hop is wrong but not a root. Intervals resample problem groups 5,000 times.

Root pointing on the assessment half (U2's split; E1's halves for E1), chance in brackets:

| Task (answers with a labelled pointer) | Weakest, own | Weakest, cross | First below τ, cross | Cumulative below τ, cross |
|---|---|---|---|---|
| MathGAP (146–148) | **58.2%** (5.8) | 42.5% (5.8) | 52.0% (5.9); +9.5 vs weakest cross, +1.8 to +17.1 | 46.6% |
| CLUTRR (15–19) | 86.7% (21.9) | **93.3%** (21.9) | 89.5% | 93.3% |
| ProofWriter (16) | 100% (10.4) | 100% (10.4) | 100% | 100% |
| MedCalc (54–61) | 61.1% (33.7) | 70.4% (33.7) | 71.2% | 63.3% |
| MuSiQue, U2 (17–18) | 72.2% (70.4) | 70.6% (65.7) | 70.6% | 72.2% (67.6) |
| MuSiQue, E1 greedy (22–25) | 52.2% (56.9) | 60.0% (56.3) | 60.0% | 63.6% (52.7); −6.7 to +29.8 vs chance |

- **The earliest low-confidence element does not find errors better than the weakest one.** On every task, "first" and "cumulative" are within the interval of "weakest" (often identical, since τ falls to the bottom of the grid). The one gain, MathGAP with the cross-score (+9.5 points), only recovers part of what the cross-score loses against the own score there: the own score's weakest element is still the best MathGAP pointer (58.2%).
- **MuSiQue stays at chance under the root-cause definition too.** Removing inherited hop errors lowers chance only to 53–70%, because paths are short (one decomposition line and 2.4 hops), so a labelled element named at random is often the root. No rule is above chance in either run, and n is 17–25 answers.
- **Why per-element detection is good but pointing is not, on MuSiQue.** Across all reads, the cross-score separates wrong from right hops well (AUROC 0.845, Figure 3's data), but within one wrong answer most hops are wrong, so naming one at random is already right most of the time. Also, decomposition lines carry labels only when they match gold exactly, so 16–19 of the 35–41 wrong answers point at an unlabelled element.
- **Consequence for the plan.** Stage 2 (online repair at the first flagged node) has no pointing gain to build on. The case for fixing early must rest on accuracy alone, which a targeted resampling cascade showed on CLUTRR (pre-registered HR3) and E1's two-candidate hop selection did not (6 repairs, 8 damages on the fit half). E7 keeps the pre-defined pointing metric; the root-cause variant adds nothing on these data and is not needed as a second metric.

Sources: `experiments/10-unified/results/earliest_error_pointing.json`; inputs `runs/v100/u2-v100-eval-1/out/full`, `runs/v100/e1-cross-dev-2/out/arms/{fit,assessment}/greedy`.

#### Stop at the first low-confidence step: wrong answers stopped against right answers lost

Question (user): stop as soon as a step's score falls below a threshold and return "over system reasoning capacity" with the partial graph, so that the answers that do come out are reliable; does that drop many right answers? An answer is withheld exactly when the weakest scored element is below τ, so this is the existing gate; stopping early also skips the rest of the work. Scored elements: every translated line in sentence order on the formal tasks (including lines that turn out to be off the answer path, since the graph does not exist yet when a line is scored), the reading hops on MuSiQue. τ is set on the fit half and read on the assessment half (`experiments/10-unified/analysis/early_stop_tradeoff.py`). Own score:

| Task | τ rule (fit half) | Wrong stopped | Right lost | Stops that hit a wrong answer | Kept (coverage) | Error among kept | Work skipped |
|---|---|---|---|---|---|---|---|
| MathGAP | error ≤ 10% | 128 of 146 (88%) | 48 of 202 (24%) | 73% | 172 of 384 (44.8%) | 10.5% (all answered: 42.0%) | 37% of lines |
| MedCalc | error ≤ 10% | 49 of 54 (91%) | 42 of 158 (27%) | 54% | 121 of 219 (55.3%) | 4.1% (25.5%) | 42% of lines |
| MuSiQue, E1 run | balanced | 101 of 144 (70%) | 25 of 104 (24%) | 80% | 122 of 250 (48.8%) | 35.2% (58.1%) | 15% of hops |
| MuSiQue, E1 run | error ≤ 20% | 136 of 144 (94%) | 76 of 104 (73%) | 64% | 36 of 250 (14.4%) | 22.2% | 35% of hops |
| MuSiQue, U2 run | balanced | 96 of 127 (76%) | 21 of 73 (29%) | 82% | 83 of 200 (41.5%) | 37.3% (63.5%) | 19% of hops |

- **On MathGAP and MedCalc the trade is good:** stopping at the first low-confidence translated line removes about 90% of wrong answers for about a quarter of the right ones, leaves an error of 4–11% among the answers given, and skips 37–42% of the remaining translation work. These cutoffs are development-calibrated; Learn-then-Test certifies one only on MedCalc and CLUTRR.
- **On CLUTRR and ProofWriter there is little to stop:** among answered questions only 14 and 45 are wrong, already under every target, so the fit-half cutoffs keep everything (CLUTRR's other errors are questions the pipeline already refuses, with an invalid graph). On ProofWriter a balanced cutoff would fire on low-confidence rule lines off the answer path and lose 1,070 right answers with the own score (310 with cross).
- **On MuSiQue the trade is poor.** Most stops do hit wrong answers (80%), because wrong answers outnumber right ones, but a quarter of the right answers go with them and the error among kept answers is still 35–37%. Getting the error near 20% keeps only 11–14% of questions and loses 73–81% of right answers. No cutoff reaches 10% or 20% on U2's fit half at all.
- **The early stop itself saves work:** 15–19% of hop reads at the balanced cutoffs on MuSiQue, 37–42% of translations on MathGAP and MedCalc at their 10% cutoffs. This is an offline count of skipped elements, not measured time; E6 would measure the time.

### 11.36 E7 on the A6000 and the V100: the trained pipeline is above the frozen 4B on 2WikiMultiHopQA, and so is a reasoning-trained whole-question 0.8B, which also ranks its answers as well; the pipeline's weakest element points above chance (December 5, 2026; development only)

E7 asks whether the non-formal result is specific to MuSiQue (FUTURE_EXPERIMENTS E7; readout rules fixed at launch, 12:30 pm). The matched V100 runs were still queued, so the user had the whole study replicated on A6000 GPU 0 as one run (`e7-a6000-1`, 11:30 am – 2:30 pm): the zero-shot arm, the four trainings (decomposer and hop reader, seeds 17 and 2, 8,000 examples and 1,000 updates each, the first version's configs), the trained arm, and the three frozen controls, all on one GPU type. Comparison hops run in code (`unified.compare_values`) when the decomposition writes them in the trained format. The adapters are A6000-trained, so the V100 runs remain the matched result. Readout: `experiments/10-unified/analysis/e7_readout.py`.

**Accuracy, 500 dev questions (125 of each type), exact match:**

| Arm | All (95% CI) | Comparison | Bridge comparison | Compositional | Inference |
|---|---|---|---|---|---|
| Zero-shot pipeline (first version, MuSiQue-trained) | 23.2% (19.4–27.1) | 12.8 | 11.2 | 48.0 | 20.8 |
| **Trained pipeline** (E7 decomposer and reader) | **78.2%** (74.4–81.8) | 92.8 | **96.0** | **58.4** | **65.6** |
| Frozen 0.8B, direct | 22.2% | 35.2 | 43.2 | 8.0 | 2.4 |
| Frozen 0.8B, reasoning first | 45.2% (40.8–49.6) | 76.0 | 68.0 | 25.6 | 11.2 |
| Frozen 4B, reasoning first (512 tokens) | 66.6% (62.4–70.9) | 92.0 | 91.2 | 41.6 | 41.6 |

- **The accuracy goal is met.** Trained pipeline minus frozen 0.8B reasoning first: +33.0 points (+28.1 to +37.7; 190 questions only the pipeline gets right, 25 only the 0.8B). The goal was at least +10 with the interval above zero.
- **The pipeline is also above the frozen 4B,** the stretch bar: +11.6 points (+7.6 to +15.8; 87 against 29 discordant questions). By type: +0.8 (comparison), +4.8 (bridge comparison), +16.8 (compositional), +24.0 (inference). As the frozen controls predicted (Section 11.27), the room was in the chains: the 4B already solves comparisons, and the pipeline matches it there by reading two values and comparing them in code (249 of the 250 comparison and bridge-comparison answers ran a code comparison).
- **Checks on the lead over the 4B.** No dev question appears in the training data (normalized text). 50 dev questions have a first hop whose wording also appears in training (the official splits share entities); without them the pipeline scores 77.6% and the 4B 66.4%. The 4B was cut off at 512 tokens on 35 of 500 questions; even if every one of those were right, it would reach 73.6%. The A6000 frozen controls agree with the V100 copy within 1.0 point (22.2/45.2/66.6 against 21.2/44.6/66.8).
- **Zero-shot transfer fails** (23.2%, 22.0 points below the frozen 0.8B). The first version's MuSiQue-trained decomposer never writes the comparison format, so comparisons go to the hop reader, which answers with an entity ("South Korea" for a yes/no question). It does reach 48.0% on compositional chains, which look like MuSiQue.
- **Eight trained-arm answers fail in the code comparison** (`unsolved_step`). Five ask "who lived longer", which needs both lifespans while the two-value format carries one date each; two are ties (2006 and 2006; 2016 and 17 June 2016). One was a bug: the subject "Richard Westmacott (The Younger)" contains "younger", so the question read as both earlier and later. `compare_values` now reads the operator with the subjects' names removed (`tests/test_e7_compare.py`). Re-executing the saved comparison steps with the fix changes only that answer, to right (78.4%). The numbers above are as run; the queued V100 runs use the code as launched, and the same rescoring will be reported beside them.

**Ranking answers** (U2's group-disjoint 60/40 split; assessment half, 202 questions):

| Score | AURC | Minus final (95% CI) | Answer AUROC |
|---|---|---|---|
| Final (last learned hop's own probability) | **0.080** | – | 0.815 |
| Combined (weakest decomposition line × weakest hop; primary) | 0.139 | +0.059 (+0.011 to +0.112) | 0.756 |
| Own (weakest element) | 0.141 | +0.061 (+0.014 to +0.116) | 0.742 |
| Cross (weakest element) | 0.143 | +0.063 (+0.013 to +0.119) | 0.745 |
| Hops only, cross | 0.102 | +0.022 (−0.001 to +0.049) | 0.772 |
| Hops only, own | 0.096 | +0.016 (−0.005 to +0.038) | 0.784 |

- **The ranking goal is not met:** "combined" ranks worse than the final hop's probability, by an interval that excludes zero. The scores that include the decomposition line are the worst, as on MuSiQue (Section 11.34); restricted to reading hops they come within the interval of "final", but none beats it. On this task the final hop's probability is a strong signal (AUROC 0.815).

**Pointing (criterion 1), pre-defined metric** (weakest path element under "cross", any labelled element; chance = share of labelled path elements that are wrong; group bootstrap):

| Split | Cross | Own | Hops only, cross |
|---|---|---|---|
| Assessment half (n = 30 of 33 wrong answers) | **63.3% vs 45.1%, +18.2 (+1.1 to +35.6)** | 51.7% vs 43.2% (−8.9 to +26.4) | 90.0% vs 60.8% (+16.7 to +40.8) |
| All 500 (n = 67 of 76) | 70.1% vs 44.1% (+14.7 to +37.8) | 64.2% vs 44.1% (+8.4 to +31.2) | – |

- **Criterion 1 holds on E7 in development** under the pre-set rule (cross, interval of pointing minus chance above zero), narrowly on the assessment half and clearly on all 500. This is the first non-formal task where it does. The difference from MuSiQue is chance itself: a wrong 2WikiMultiHopQA answer has fewer wrong elements (chance 44–45% against 63% on E1's MuSiQue half), so naming the right one carries information. The own score is above chance only on all 500.

**Early stop (secondary; REPORT 11.35's rule, reading hops, assessment half; 199 answered, 45 wrong):** the balanced own-score cutoff stops 36 of 45 wrong answers and loses 57 of 154 right ones (coverage 52.5%, error among kept answers 8.5% against 22.6% unfiltered). The 10%-target cutoff stops 29 wrong for 32 right (coverage 68.3%, error 11.6%). A gate on the final hop's probability does about as well or better (25 wrong for 25 right at its 10% cutoff; 38 for 57 balanced, error 6.7%), in line with the AURC table. The 20% and 30% targets are already met by every answer on the fit half, so they keep everything.

#### Second answering seed (`e7-a6000-seed2-1`, 3:20–3:30 pm, same GPU type and panels)

The seeds swapped: the seed-2 decomposer and reader answer, the seed-17 ones score (cross). It ran with the fixed `compare_values`; seed 17's as-run numbers are kept above (78.4% with the fix).

| | Seed 17 | Seed 2 | Two-seed mean |
|---|---|---|---|
| Accuracy (comparison / bridge comparison / compositional / inference) | 78.2% (92.8 / 96.0 / 58.4 / 65.6) | **78.2%** (94.4 / 96.0 / 61.6 / 60.8) | 78.2% |
| Minus frozen 0.8B reasoning first | +33.0 (+28.1 to +37.7) | +33.0 (+28.1 to +37.9) | +33.0 (+28.2 to +37.7) |
| Minus frozen 4B | +11.6 (+7.6 to +15.8) | +11.6 (+7.5 to +15.7) | **+11.6 (+7.7 to +15.6)** |
| Pointing, cross, assessment half | 63.3% vs 45.1% (+1.1 to +35.6) | 62.5% vs 45.4% (+1.0 to +34.2) | – |
| AURC: final / combined / hops-only cross | 0.080 / 0.139 / 0.102 | 0.092 / 0.142 / 0.103 | – |

- **Both results repeat with the other seed answering.** Seed 2 minus seed 17: 0.0 points (−2.0 to +2.0); by type +1.6, 0.0, +3.2 and −4.8. Criterion 1 holds for both seeds on the assessment half (seed 2's own score too: 62.5% vs 45.4%, +1.0 to +34.2), and both lower bounds sit near +1, so the claim is "above chance", not "well above".
- **Ranking fails for both seeds:** combined minus final +0.050 (+0.006 to +0.100) for seed 2; hops-only cross is within the interval of final (+0.011, −0.009 to +0.032) but not below it.
- **Early stop, seed 2 (secondary):** the 10%-target cross cutoff stops 30 of 48 wrong answers for 25 of 150 right (coverage 70.8%, error among kept 12.6%); the final-hop gate at its 10% cutoff stops 30 for 28 (69.3%, 12.9%).

- **Consequence for the paper.** Criterion 1 is now met on one non-formal task in development (E7, A6000, both answering seeds), so Main and Fallback A are no longer blocked by it; the matched V100 runs and E10 decide whether it holds. MuSiQue's accuracy gap to the 4B is specific to MuSiQue: on 2WikiMultiHopQA, whose comparison hops code can execute and whose chains are templated, the trained pipeline is above the frozen 4B. Criterion 2 (the pipeline's score below the answer's own probability) fails here as on MuSiQue, so the non-formal case for ranking rests on the final hop's probability, not on the weakest element.

**After a teammate review (about 3:40 pm):**

- **Criterion 2 restated before the E10 freeze** (E10_PREREGISTRATION endpoint 3, PAPER_OUTLINE): on the learned multi-hop tasks the final hop's own probability is the ranking and gate score, tested for non-inferiority to self-consistency; weakest-element scores against it are reported two-sided with no directional claim; localization there rests on pointing. Restricting to reading hops would not have saved the original wording (E7 hops-only 0.096–0.121 against final 0.080–0.092; MuSiQue 0.357–0.378 against 0.349). On E7 the early-stop counts do not favour either score consistently (balanced cutoff: final 6.7% against own 8.5% for seed 17, 8.8% against cross 8.7% for seed 2), so AURC decides.
- **Pointing margin on non-formal tasks decided (user, about 3:55 pm):** "above chance", meaning the 95% group-bootstrap interval of pointing minus chance lies entirely above zero, as on development data. The formal tasks keep their 25-point margin. The 25-point margin came from the formal tasks, and E7's development pointing is 17–18 points above chance.
- **E7-B3 launched** (`e7-a6000-seed2-1` done; `e7-b3-a6000-1` running on A6000 GPU 0): the 0.8B fine-tuned on the same 8,000 questions whole, for the pipeline's combined 2,000 updates, answering directly and after the gold hops (`make_e7_whole.py`). It tests how much of the 78.2% is supervised exposure to the templates rather than decomposition and code comparison.
- E7's decomposer and reader are a task-specific pair, not part of the unified translator of Table 1.

#### Matched V100 run (`e7-dec-*`, `e7-read-*`, `e7-zs-*`, `e7-tr-*`; 4:15–6:35 pm, fetched 8:28 pm)

The pre-planned matched result: the four trainings (decomposer 47 and 42 minutes, reader 1 h 45 min and 1 h 44 min), and the zero-shot and trained arms in two evaluation halves each, all on the V100, scored against the V100 frozen controls of `e7-frozen-dev-1` (Section 11.30). The halves were joined with `experiments/10-unified/analysis/e7_v100_merge.py` (same protocol, disjoint, covering the 500 dev questions exactly) and read out with the unchanged `e7_readout.py`. The V100 runs used the code as launched, before the `compare_values` fix.

| | V100 (matched) | A6000 replica, seed 17 |
|---|---|---|
| Trained pipeline (comparison / bridge comparison / compositional / inference) | **78.6%** (92.8 / 96.0 / 60.8 / 64.8) | 78.2% (92.8 / 96.0 / 58.4 / 65.6) |
| Zero-shot | 23.4% | 23.2% |
| Frozen 0.8B direct / reasoning first / 4B reasoning first | 21.2 / 44.6 / 66.8% | 22.2 / 45.2 / 66.6% |
| Minus frozen 0.8B reasoning first (goal ≥ +10, interval above zero) | **+34.0 (+29.4 to +39.0)**; goal met | +33.0 (+28.1 to +37.7) |
| Minus frozen 4B | **+11.8 (+7.6 to +16.0)** | +11.6 (+7.6 to +15.8) |
| Pointing, cross, assessment half | **64.3% vs 43.6%, +2.4 to +39.5** (n = 28 of 32) | 63.3% vs 45.1%, +1.1 to +35.6 |
| Pointing, cross, all 500 | 70.3% vs 43.5% (+15.6 to +37.8) | 70.1% vs 44.1% |
| AURC final / combined (combined − final) | 0.081 / 0.140 (+0.060, +0.012 to +0.113) | 0.080 / 0.139 (+0.059) |
| Hops-only cross / own | 0.103 / 0.096 (+0.022, −0.002 to +0.048; +0.015, −0.005 to +0.037) | 0.102 / 0.096 |

- **Every A6000 conclusion repeats on the matched platform.** The accuracy goal is met (+34.0 over the frozen 0.8B), the pipeline is above the frozen 4B (+11.8), criterion 1 holds under the pre-set rule (lower bound +2.4), and ranking fails (combined above final, interval excluding zero; hops-only within the interval of final but not below it). By type against the 4B: +1.6, +5.6, +19.2, +20.8.
- **The same eight code comparisons fail** (`unsolved_step`): five "lived longer", two ties, and the Westmacott question. Re-executing that saved comparison with the fixed `compare_values` gives the right answer, so the fixed-code score is 78.8% (as run 78.6%).
- **Zero-shot** again never writes a comparison (0 of 500), as on the A6000.
- **Early stop (secondary; assessment half, 199 answered, 44 wrong):** balanced cutoffs keep 46.0–51.5% of answers with 6.7% (final-hop gate), 8.6% (cross) and 9.7% (own) error among kept ones, against 22.1% unfiltered; the 10%-target cutoffs give 11.2–14.5%.
- The matched whole-question controls (E7-B3, below) ran only on the A6000; they compare with the A6000 pipeline arms.

#### Matched whole-question controls (E7-B3, `e7-b3-a6000-1`, 3:45–5:52 pm, same GPU type and panels)

Asked for by the teammate review: the 0.8B fine-tuned on the same 8,000 training questions given whole with their ten paragraphs, in the frozen controls' prompt, for the pipeline's combined 2,000 updates (decomposer 1,000 + reader 1,000; two epochs; the first version's translator config, seed 17), answering directly (B3) or after the gold hops written out, earlier answers substituted and comparisons naming both values (B3-CoT; `make_e7_whole.py`). Evaluated with `e4_whole_sft.py eval` at 512 output tokens on the identical panels (byte-identical inputs and references). Training took 59 minutes for B3-CoT. Readout: `experiments/10-unified/analysis/e7_b3_readout.py`.

| Arm | All (F1) | Comparison | Bridge comparison | Compositional | Inference | Input / output tokens per question |
|---|---|---|---|---|---|---|
| Pipeline, seed 17 | 78.2% (84.4) | 92.8 | **96.0** | 58.4 | 65.6 | 8,113 / 76 |
| Pipeline, seed 2 | 78.2% (85.6) | **94.4** | **96.0** | 61.6 | 60.8 | |
| **B3-CoT** (gold hops, then the answer) | **79.2%** (85.4) | **94.4** | 92.8 | **63.2** | **66.4** | 1,084 / 77 |
| B3 (answer only) | 67.6% (74.7) | 80.0 | 77.6 | 55.2 | 57.6 | 1,080 / 7 |
| Frozen 4B, reasoning first | 66.6% (75.8) | 92.0 | 91.2 | 41.6 | 41.6 | 1,084 / 211 |

- **B3-CoT matches the pipeline's accuracy.** B3-CoT minus the two-seed pipeline mean: +1.0 (−1.8 to +3.7); against seed 17, +1.0 (−2.0 to +3.8; 31 against 26 discordant questions). By type: +0.8 comparison, −3.2 bridge comparison (where the pipeline compares in code), +3.2 compositional, +3.2 inference. It is 12.6 points above the frozen 4B (+8.4 to +16.8). So the pipeline's lead over the 4B on 2WikiMultiHopQA comes from supervised training on the task's templated chains, not from decomposition and code execution. The paper must not present it as an effect of the structure.
- **Answer-only tuning is 10.6 points below the pipeline** (B3 minus two-seed mean −10.6, −14.3 to −7.0), mostly on comparisons (−13.6, −18.4); writing the hops first adds 11.6 points (+7.8 to +15.3), unlike on the formal tasks, where step-by-step training hurt three of four (Section 11.33). Here the gold hops are short (69 tokens on average) and follow four templates.
- **Ranking: a tie once B3-CoT is scored on its whole output (corrected 8:35 pm; Section 11.37).** As first reported, B3-CoT's answer score was the probability of its last line, "Answer: X", which copies the answer it wrote on the line before (94% of answers above 0.999; AUROC 0.42). Scored by the mean token probability of its whole output, from the same saved generations, it ranks its answers as well as the pipeline's final hop. On the assessment half both answer at about the same accuracy (pipeline 76.2%, B3-CoT 76.7%):

| Assessment half, 202 questions | AURC | Answer AUROC |
|---|---|---|
| Pipeline, final hop (seed 17 / seed 2) | 0.080 / 0.092 | 0.815 / 0.811 |
| Pipeline, combined (seed 17) | 0.139 | 0.756 |
| **B3-CoT, whole-output probability** | **0.073** | **0.841** |
| B3-CoT, last line (as first reported) | 0.246 | 0.417 |
| B3, answer probability (one line, so both scores agree) | 0.210 | 0.734 |
| Frozen 4B, whole output / last line | 0.115 / 0.234 | 0.811 / 0.573 |

  Paired group-bootstrap differences of whole risk–coverage curves on the same questions: pipeline final minus B3-CoT (whole output) +0.007 (−0.017 to +0.031); seed 2 +0.019 (−0.006 to +0.046). Against the frozen 4B (whole output) the pipeline is still ahead: −0.035 (−0.072 to −0.002); seed 2 −0.023 (−0.061 to +0.011). The earlier differences against B3-CoT's last line (−0.166, −0.241 to −0.104) and the "most confident half 27.7% wrong against 5.0%" are withdrawn. Section 11.38 then scored B3-CoT's own hop lines: they point at the wrong hop as well as the pipeline's reading hops, so localization is not the pipeline's alone either.
- **Cost.** The pipeline reads 7.5 times more input tokens per question, because every hop rereads the paragraphs, plus 7 scoring calls each for the producing and the peer adapters. On this task that compute buys nothing measurable: B3-CoT matches accuracy, ranking and hop-level pointing (Section 11.38) at a seventh of the input.
- **One seed each** for B3 and B3-CoT; the pipeline has two answering seeds.

Sources: `experiments/10-unified/results/e7_a6000_readout.json`, `experiments/10-unified/results/e7_b3_a6000_readout.json`; runs `runs/a6000/e7-a6000-1/out` (zero-shot `zs`, trained `tr`, frozen controls `frozen/`) and `runs/a6000/e7-a6000-seed2-1/out/tr-s2` (second answering seed); `runs/a6000/e7-b3-a6000-1/out` (`direct/eval`, `cot/eval`; whole-question controls); matched V100: `runs/v100/e7-merged` (from `runs/v100/e7-{dec,read}-s{17,2}-1`, `e7-{zs,tr}-{a,b}-1` and the V100 frozen controls), `experiments/10-unified/results/e7_v100_readout.json`.

### 11.37 Audit: reasoning-first baselines were scored on their last line only (December 5, 2026, 8:35 pm; CPU, saved generations; development only)

A teammate review found that every whole-question arm (`e4_frozen_dev.run_case`, also used by `e4_whole_sft.py eval`) records as its answer score the mean token probability of the **last generated line** (`line_logprob`). For direct answers that line is the whole output. For reasoning-first outputs it is "Answer: X", and B3-CoT's training targets write X on the line just before it, so the scored line mostly copies text the model has just written. The generation logs already hold the mean token log-probability of the **whole output** (`mean_logprob`), so the same answers can be rescored without regenerating. `experiments/10-unified/analysis/cot_score_audit.py` joins each answered output to its generation (same last-line probability to 12 decimals, same input and output token counts, same parsed answer; every join unique) and reports both scores. The V100 copy of E7's frozen controls did not keep its generation logs, so E7 uses the A6000 controls.

| Run | Accuracy | AURC, last line → whole output | AUROC, last line → whole output |
|---|---|---|---|
| E7 B3-CoT (A6000, assessment half) | 76.7% | 0.246 → **0.073** | 0.417 → **0.841** |
| E7 frozen 4B reasoning first | 67.8% | 0.234 → 0.115 | 0.573 → 0.811 |
| E7 frozen 0.8B reasoning first | 44.6% | 0.406 → 0.322 | 0.603 → 0.745 |
| E7 pipeline, final hop (for reference) | 76.2% | 0.080 | 0.815 |
| MathGAP B3-CoT (V100, all items) | 4.3% | 0.950 → 0.884 | 0.490 → 0.828 |
| CLUTRR B3-CoT | 56.3% | 0.373 → 0.208 | 0.595 → 0.786 |
| ProofWriter B3-CoT | 86.7% | 0.138 → 0.039 | 0.441 → 0.797 |
| MedCalc B3-CoT | 21.9% | 0.641 → 0.576 | 0.701 → 0.766 |
| Frozen 4B, 2,048 tokens: MathGAP / CLUTRR / ProofWriter / MedCalc / MuSiQue | 25.9 / 30.8 / 70.9 / 60.6 / 53.2% | 0.443→0.423 / 0.504→0.474 / 0.181→0.171 / 0.282→0.209 / 0.314→0.323 | 0.520→0.678 / 0.587→0.585 / 0.621→0.629 / 0.590→0.722 / 0.645→0.620 |
| First version (same V100 panels, own weakest element) | 54.8 / 67.3 / 96.6 / 71.4% | 0.183 / 0.082 / 0.014 / 0.088 | 0.857 / 0.668 / 0.924 / 0.845 |

- **The finding holds.** On reasoning-first outputs that end in a copied answer line, the last-line score is close to constant and ranks near or below chance; the whole-output score ranks well. It matters most for B3-CoT (trained to copy) and for the frozen 4B on E7, MathGAP and MedCalc; for the frozen 4B's free-form reasoning on MuSiQue, CLUTRR and ProofWriter the two scores are within 0.03 in AUROC.
- **What changes.**
  - *E7:* B3-CoT ties the pipeline on ranking as well as accuracy (pipeline final minus B3-CoT, whole output: +0.007, −0.017 to +0.031; seed 2 +0.019, −0.006 to +0.046). The claim that the pipeline ranks far better there (AURC 0.080 against 0.246) is withdrawn, in Section 11.36, the paper and the abstract. Against the frozen 4B the pipeline still leads with the whole-output score (−0.035, −0.072 to −0.002; seed 2 −0.023, −0.061 to +0.011).
  - *Formal B3-CoT (Section 11.33):* "its answer probability ranks its answers worse than B3's on three tasks" is reversed; with the whole-output score it is better than B3's on three (MathGAP, CLUTRR, MedCalc). Its AUROC on CLUTRR (0.79) is above that of the first version's own weakest-element score (0.67) on the same panels; on the other three the first version's is higher.
- **What does not change.**
  - Accuracy results, and every AURC comparison with the pipeline on the formal tasks: the pipeline's AURC is lower on all four (for example MathGAP 0.183 against 0.884), mainly because it is far more accurate.
  - The paper's ranking claim against B3 (direct answers; one output line, so both scores agree): AUROC 0.86, 0.96 and 0.88 for the cross-score against 0.63, 0.70 and 0.50.
  - B4 (Section 11.34) stays below the 4B's own probability on every task under either score.
  - E3 (self-consistency, P(True)) scores the first version's answers, not a whole-question model's, and is unaffected.
- **Protocol for E10 (restated before the freeze):** a reasoning-first baseline's answer score is the mean token probability of its whole output; the last-line score is reported beside it, labelled (E10_PREREGISTRATION endpoint 3b). The pipeline's own scores are unchanged; its learned elements are single-line outputs.
- **Follow-up (Section 11.38):** B3-CoT's hop lines, scored with its own adapter, point at the wrong hop as well as the pipeline's reading hops.

Sources: `experiments/10-unified/results/cot_score_audit.json` (from `cot_score_audit.py`); generation logs in `runs/a6000/e7-b3-a6000-1/out/{cot,direct}/eval/`, `runs/a6000/e7-a6000-1/out/frozen/*/`, `runs/v100/e4-b3cot-{task}-eval-{1,2,3}/out/eval/part-*/`, `runs/v100/e4-frozen-4b-cot-3{a,b}/out/cot-4b/part-*/`.

### 11.38 B3-CoT's own hop lines point at the wrong hop as well as the pipeline does on 2WikiMultiHopQA (December 5, 2026, 8:50 pm; development only)

Asked for by the user after Section 11.37, which left localization as the only thing the pipeline still added over B3-CoT on 2WikiMultiHopQA. B3-CoT writes each hop as a line ("<hop question> <answer>."), so its own line probabilities can be read as an error pointer too. `e7-b3cot-lines-a6000-1` (A6000 GPU 0, 8:43–8:45 pm) teacher-forced B3-CoT's 500 saved dev outputs after their prompts with the same B3-CoT adapter and recorded each line's mean token log-probability. Check: the whole-output and last-line means agree with the values logged at generation within 0.007 (mean gap 0.0004). Readout: `experiments/10-unified/analysis/e7_b3cot_lines.py`.

**Labels, as for the pipeline's reading hops** (`unified_metrics.event_labels`): line i is labelled only if its question has the gold template of hop i with B3-CoT's own earlier answers substituted, and it is right if its answer has token F1 ≥ 0.8 with the gold hop answer; comparison lines stay unlabelled, as the pipeline's code comparisons are. 1,100 of B3-CoT's 1,250 reading lines (88%) carry a label; 75 of its 104 wrong answers have a labelled wrong line (35 on the assessment half). Pointer: its least probable reading line (pointing at the least probable of all reasoning lines gives the same numbers).

| Weakest hop is a wrong hop (hit vs chance, 95% CI of the difference) | Assessment half | All 500 |
|---|---|---|
| **B3-CoT, own hop line** | **84.8% vs 57.6%, +14.4 to +38.6** (n = 33 of 35) | **76.6% vs 55.1%, +10.9 to +31.2** (n = 64 of 75) |
| Pipeline seed 17, hops only, own / cross | 83.3% vs 60.8% (+8.3 to +35.8) / 90.0% vs 60.8% (+16.7 to +40.8) | 85.3% vs 60.7% (+15.4 to +33.1) / 88.1% vs 60.1% (+19.0 to +36.2) |
| Pipeline seed 2, hops only, own / cross | 97.0% vs 64.4% (+22.7 to +41.7) / 90.6% vs 63.3% (+14.8 to +38.3) | 89.7% vs 62.1% (+19.1 to +35.3) / 86.6% vs 61.6% (+16.4 to +33.2) |

- **B3-CoT localizes at the hop level about as well as the pipeline.** Its margin over chance is +27.2 on the assessment half, within the pipeline's range (+22.5 to +32.6), and +21.5 on all 500, 3–6 points below the pipeline's (+24.6 to +28.0); every interval overlaps. The wrong answers differ between systems, so this is not a paired test; the pipeline's hops-only metric also counts wrong answers whose only labelled error is the decomposition line as misses, which is slightly harsher on it.
- **Consequence:** on 2WikiMultiHopQA (development, one B3-CoT seed) the structure adds nothing measurable over a 0.8B fine-tuned to write the same hop lines: accuracy (Section 11.36), ranking (Section 11.37) and hop-level pointing are level, at a seventh of the input tokens. What carries all three is supervision on explicit hop lines scored by their token probability, not separate models or code execution. That still supports the paper's thesis that line probabilities on explicit steps localize errors; it does not support a structural advantage on this task. The structural case rests on the formal tasks, where the same kind of model trained to reason in text fails (Section 11.33), and is open on MuSiQue (E1's whole-question control).
- **Ranking by the weakest line is worse than by the whole output** (AURC 0.109 against 0.074, AUROC 0.770 against 0.839, assessment half), as the pipeline's weakest element loses to its final hop (Section 11.36).
- The pipeline's pre-defined pointing (any element, including the decomposition line; 63.3% against 45.1%) has no B3-CoT counterpart, since B3-CoT writes no separate decomposition.

Sources: `experiments/10-unified/results/e7_b3cot_lines.json`; run `runs/a6000/e7-b3cot-lines-a6000-1/out/lines.json`; joined texts `runs/local/future-e7/b3cot-lines/texts.json.gz`.

### 11.39 Third teammate review: CLUTRR AUROC denominators, two code fixes, MuSiQue routing to the 4B, and the E3 rerun on the final version (December 5, 2026, 9:00 pm–; development only)

The user asked for every item judged useful to be carried out (about 8:55 pm).

**CLUTRR's answer AUROC counted refusals (corrected).** Section 11.27's cross-score AUROCs (0.86, 0.96 and 0.88 on MathGAP, CLUTRR and MedCalc, against 0.63, 0.70 and 0.50 for B3) give the pipeline's refused items, unanswered because a graph failed its code checks, the lowest score. Recomputed from U2's run (assessment half, cross):

| Task (assessment n) | Answered and scored | AUROC, all items (refusals lowest) | AUROC, answered items only | B3 AUROC (answers everything) | AURC, pipeline / B3 |
|---|---|---|---|---|---|
| MathGAP (384) | 348 | 0.857 | 0.822 | 0.63 | 0.219 / 0.749 |
| CLUTRR (360) | 254 | 0.952 | **0.620** | **0.70** | 0.089 / 0.254 |
| ProofWriter (1,612) | 844 | 0.721 | 0.924 | 0.84 | 0.013 / 0.028 |
| MedCalc (219) | 212 | 0.879 | 0.864 | 0.50 | 0.077 / 0.781 |

On CLUTRR the pipeline's advantage comes from refusing 106 of 360 stories, not from ranking the stories it answers (0.62 against B3's 0.70). Its selective risk (AURC) is lower on every task. The paper's abstract now says "far lower selective risk" instead of "ranks its own answers far better"; the body, E10 endpoint 3b (both AUROCs reported) and PAPER_OUTLINE are corrected. (0.952 here against 0.96 first reported: the original computation is not in the repository; the difference does not change any reading.)

**Code fixes (before the E10 freeze; tests in `tests/test_review_fixes.py`, 130 tests pass):**
- *Whole-output score saved.* Whole-question arms (`e4_frozen_dev.run_case`, used by B3, B3-CoT and the frozen controls, and `unified_eval`'s direct and reasoning-first arms) now record `sequence` (mean token probability of the whole output) beside `own` (the last line), and `unified_metrics.available_methods` offers it for those arms (Section 11.37).
- *ProofWriter all-theory rule in the code.* `unified_eval.scored_path` scores a code-produced "Unknown" (no translated line on its path; 1,998 of U2's 4,004 ProofWriter answers) by every translated line of the theory. The online gate uses it; `unified_metrics.load_run(..., all_theory=True)` applies it when ranking (default off, so every number reported before tonight reproduces). On U2's ProofWriter assessment half it reproduces the offline analysis exactly (cross AURC 0.0050, own 0.0136; cross AUROC 0.858).

**MuSiQue: routing the pipeline's least confident questions to the frozen 4B** (`experiments/10-unified/analysis/musique_deferral.py`, CPU, saved V100 outputs of `e1-cross-dev-2`: E1's chosen pipeline and the frozen 4B at 512 tokens on the same questions; the 4B at 2,048 tokens from `e4-frozen-4b-cot-merged`). Rule fixed before reading the assessment half: route on the pipeline's final-hop probability (E10's restated multi-hop gate score; no extra compute); unanswered questions always go to the 4B; the threshold is chosen on the fit half, either the smallest that reaches the 4B's fit-half accuracy ("match 4B") or the one that maximizes fit-half accuracy ("best"); compute = the pipeline's generation time on every question plus the 4B's on routed ones (V100 batch time).

| Assessment half (250), router: final hop | Accuracy | Sent to 4B | Seconds per question | Minus 4B alone (95% CI) | Random routing, same share |
|---|---|---|---|---|---|
| Pipeline alone | 41.6% | 0% | 1.63 | | |
| 4B alone, 512 tokens | 48.8% | 100% | 6.68 | | |
| Routed, 512, "best" | **53.6%** | 76% | 6.78 | **+4.8 (+1.2 to +8.4)** | 47.1% |
| Routed, 512, "match 4B" | 44.0% | 5% | 1.93 | −4.8 (−11.6 to +2.0) | 41.9% |
| 4B alone, 2,048 tokens | 55.2% | 100% | 21.72 | | |
| Routed, 2,048, "best" | **59.2%** | 83% | 19.99 | **+4.0 (+1.6 to +6.8)** | 52.9% |
| Routed, 2,048, "match 4B" | 54.0% | 45% | 12.11 | −1.2 (−6.8 to +4.0) | 47.7% |

- **The routed system beats the 4B alone** at about its compute (512 tokens: same; 2,048: 8% less), because the two models fail on different questions: the pipeline's most confident answers are more often right than the 4B's on the same questions. Routing by confidence beats routing the same share at random by 6.3–6.5 points.
- **"Match 4B" thresholds transfer poorly** (fit-half accuracy curves are noisy at 250 questions): at 2,048 tokens it reaches the 4B within the interval (−1.2) at 56% of its compute; at 512 tokens it routed only 5%.
- The cross-score routes as well or better (512: 55.2%, +6.4, +2.4 to +10.4 at 65% sent; 2,048: 59.2%, +4.0, +0.4 to +7.6), but its peer scoring adds 0.9 s per question.
- Development only: the threshold rule and the score were fixed tonight, after E1 and the routing idea were known; E10's MuSiQue held-out split would confirm it. The 8,192-token 4B rerun will add a third bar. *(Added December 6, Section 11.41: 63.2% against 59.6%, +1.2 to +6.4.)*

**E3 and E5 rerun on the final version launched** (`e3e5-e2d-a6000-1`, A6000 GPU 0, started 9:05 pm; spec `experiments/10-unified/specs/e3e5-e2d-a6000-1.json`): final version's selected translators (seeds 17 and 2) with the first version's solvers (seeds 17 and 2), each answering with the other seed as cross-scoring peer, on the final version's development panels; then 8-sample self-consistency and P(True) on those fixed answers per task, with ProofWriter's all-theory rule (`e3_uncertainty_pilot.py` now takes `--run`, `--mixed-adapter-layouts` and `--all-theory`). E5 (Learn-then-Test, `e5_group_calibration.py --run --all-theory`) runs on the Mac from the outputs. Expected about 14 hours (V100: 5.9 h evaluation and 11.2 h E3 per seed; the A6000 runs these about 2.2 times faster), so about 11 am December 6.

**Not adopted:** making the single-adapter score the default now (cross is E10's pre-registered pointing signal, and on E7 and MuSiQue cross did better; own is reported everywhere and can become the default if E10 shows parity), online early stopping (Section 11.35 already found a poor trade), prefix caching and a lifespan comparison (cost-only, or ≤1 point on a task where no structural claim remains), E2-c (final version passed), and self-consistency over B3-CoT on 2WikiMultiHopQA (that task is already conceded). E8 (a second model family) is planned after the E10 setup.

Sources: `experiments/10-unified/results/musique_deferral.json`; `src/slm_decomposition/unified_eval.py`, `unified_metrics.py`; `experiments/10-unified/analysis/e4_frozen_dev.py`, `e3_uncertainty_pilot.py`, `e5_group_calibration.py`.

### 11.40 E10 and FUTURE revisions reviewed; E1-d-CoT, the matched reasoning-trained MuSiQue control, launched (December 5, 2026, 11:50 pm)

The user revised E10_PREREGISTRATION.md and FUTURE_EXPERIMENTS.md (11:31 and 11:37 pm) and asked for a review and for runs on both A6000 GPUs (GPU 1 until 7 am December 6).

**Review: the revisions are consistent with the evidence.** The primary question is now all-0.8B (formal-task localization and selective answering against matched 0.8B controls); the frozen 4B becomes a secondary benchmark; endpoint 1 (MuSiQue against the 4B) is reported, not tested for superiority, since E1 missed its gate; endpoint 3b adds a code-only control that shares the hybrid's translations, parse eligibility and retries, separating structural refusal from score-based selection (the CLUTRR issue of Section 11.39); endpoint 4 asks for full eligibility counts and B3-CoT hop-line pointing on 2WikiMultiHopQA; E5 must state the population and sampling unit of any guarantee; MuSiQue routing is a secondary deployment comparison with its own frozen policy. Two points to settle before the freeze:
- *Thresholds and platform.* E10 runs on the V100, while the E3/E5 development rerun (Section 11.39), whose thresholds E10 would use, runs on the A6000. Thresholds fitted on one GPU type and applied on another mix platforms; either refit them on V100 development outputs of the same final version arms (about one V100 evaluation per seed), or record the transfer as a limitation. Development comparisons so far moved by at most 1.8 points between the two GPU types.
- *The code-only control* needs no GPU if it is built from the hybrid's saved events (answers whose path holds a learned step become refusals); it should be specified before the E3 rerun finishes so it is read on the same outputs.

**E1-d-CoT launched** (FUTURE_EXPERIMENTS E1: "a structural claim against reasoning-trained models would also require a matched 0.8B trained on MuSiQue gold hop traces before the answer"). `make_e1_cot.py` builds it from E1's prepared sets: E1-d's 19,938 answerable training questions, prompts and configuration (`whole.yaml`: rank 16 on attention and MLP, 16,640 updates, midpoint checkpoint 8,320), with the reasoning-first instruction (the two prompts differ only in the last line, checked on every row) and targets "<hop question>? <gold hop answer>." per hop, earlier answers substituted, then "Answer: X" (median 158 characters, longest 488). Run `e1-cot-train-a6000-1` (A6000 GPU 1 from 11:51 pm, sharing it with another user's idle 9 GB process as the user allowed) trains it in 17 segments of 1,000 updates that each resume the previous train state. A script on the server stops it at a segment boundary between 6:40 and 6:55 am and then resumes it on GPU 0 as soon as the E3 rerun frees that GPU (about 11 am). Its evaluation will run on the V100 beside E1's pipeline, E1-d and the frozen 4B on the same 500 development questions, scored on the whole output (E10 endpoint 3b), with its hop lines read for pointing.

### 11.41 The frozen 4B with 8,192 output tokens: level with the first version on MathGAP, still below it on the other formal tasks, further above it on MuSiQue; routing still beats it (December 6, 2026, 8:55 am; V100; development only)

**What ran.** The 1,337 questions the frozen 4B (CoT, B2) left cut off at 2,048 output tokens, plus 30 finished ones as a control, were rerun with 8,192 tokens in 14 one-GPU V100 jobs (`e4-frozen-4b-8k-1..14`, gpu-shared, fetched 3:14–8:49 am December 6, 1.6–3.3 hours each), merged (`e4_frozen_dev.py merge --ids experiments/10-unified/specs/e4-frozen-4b-cot-4-ids.json` to `runs/v100/e4-frozen-4b-8k-merged/`) and spliced into the 2,048-token run (`e4_frozen_dev.py splice` to `runs/v100/e4-frozen-4b-cot8k-spliced/`). Greedy decoding check: all 30 controls gave the same answer with the same number of output tokens, so the splice is a valid 8,192-token run.

| Task | 4B, 2,048 | 4B, 8,192 | Still cut off | Output tokens per item | First version hybrid | First version minus 4B (95% CI) |
|---|---|---|---|---|---|---|
| MathGAP | 25.9 | **54.9** | 203 of 960 (21%) | 4,102 | 54.8 | −0.1 (−4.0 to +3.9) |
| CLUTRR | 30.8 | **46.9** | 95 of 900 (11%) | 2,620 | 67.3 | +20.4 (+16.1 to +24.9) |
| ProofWriter | 70.9 | **72.8** | 27 of 4,004 | 783 | 96.6 | +23.8 (+21.8 to +25.8) |
| MedCalc | 60.6 | **61.9** | 8 of 548 | 894 | 71.4 | +9.5 (+4.4 to +14.8) |
| MuSiQue | 53.2 | **57.0** | 20 of 500 | 941 | 34.6 | −22.4 (−27.4 to −17.6) |

Source: `experiments/10-unified/results/e4_frozen_4b_8k_readout.json` (from `e4_frozen_4b_readout.py --b2 runs/v100/e4-frozen-4b-cot8k-spliced`; the 2,048-token readout is unchanged).

**Findings.**
- **MathGAP: the 4B now matches the first version** (54.9% against 54.8%). Section 11.31's 28.9-point lead was mostly the 4B running out of room. Even now it is cut off on 21% of passages, so 54.9% is a lower bound; if every remaining cut-off answer were right it would reach 76.0%. The first version can therefore not be shown ahead of the 4B on MathGAP. The final version's translator (94.6% and 88.8%, Section 11.32) is far above 54.9%, but it ran on the A6000, so that comparison mixes GPU types and is not made here; a V100 evaluation of the final version would settle it.
- **CLUTRR, ProofWriter and MedCalc: first version still leads** by 20.4, 23.8 and 9.5 points, each interval above zero. On all three the first version would lead even if every remaining cut-off answer were right (CLUTRR at most 57.4%). The CLUTRR comparison, open since Section 11.31, is now closed in the first version's favour.
- **MuSiQue: the 4B rises to 57.0%** (59.6% on E1's assessment half). E1's chosen pipeline (41.6%) is 18.0 points below it there (−25.2 to −11.2; fit half −14.4, −22.0 to −6.4), so E1's miss widens, as Section 11.34 expected.
- **Routing still beats the 4B alone** (`musique_deferral.py`, now with a third bar; the rule fixed in Section 11.39 is unchanged). On the assessment half, answering with the pipeline and sending questions whose final-hop probability is below the fit-half threshold to the 4B scores 63.2% against the 4B's 59.6% (+3.6, +1.2 to +6.4), sending 83% of questions, at 40.1 against 42.7 seconds per question (V100 batch time). Sending the same share at random would give 56.6%. The "match 4B" threshold matches it (59.6%, +0.0, −4.8 to +4.8) at 28.5 seconds, two thirds of the 4B's compute. The 512- and 2,048-token rows are unchanged.
- **Cost.** At 8,192 tokens the 4B writes 4,102 tokens per MathGAP passage on average (2,620 on CLUTRR), and its MuSiQue time per question doubles (42.7 against 21.7 seconds).

**Not rerun.** B4 (the post-hoc gate over the 4B's reasoning, Section 11.34) still scores the 2,048-token texts. Rescoring it on the finished 8,192-token texts is the secondary sensitivity check FUTURE_EXPERIMENTS lists. **Launched at the user's request** (12:15 pm December 6): `e4-b4-b2-8k-1` (V100, gpu-shared, one GPU, 1:45 limit from the first run's 69 minutes; first submission 56289017 failed in 9 s because the analysis scripts were not uploaded with it; resubmitted at 12:35 pm as job 56289277 with them), the same scorers and steps as `e4-b4-b2-1` with a new `--rerun` option of `e4_claim_gate.py` that replaces each cut-off source answer with its 8,192-token rerun, as `splice` does (checked on CPU: 647 MathGAP and 63 MuSiQue answers replaced, 203 and 20 still cut off, matching the spliced run). The 14 rerun parts are uploaded with the job (spec `experiments/10-unified/specs/e4-b4-b2-8k-1.json`).

**B4 result (finished 1:52 pm, fetched 2:03 pm; 12:32–1:52 pm on one V100).** Replaced 647, 374, 214, 39 and 63 cut-off answers on the five tasks. With finished reasoning the gate still ranks near chance, and below the 4B's own whole-output score on every task (assessment half; `experiments/10-unified/results/e4_b4_4b_8k_readout.json`, whole-output scores in `e4_frozen_4b_8k_sequence.json`, joined to the saved generations as in `cot_score_audit.py`, with a 1e-4 tolerance because the 30 controls appear twice with whole-output scores differing by at most 3e-7):

| Task | B4 gate AUROC, 2,048 → 8,192 | 4B whole output AUROC, 8,192 | 4B last line AUROC, 8,192 | AURC gate / 4B whole output |
|---|---|---|---|---|
| MathGAP | 0.48 → 0.49 | 0.63 | 0.51 | 0.329 / 0.296 |
| CLUTRR | 0.52 → 0.48 | 0.60 | 0.56 | 0.503 / 0.392 |
| ProofWriter | 0.57 → 0.57 | 0.64 | 0.62 | 0.217 / 0.163 |
| MedCalc | 0.58 → 0.58 | 0.68 | 0.60 | 0.256 / 0.200 |
| MuSiQue | 0.54 → 0.56 | 0.67 | 0.66 | 0.380 / 0.294 |

So Section 11.34's conclusion holds with finished reasoning: scoring claims extracted after the fact with the 0.8B adapters does not rank the 4B's answers, and the 4B's own whole-output probability is the better score everywhere (7.0–14.3 points of AUROC: 0.567 against 0.638 on ProofWriter to 0.492 against 0.635 on MathGAP; corrected December 6, 10:50 pm, from "8.7–11.1", and two cells from 0.64 and 0.68, which were mis-rounded).

**Paper.** Table 1, Figure 2 (diamonds and the MuSiQue line), Section 5.1 (the 4B is level on MathGAP; the other three formal comparisons hold), the MuSiQue paragraph (57.0%, the E1 gap at 8,192 tokens, the third routing bar) and the baselines limitation now use the 8,192-token run. The abstract does not mention the 4B and is unchanged. The main text still ends on page 8.

**Runs.** E1-d-CoT stopped cleanly after segment 7 of 17 on GPU 1 (6:55 am) and resumed on GPU 0 at 8:43 am, after the E3/E5 rerun paused once its seed-17 hop step finished (8:37 am); it should finish training about 6:30–7 pm, after which the E3/E5 rerun resumes (seed 2; about 7 am December 7).

### 11.42 E3 on the current recipe, seed 17 only: cross-scoring beats self-consistency on MathGAP, ProofWriter and MedCalc (December 6, 2026, 1:20 pm; A6000; preliminary, development only)

Read from the A6000 run `e3e5-e2d-a6000-1` while it is paused for E1-d-CoT (seed 17 done at 8:37 am; seed 2 resumes about 6:40 pm). Outputs copied from the server (`out/full`, `out/uncertainty-s17/*/samples.json`), not yet fetched; same assessment half and 2,000-resample group bootstrap as the U2 pilot (`e3_intervals.py`), ProofWriter with the all-theory rule. One seed, so not for the paper until seed 2 is in.

| Task | Accuracy | AURC own | AURC cross | AURC self-consistency (8 samples) | Cross minus SC (95% CI) | Added seconds per item: cross / SC |
|---|---|---|---|---|---|---|
| MathGAP | 94.6 | 0.0041 | 0.0026 | 0.0145 | −0.012 (−0.027 to −0.002) | 0.71 / 20.1 |
| CLUTRR | 84.6 | 0.0267 | 0.0294 | 0.0208 | +0.009 (−0.002 to +0.022) | 0.21 / 9.7 |
| ProofWriter | 97.5 | 0.0045 | 0.0044 | 0.0261 | −0.022 (−0.036 to −0.009) | 0.18 / 6.9 |
| MedCalc | 79.7 | 0.0478 | 0.0501 | 0.1373 | −0.087 (−0.125 to −0.051) | 0.63 / 6.2 |
| MuSiQue | 36.4 | 0.4433 | 0.4329 | 0.4224 | +0.011 (−0.036 to +0.064) | 0.27 / 3.6 |

- Cross-scoring beats 8-sample self-consistency on three formal tasks (the U2 pilot: MathGAP only), at 3–10% of its added time; CLUTRR and MuSiQue are inconclusive, with self-consistency ahead on the point estimate.
- The second seed adds nothing measurable over the translator's own probability on any task (cross minus own: −0.0015, +0.0026, −0.0001, +0.0024, −0.0104, every interval includes zero), as in the pilot; the gain over self-consistency is the token probability itself.
- P(True) is worse than cross on four tasks (CLUTRR inconclusive). On MuSiQue the final hop's own probability is still the best score (0.410).
- Self-consistency is weaker here than in the pilot on ProofWriter (AURC 0.026 against 0.009; AUROC 0.50) and MedCalc (0.137 against 0.085), so part of the change is the baseline, not cross-scoring; with the final version's more accurate translator the 8 samples agree more often, including on wrong answers. **Checked per item (1:50 pm):** on ProofWriter all 42 wrong answers on the assessment half are a code-produced "Unknown" where the gold is True (21) or False (21), and all 8 samples repeat it (agreement 1.0 on 42 of 42 wrong and 99.7% of right answers; AUROC 0.50); in the U2 pilot only 13 of 45 wrong answers were unanimous. On MedCalc 22 of 47 wrong answers are unanimous (pilot: 3 of 61; right answers 88.4% against 72.2%), AUROC 0.69. Sampling works as designed (temperature 0.7, top-p 0.95, a seed per sample index and batch; the same code as the pilot), so the current translator's errors are systematic: resampling reproduces them. Its own token probability still separates them (AUROC 0.87 on ProofWriter, 0.90 on MedCalc; median own score of wrong answers 0.855 against 0.978 for right ones on ProofWriter). For the paper: the ProofWriter and MedCalc wins over self-consistency are real on these outputs but should be stated with this mechanism, not as cross-scoring being generally stronger.
- If seed 2 agrees, the abstract's "beats 8-sample self-consistency on MathGAP, with inconclusive differences on four other tasks" would change to three tasks; it is unchanged until then.

Script: `e3s17_boot.py` (scratchpad; to become `e3_intervals.py --run` options when both seeds are fetched).

### 11.43 MuSiQue: is the 0.8B hop reader the limit? Reader fit, surface form and a frozen-4B reader swap (December 6, 2026, 4:55 pm; V100 and CPU; development only, diagnostic)

Asked by the user after the method review: the pipeline's only learned child solver is the MuSiQue hop reader (formal steps run in code), so is MuSiQue weak because that 0.8B reader is weak?

**1. Training against development accuracy** (`reader-fit-2`, V100, `experiments/10-unified/analysis/reader_fit.py`; results `runs/v100/reader-fit-2/out/{u1-solver,e1-reader-s17}.json`). Greedy reads with gold hop questions (earlier gold answers substituted) and the supporting paragraph guaranteed among the top 10, exactly as the training rows were built (`make_u1.hop_steps`): 1,000 reads sampled from each reader's own training file against all 1,324 reads of the 500 dev questions built the same way (no dev question is in either training file). Exact match / token F1:

| Reader | Training reads | Dev reads | Training, final hops | Dev, final hops |
|---|---|---|---|---|
| First version's step solver (the final version's reader; checkpoint 1,000 of 3,576, mixed tasks, 8,000 reads) | 76.8 / 81.9 | 61.6 / 68.9 | 64.1 | 51.0 |
| E1's seed-17 reader (all 46,613 training reads, attention and MLP, 2 epochs) | 98.1 / 98.4 | 68.2 / 75.2 | 97.3 | 61.0 |

- The first version's reader does not even fit its own training reads (76.8%; final hops 64.1%): it was selected early (update 1,000) on dev macro accuracy across five tasks.
- E1's reader fits them almost perfectly (98.1%) yet reaches only 68.2% on new questions: a 30-point generalization gap. More reads and a larger adapter close the fit, not the gap, which is why E1 did not move the pipeline (Section 11.34).

**2. Surface form** (CPU, `musique_surface.py`, `experiments/10-unified/results/musique_surface.json`). Exact match already accepts MuSiQue's aliases. Counting wrong answers that contain or are contained in the gold ("Quanzhou City" / "Quanzhou"; slightly generous, e.g. "1898" / "1898 and 1959") as right: first version 34.6 → 48.6, E1's pipeline 40.8 → 51.0, final version (A6000) 36.4 → 48.6, frozen 4B CoT at 8,192 tokens 57.0 → 71.2. Surface form costs every system 10–14 points, the 4B as much as ours, so it does not explain the gap; most of our wrong answers (238–249 of about 300) are different entities.

**3. Reader swap** (`reader-swap-4b-2`, V100, 4:21–4:43 pm, `reader_swap.py`; `runs/v100/reader-swap-4b-2/out/hybrid-4b-reader`). The first version's pipeline on the same 500 questions with only the hop reader replaced by a frozen Qwen3.5-4B (same read prompt, cap 64): **34.8%**, against 34.6% with the 0.8B reader (+0.2, −4.0 to +4.4) and 57.0% for the frozen 4B answering whole questions (−22.2, −27.0 to −17.6), at 2.6 against 0.7 seconds per question. On reads whose earlier hops were right, the 4B reader is exactly right less often (55.4% against 61.4%) but more often right up to surface form (73.6% against 69.8%): untrained, it does not copy the span.
- The decomposer writes a different number of hops from the gold decomposition on 141 of 500 questions (144 with the 4B reader); those are right only 16–19% of the time (22 and 28), against 42.1% and 41.0% when the hop count matches.

**Reading.** The 0.8B reader is not what holds MuSiQue back: a 4B reader in the same pipeline scores the same, while the same 4B answering whole questions scores 57.0%. What a stronger reader cannot fix is the structure around it: the 0.8B decomposer's hop lines (wrong hop count on 28% of questions; gold decompositions add 5.6 points, Section 11.23), retrieval of 10 paragraphs per hop question, and carrying each hop's answer string into the next question. The reader's own weakness is generalization, not capacity to fit: trained on all reads it fits 98% and still reaches 61% on new final hops. This supports Fallback A (MuSiQue reported as an accuracy gap with routing), and points future MuSiQue work at decomposition and hop-to-hop handoff rather than a bigger reader. Caveat: the 4B reader is frozen and untrained on the answer format; a 4B trained on the same reads was not run.

### 11.44 E1-d-CoT: a 0.8B trained to write the gold hops beats the pipeline on MuSiQue (December 6, 2026, 7:25 pm; V100; development only)

E1-d-CoT (Section 11.40) finished training at 6:33 pm (A6000, 16,640 updates, 16.0 GPU-hours). It was evaluated as E1-d is (`e1-cot-selection-1`, V100, 6:48–7:06 pm; `evaluate_e1.py select --role whole --cot`): midpoint (8,320 updates) or final weights chosen on E1's 250 fit questions, then one readout on the 250 assessment questions, on the same panels as E1's pipeline, the first version and the frozen 4B. Reasoning-first prompt as trained, cap 512 tokens, cut-off outputs count as unanswered (none were cut off). Readout: `experiments/10-unified/analysis/e1_cot_readout.py`, `experiments/10-unified/results/e1_cot_readout.json`.

**Selection.** Midpoint 46.4% against final 45.2% on the fit half; the midpoint was kept.

**Accuracy on the assessment half** (exact match with aliases; paired differences, 95% CI over 2,000 question resamples):

| System (V100, same 250 questions) | Accuracy | E1-d-CoT minus it | Seconds per question |
|---|---|---|---|
| **E1-d-CoT** (0.8B, whole question, trained on gold hop traces) | **48.4** (42.4–54.8) | | 0.65 |
| E1's chosen pipeline (first version's decomposer, seed-17 E1 reader) | 41.6 | **+6.8 (+0.8 to +12.8)**; 40 against 23 questions | 1.63 |
| First version | 42.0 | +6.4 (−0.4 to +12.8) | 0.67 |
| Frozen 4B, reasoning first, 512 tokens | 48.8 | −0.4 (−7.6 to +6.0) | 6.68 |
| Frozen 4B, reasoning first, up to 8,192 tokens | 59.6 | −11.2 (−18.4 to −4.4) | 42.65 |

**Ranking** (same 250 questions; AURC counts unanswered as errors): E1-d-CoT scored on its whole output (mean token log-probability, E10's rule for reasoning-first baselines) has AUROC 0.73 and AURC 0.344; on its last line ("Answer: X") 0.62 and 0.440, the same copying effect as B3-CoT on 2WikiMultiHopQA (Section 11.37). E1's pipeline ranks its own answers better (final-hop probability AUROC 0.81; cross 0.77) but, being less accurate, has the same AURC (0.349; cross 0.383). The frozen 4B at 512 tokens has AURC 0.263 on its last line (no whole-output score was saved in that run).

**The written trace against the gold hops.** E1-d-CoT writes the gold number of hops on 82.4% of questions (the pipeline's decomposer: 71.8%, Section 11.43) and is right on 54.9% of those against 18.2% of the rest. Every hop answer matches the gold one in 37.2% of traces; the first wrong hop is hop 1 in 43 traces, hop 2 in 55, hop 3 or 4 in 15. Surface form: 28 of its 129 wrong answers contain or are contained in the gold (pipeline 25 of 146, 4B at 8,192 tokens 35 of 101).

**Hop-line pointing** (`e1-cot-lines-1`, V100, 7:21–7:30 pm: the chosen weights rerun greedily on both halves with each output line's mean log-probability saved; `stepsolve.line_means`; the first run lost that field because `AdapterRunner` relabels every request's role, fixed by an explicit flag). The rerun reproduced all 250 assessment answers and texts exactly. Population, fixed for both systems: wrong answers whose trace (E1-d-CoT's hop lines) or reads (E1's pipeline) number as many as the gold hops and include a wrong one; a hop is wrong when its gold answer does not appear in it (exact match with aliases gives the same picture). Pointing as in the paper: the least probable hop is a wrong one, against picking a hop at random; and stricter, it is the first wrong hop.

| Assessment half (all 500 in brackets) | n | Points at a wrong hop / chance | Difference, 95% CI | Points at the first wrong hop / chance |
|---|---|---|---|---|
| E1-d-CoT, least probable hop line | 87 (176) | 66.7 / 64.9 (68.8 / 64.4) | −6.2 to +10.3 (−1.3 to +9.9) | 36.8 / 40.7 (43.8 / 41.3) |
| E1's pipeline, weakest read (own) | 86 (192) | 84.9 / 71.0 (89.6 / 72.0) | **+6.9 to +21.5** (+13.0 to +22.2) | 44.2 / 42.9 (49.0 / 43.4) |
| E1's pipeline, weakest read (cross) | 86 (192) | 88.4 / 71.0 (90.1 / 72.0) | **+10.8 to +24.5** (+13.7 to +22.7) | 48.8 / 42.9 (49.0 / 43.4) |

- Unlike on 2WikiMultiHopQA (Section 11.38: 84.8% against 57.6%), the reasoning-trained model's least probable hop line does not point at a wrong hop on MuSiQue.
- The pipeline's weakest *read* does, on questions where the decomposer wrote the gold number of hops. This is a post-hoc restriction and does not replace the pre-set MuSiQue result (weakest path element, decomposition line included and labelled only on exact match: at chance, Sections 11.34–11.35). The difference is the population: wrong hop counts (28% of questions) and unlabelled decomposition lines are left out here. Neither system names the *first* wrong hop above chance, so this is detection within the reads, not root-cause localization.

**Reading.** On MuSiQue the structural pipeline is now below a same-size, same-data control: a 0.8B fine-tuned on E1-d's questions to write the gold hops and answer scores 6.8 points more than E1's pipeline on the same questions, at 40% of its time, and matches the frozen 4B at 512 tokens. As on 2WikiMultiHopQA (Section 11.36–11.38), supervision with the hop structure helps the whole-question model as much as executing that structure does, and on MuSiQue more: one model reads all paragraphs once and keeps the hop answers in context, which avoids the two losses Section 11.43 found (wrong hop count, hop-to-hop handoff). The pipeline still ranks its answers more sharply (AUROC 0.81 against 0.73) but no better in AURC. What the structure keeps on MuSiQue is detection: its weakest read lands on a wrong hop above chance where the trace model's least probable line does not, though only on questions with the right hop count and not at the first wrong hop. E1-d (direct answers) is still waiting on its last training part, so whether the hop traces themselves help, or the training data does, is open. One seed, development data, checkpoint chosen on the fit half only.

### 11.45 Fourth teammate review: routing from E1-d-CoT, ProofWriter abstention under the all-theory rule, abstract reframed (December 6, 2026, 11:05 pm; CPU and V100; development only)

A teammate reviewed the December 6 results. Each point was checked against the saved outputs before anything changed.

| Point | Verdict | Action |
|---|---|---|
| E1-d-CoT beats the pipeline on MuSiQue and ties it on 2WikiMultiHopQA, so the structure's accuracy advantage is formal-only | Correct | Abstract now says the accuracy advantage is limited to formal execution and gives the MuSiQue result (6.8 points) |
| The answer-level gain over self-consistency comes from the producing adapter's own probability; the second seed adds nothing (cross minus own includes zero on all five tasks, seed 17, Section 11.42) | Correct, and own also beats both verifiers at local-error detection on every task (AUROC 0.81–0.94 against at most 0.90) | Abstract and contribution 2 now credit token probability, "even the producing adapter's alone", with the second seed as a variant; the self-consistency line waits for seed 2 |
| Does routing from E1-d-CoT to the 4B match routing from the pipeline? | Open question, answered below | `musique_deferral.py` extended; paper sentence added |
| E2-d has no V100 evaluation (MathGAP against the 4B at 8,192 is cross-platform; E10 thresholds would come from A6000 scores) | Correct | `e2d-v100-eval-1` launched (below) |
| Table 1 puts E1-d-CoT's 48.4 (E1's 250 assessment questions) beside the hybrid's 34.6 (U1's 500) | Correct | The hybrid cell now also shows 42.0§, its score on the same 250 |
| Limitations cite ProofWriter "up to 44% coverage", from before the all-theory rule | Correct | Recomputed below; limitation rewritten |
| Section 11.41's "8.7–11.1 points of AUROC" | Wrong range | Corrected to 7.0–14.3; two mis-rounded cells fixed (MathGAP 0.63, MuSiQue 0.67) |
| FUTURE's E2 arm names were duplicated | Correct | Fixed |
| Read-level MuSiQue pointing, if added to E10, must be labelled conditional | Agreed | FUTURE and E10 notes: secondary, conditional on the decomposer writing the gold hop count, detection only (not first wrong hop); the pre-set full-path endpoint stays primary |
| Audit CLUTRR's 8 samples after seed 2 | Agreed | Queued with the seed-2 readout |

**Routing from E1-d-CoT to the 4B** (`musique_deferral.py`, same rule as Section 11.39: threshold fitted on the fit half, read once on the 250 assessment questions; E1-d-CoT's outputs from `e1-cot-lines-1`, scored on the whole output or its last line; the pipeline's existing results are reproduced exactly). Paired 95% CIs over question groups.

| 4B budget, rule | Pipeline → 4B (final hop) | E1-d-CoT → 4B (whole output) | E1-d-CoT cascade minus pipeline cascade | 4B alone |
|---|---|---|---|---|
| 512, best on fit | 53.6, 76% sent, 6.78 s; **+4.8 (+1.2 to +8.4)** | 52.0, 19% sent, 2.01 s; +3.2 (−2.8 to +9.2) | −1.6 (−7.6 to +4.0) | 48.8, 6.68 s |
| 512, match 4B | 44.0, 5% sent, 1.93 s | 48.4, 0% sent, 0.65 s | +4.4 (−2.0 to +10.8) | |
| 2,048, best | 59.2, 83%, 19.99 s; **+4.0 (+1.6 to +6.8)** | 56.8, 90%, 20.36 s; +1.6 (−0.4 to +3.6) | −2.4 (−5.2 to +0.4) | 55.2, 21.72 s |
| 2,048, match 4B | 54.0, 45%, 12.11 s | 54.4, 26%, 6.73 s | +0.4 (−6.0 to +6.8) | |
| 8,192, best | 63.2, 83%, 40.05 s; **+3.6 (+1.2 to +6.4)** | 60.8, 90%, 38.75 s; +1.2 (−0.4 to +3.2) | −2.4 (−5.2 to +0.4) | 59.6, 42.65 s |
| 8,192, match 4B | 59.6, 55%, 28.48 s | 59.6, 65%, 31.54 s | 0.0 (−4.4 to +4.8) | |

- Under the fixed rule, only the pipeline's cascade beats the 4B alone (at every budget); E1-d-CoT's never does (all six intervals include zero; its last-line score is worse still).
- Head to head the two cascades cannot be separated: 11 of 12 intervals include zero (the exception is E1-d-CoT's last-line score at 8,192, −4.4, −8.0 to −0.8). At "match 4B" E1-d-CoT gets there cheaper (at 2,048 tokens: 6.73 against 12.11 seconds per question), because it starts 6.8 points higher.
- The pipeline's edge is ranking, not complementarity: E1-d-CoT is right on more of the 4B's misses (38 against 32 of 128 at 512 tokens; oracle routing 64.0% against 61.6%), but its whole-output score separates right from wrong less sharply (AUROC 0.73 against 0.81), so fewer of its errors are sent at a given share. The full curves are close (best share 80%: 54.0, 58.0, 62.0 against 54.0, 59.2, 63.2).
- For the paper: routing remains a secondary, development result; it supports "the pipeline's final-hop score routes well", not "routing needs the structure".

**ProofWriter abstention at matched coverage under the all-theory rule** (Section 11.31's comparison redone with `load_run(..., all_theory=True)`; first version's scores against B5's own abstention, assessment half, 1,612 items; the old rule reproduces Section 11.31 exactly):

| Coverage | B5 own | First version own | First version cross |
|---|---|---|---|
| 20% | 4.7% | 0.0% | 0.0% |
| 50% | 3.6% | 2.0% | 0.0% |
| 70% | 2.6% | 2.6% | 0.9% |
| 90% | 2.1% | 2.1% | 1.4% |
| Maximum coverage | 94.0% | 91.8% | 91.8% |
| AURC | 0.031 | 0.014 | 0.005 |

AURC minus B5: own −0.017 (−0.033 to −0.006), cross −0.026 (−0.048 to −0.009; 2,000 group resamples). So on ProofWriter the pipeline's scores beat the formal-only arm's abstention over the whole curve, not only up to 44% coverage; the paper's limitation now gives the all-theory AURC. Script: scratchpad `pw_matched.py` (to be folded into `e3_intervals.py` with the seed-2 readout).

**Paper.** Abstract: the local-error sentence credits token probability (own alone suffices; a second seed adds little); the 2WikiMultiHopQA/MuSiQue sentence now reads "The accuracy advantage is limited to formal execution: a whole-question 0.8B fine-tuned to write the gold hops matches the pipeline on templated 2WikiMultiHopQA, with about one-seventh of the input tokens, and is 6.8 points more accurate on MuSiQue, where the pipeline's localization is inconclusive." Contribution 2's first sentence, Table 1's MuSiQue row and caption, the MuSiQue routing sentence and the ProofWriter limitation updated. To keep the main text on page 8: B3-CoT's whole-output AURCs in one sentence, the negative-results judge list and the 4B rerun check shortened, and two sentences repeated elsewhere (2WikiMultiHopQA control in Limitations; "similar results on this templated panel") removed. The self-consistency sentence is unchanged until seed 2.

**Runs.** `e2d-v100-eval-1` (V100, job 56299325, 2 GPUs, started 11:04 pm, limit 7 h): E2-d seeds 17 and 2, each with its own solver and the other seed as cross-scoring peer, on the same five development panels as the 4B at 8,192 tokens (inputs checked identical), with the A6000 E3 run's commands. Expected about 3–5 am December 7 (the 5.9-hour V100 reference also ran verifiers and self-review). It gives the same-GPU MathGAP comparison with the 4B and V100 scores for E10's thresholds. Path-matched B5 is now running too (11:15 pm addition, user approved A6000 GPU 1 until 7 am): `e4-b5-e2d-b3s2-a6000-1`, started 11:13 pm, runs B5 (first version's B5 recipe: one parse retry, code solvers, no learned fallback) on E2-d's selected translators, seeds 17 and 2, on the panels of the A6000 E2-d runs, so the code-only control is paired with the reported pipeline on one GPU type; then B3 seed 2 (the four whole-question direct-answer fine-tunes retrained with seed 2, same data, config and budget, each evaluated on the same panels), shortest task first. A guard stops it at 6:55 am; finished steps are kept.

### 11.46 The final version on the V100: same answers as on the A6000, and the MathGAP comparison with the 4B on one GPU type (December 7, 2026, 4:45 am; V100; development only)

`e2d-v100-eval-1` (job 56299325) finished at 4:21 am: E2-d's two selected translators, seed 17 with its own solver and seed 2 with the seed-2 solver, each cross-scored by the other seed, on the five development panels of the frozen 4B at 8,192 tokens (inputs identical to the A6000 E2-d panels; 2 h 39 min per seed). Readout: `experiments/10-unified/analysis/e2d_v100_readout.py` → `experiments/10-unified/results/e2d_v100_readout.json`.

**Accuracy (%).** Same-answer rate: the share of questions where the V100 answer equals the A6000 answer for that seed. Brackets: paired 95% CI over problem groups.

| Task | Seed 17, V100 (A6000) | Seed 2, V100 (A6000) | Same answers, seeds 17 / 2 | First version, V100 | Frozen 4B, 8,192 | Two-seed mean minus 4B |
|---|---|---|---|---|---|---|
| MathGAP | 94.6 (94.6) | 88.8 (88.8) | 100% / 100% | 54.8 | 54.9 | +36.8 [+33.2, +40.6] |
| CLUTRR | 84.8 (84.6) | 86.1 (86.0) | 99.3% / 99.7% | 67.3 | 46.9 | +38.6 [+34.9, +42.3] |
| ProofWriter | 97.4 (97.5) | 98.9 (99.0) | 99.8% / 99.9% | 96.6 | 72.8 | +25.4 [+23.5, +27.2] |
| MedCalc | 79.7 (79.9) | 78.6 (78.6) | 99.3% / 99.1% | 71.4 | 61.9 | +17.3 [+12.7, +22.1] |
| MuSiQue | 36.8 (37.0) | 36.6 (36.4) | 92.4% / 51.6%* | 34.6 | 57.0 | −20.3 [−25.0, −15.7] |

\* The A6000 seed-2 run read MuSiQue hops with the first version's (seed-17) reader; the V100 seed-2 run uses the seed-2 reader, as the cross-scoring design requires. Accuracy is unchanged (36.6% against 36.4%). Every V100 minus A6000 interval includes zero (largest difference 0.2 points), although the V100 runs in float32 and the A6000 in bfloat16.

Seconds per question (V100 batch share, answering only): the final version 4.8, 1.7, 1.5, 3.0 and 1.6 on the five tasks; the 4B at 8,192 tokens 85.1, 57.6, 16.9, 22.2 and 40.1.

**Scores on the V100** (AUROC over answered questions / AURC over all; ProofWriter with the all-theory rule; seed 17, then seed 2):

| Task | Own | Cross | Last step ("final") | First version, own |
|---|---|---|---|---|
| MathGAP | 0.906 / 0.004; 0.923 / 0.012 | 0.920 / 0.003; 0.985 / 0.008 | 0.668 / 0.015; 0.592 / 0.059 | 0.857 / 0.183 |
| CLUTRR | 0.618 / 0.026; 0.536 / 0.023 | 0.707 / 0.021; 0.679 / 0.018 | 0.602 / 0.028; 0.685 / 0.018 | 0.668 / 0.082 |
| ProofWriter | 0.852 / 0.005; 0.777 / 0.003 | 0.882 / 0.004; 0.818 / 0.003 | 0.739 / 0.010; 0.534 / 0.010 | 0.699 / 0.015 |
| MedCalc | 0.865 / 0.051; 0.877 / 0.051 | 0.872 / 0.050; 0.883 / 0.050 | 0.780 / 0.081; 0.812 / 0.073 | 0.845 / 0.088 |
| MuSiQue | 0.768 / 0.441; 0.747 / 0.435 | 0.752 / 0.432; 0.756 / 0.427 | 0.792 / 0.430; 0.780 / 0.434 | 0.758 / 0.484 (final) |

**What this settles.**
- **Threshold platform.** The final version gives the same answers on both GPU types (99.1–100% identical on the four formal tasks), so E10's thresholds can be fitted on the GPU type that will score the fresh panels without a transfer step. The V100 scores above are ready for that; the A6000 E3/E5 rerun (`e3e5-e2d-a6000-1`, step 10 of 12 at 4:40 am) gives the matching A6000 scores for a paired check of the score values themselves.
- **MathGAP against the 4B, now on one GPU type.** The final version leads the frozen 4B at 8,192 tokens by 36.8 points averaged over two seeds (39.7 and 33.9 seed by seed). Even if every 4B answer still cut off were right (76.0%), both seeds (94.6% and 88.8%) stay above it, so "on MathGAP the 4B could still pass the hybrid" (paper, Limitations) holds for the first version only. The 4B takes 18 and 34 times as long per MathGAP and CLUTRR question.
- **MuSiQue** is unchanged: 20.3 points below the 4B at 8,192.
- **Cross scoring on CLUTRR** is the weakest ranking signal of the formal tasks (AUROC 0.68–0.71 cross, 0.54–0.62 own), as in Section 11.39; CLUTRR's AURC is still low because few answers are wrong.

**Paper.** Section 6 (interference) gains one sentence with the V100 MathGAP comparison, and Limitations now says the 4B could pass the first version, not the final one, on MathGAP. The abstract does not change (it makes no claim against the 4B).

### 11.47 E3 and E5 on the final version with both seeds; path-matched B5; B3's second seed (December 7, 2026, 6:25 am; A6000; development only)

Three runs finished overnight: `e3e5-e2d-a6000-1` (A6000 GPU 0, seed 2 done at 6:12 am), and `e4-b5-e2d-b3s2-a6000-1` (A6000 GPU 1, all 16 steps done at 5:58 am, before the 7 am limit; the stop guard was cancelled). Scripts: `e3_final_version.py`, `e5_group_calibration.py --all-theory`, `e4_b5_readout.py --arm final`, `e4_b3_seed2_readout.py`; results `e3_final_version.json`, `e5_final_version_{full,full-s2}.json`, `e4_b5_e2d_s{17,2}.json`, `e4_b3_seed2_readout.json` (all in `experiments/10-unified/results/`).

**1. E3, both seeds** (assessment half, ProofWriter with the all-theory rule, 2,000 group resamples; AURC as the two-seed mean; differences as two-seed means with one shared resample).

| Task | Last | Own | Cross | SC (8) | P(True) | Own − SC | Cross − SC | Cross − own | SC added time / cross |
|---|---|---|---|---|---|---|---|---|---|
| MathGAP | 0.030 | 0.007 | **0.005** | 0.023 | 0.023 | −0.016 (−0.025 to −0.007) | −0.018 (−0.029 to −0.009) | −0.002 (−0.004 to −0.001) | 28× |
| CLUTRR | 0.026 | 0.028 | 0.026 | **0.020** | 0.043 | +0.008 (+0.001 to +0.017) | +0.006 (−0.003 to +0.018) | −0.002 (−0.010 to +0.006) | 47× |
| ProofWriter | 0.008 | 0.003 | **0.003** | 0.015 | 0.007 | −0.012 (−0.020 to −0.005) | −0.013 (−0.021 to −0.005) | 0.000 (−0.002 to +0.001) | 39× |
| MedCalc | 0.073 | **0.051** | 0.052 | 0.137 | 0.214 | −0.086 (−0.115 to −0.058) | −0.085 (−0.114 to −0.058) | +0.001 (−0.003 to +0.005) | 10× |
| MuSiQue | **0.394** | 0.428 | 0.423 | 0.416 | 0.517 | +0.012 (−0.023 to +0.048) | +0.007 (−0.032 to +0.051) | −0.005 (−0.029 to +0.024) | 13× |

- Seed 2 repeats seed 17 on MathGAP and MedCalc. On ProofWriter seed 2 alone is inconclusive (cross − SC −0.003, −0.009 to +0.000), so the two-seed ProofWriter gain rests mainly on seed 17's 42 wrong answers, all a code-produced "Unknown" that every sample repeats.
- **CLUTRR self-consistency audit** (the teammate's request): self-consistency ranks better than the translator's own probability (+0.008, +0.001 to +0.017). Only 3 of 12 (seed 17) and 3 of 9 (seed 2) wrong answers are unanimous across the 8 samples, against 90–91% of right answers; self-consistency's AUROC among answered stories is 0.79–0.84, own 0.50–0.70, cross 0.64–0.68. So on CLUTRR the translator's mistakes vary across samples, while on MathGAP, ProofWriter (seed 17) and MedCalc many are systematic (5 of 7, 42 of 42, 22 of 45 unanimous for seed 17).
- The second adapter changes AURC by at most 0.005; only on MathGAP is its small gain clear. P(True) is no longer weakest everywhere: on MathGAP it ties self-consistency and on ProofWriter it beats it.
- **V100 against A6000 scores, same seeds:** per-question own and cross scores agree closely (Pearson 0.87–1.00; median absolute difference ≤ 0.004) and per-task AURCs differ by at most 0.001, so thresholds fitted on either GPU type transfer.

**2. E5 (Learn-then-Test, combined score, 90% family-wise confidence, Holm over 144 tests).** Coverage on the assessment half at the certified threshold (observed error):

| Task | Seed 17 | Seed 2 |
|---|---|---|
| MathGAP | 96.1% at 20% risk (1.6%) | 94.8% at 20% (5.5%) |
| CLUTRR | 87.8% at 10% (3.2%) | 89.2% at 5% (2.8%) |
| ProofWriter | 94.4% at 10% (1.8%) | 98.5% at 10% (0.6%) |
| MedCalc | 63.9% at 20% (2.0%) | 63.9% at 20% (2.0%) |
| MuSiQue | none | none |

The first version certified only CLUTRR (54.2% at 10%) and MedCalc (45.1% at 20%). With the final version all four formal tasks get a certified threshold with both seeds.

**3. Path-matched B5** (the formal-only arm on the final version's translator, A6000, paired with the A6000 E2-d runs). B5 minus the final version, seed 17 / seed 2: MathGAP 0.0 (−0.4 to +0.4) / +0.2 (0.0 to +0.5); CLUTRR −2.2 (−3.4 to −1.1) / −1.4 (−2.6 to −0.4); ProofWriter −2.4 (−4.3 to −0.8) / −1.1 (−2.7 to 0.0); MedCalc −0.9 (−1.8 to 0.0) / −0.9 (−1.8 to −0.2). As with the first version, the gap is mostly how malformed lines are handled: a learned step is on the answer path for only 12 of 130 (seed 17) and 8 of 68 (seed 2) questions only the final version gets right; the rest are ProofWriter and CLUTRR lines that fail to parse (97 and 44 on ProofWriter) or chains code could not finish. Unlike the first version, B5 is now right on a few questions the hybrid misses (2, 5, 2, 1 for seed 17).

**4. B3 seed 2** (same data, config and update budget; same A6000 panels). Seed 2 / seed 17: MathGAP 29.4 / 27.1 (+2.3, +0.7 to +4.0), CLUTRR 67.1 / 63.0 (+4.1, +1.9 to +6.3), ProofWriter 88.2 / 89.1 (−1.0, −1.9 to 0.0), MedCalc 16.6 / 15.7 (+0.9, −1.3 to +2.9). The final version against B3, both averaged over two seeds: +63.4 (+58.7 to +68.0), +20.2 (+16.7 to +23.6), +9.6 (+8.0 to +11.2), +63.1 (+59.1 to +67.0). The accuracy comparison with direct fine-tuning no longer rests on one seed.

**Paper (abstract changed).** The abstract's ranking sentence now reads "Over two seeds of the final translator, the adapter's own probability ranks answers better than 8-sample self-consistency on MathGAP, ProofWriter and MedCalc, and worse on CLUTRR" (was: "beats 8-sample self-consistency on MathGAP, with inconclusive differences on four other tasks", a first-version result). Contribution 2, Table 2 (now the final version, two-seed means, with Own − SC instead of Cross − SC), the ranking paragraphs and Figure 5 (final version, seed 17) follow; the first version's ranking table moves to the ProofWriter appendix. Limitations: guarantees now cover all four formal tasks on the final version, and only the reasoning-trained whole-question models are single seeds. The E2 appendix adds B3 seed 2 and the path-matched B5. Figure 4 (local-error AUROC against verifiers) stays on the first version, since verifiers were not run on the final version.

### 11.48 Fifth teammate review: E5 on the producing adapter's own score, the path-matched code-only control, B5's two MathGAP items, Table 1 (December 7, 2026, 9:15 am; CPU; development only)

| Point | Verdict | Action |
|---|---|---|
| E5 used the combined (two-seed) score, while the abstract and Table 2 now credit the producing adapter's own probability | Correct | E5 rerun with `--signal own` (and `cross`, `combined`) on all four final-version runs, below |
| Holm family size differs (144 for seed 17, 153 for seed 2; Section 11.47 said 144) | Correct; the family is every candidate cutoff × risk target, and the candidate cutoffs come from each run's own proposal half, so the count varies by run and score (141–153) | Reported per run below |
| ProofWriter's E3 win over self-consistency rests mainly on seed 17 | Correct, already disclosed | Paper now labels the seed-2 interval as own minus self-consistency (−0.0026, −0.0078 to +0.0001; cross minus self-consistency is −0.0032, −0.0093 to +0.0002) |
| Routing head-to-head does not show routing needs decomposition | Correct | Paper already frames it as "the pipeline's final-hop probability routes well" and reports the head-to-head as inseparable; unchanged |
| `e4-b5-e2d` is still B5's whole-translation rejection, not E10's path-matched code-only control | Correct (Section 11.47 called it "path-matched" in the sense of the same translator) | Path-matched control computed from saved hybrid outputs, below; the rule is now fixed in the E10 draft |
| B5 beats E2-d on 2 MathGAP items per seed | Explained: a script difference, not retries | Below |
| Table 1 shows only the first version as Hybrid | Correct | Final column added (V100, two-seed mean) |
| E10 and E8 still to run | Correct | Need the user's decision (freeze contents, launch, second model family) |

**1. E5 by score** (Learn-then-Test, 90% family-wise confidence, all-theory rule; certified coverage on the assessment half, risk target in brackets; family size = Holm tests):

| Run | Score | Tests | MathGAP | CLUTRR | ProofWriter | MedCalc | MuSiQue |
|---|---|---|---|---|---|---|---|
| A6000 seed 17 | own | 141 | 96.6% (20%) | 87.5% (10%) | 95.0% (10%) | 61.4% (20%) | none |
| A6000 seed 17 | cross = combined | 144 | 96.1% (20%) | 87.8% (10%) | 94.4% (10%) | 63.9% (20%) | none |
| A6000 seed 2 | own | 153 | 94.8% (20%) | 88.9% (5%) | 98.5% (10%) | 75.1% (20%) | none |
| A6000 seed 2 | cross = combined | 153 | 94.8% (20%) | 89.2% (5%) | 98.5% (10%) | 63.9% (20%) | none |
| V100 seed 17 | own | 141 | 96.6% (20%) | 87.5% (10%) | 97.0% (10%) | 60.5% (20%) | none |
| V100 seed 17 | cross = combined | 147 | 96.1% (20%) | 87.8% (10%) | 95.2% (10%) | 63.9% (20%) | none |
| V100 seed 2 | own | 150 | 94.8% (20%) | 89.2% (5%) | 99.0% (**20%** only) | 67.8% (20%) | none |
| V100 seed 2 | cross = combined | 153 | 94.8% (20%) | 89.2% (5%) | 99.0% (10%) | 63.9% (20%) | none |

The producing adapter's own score certifies the same four formal tasks at the same targets as the two-seed score, with one exception (V100 seed 2, ProofWriter: own certifies at 20% but not 10%). On CLUTRR certification does not depend on the second seed despite own's weaker AUROC among answered stories, because coverage there is set by the stories refused for invalid graphs (about 11%), and nearly every answered story passes either cutoff. So the single-adapter story holds from E3 to E5. Script: `e5_group_calibration.py` gained `--signal {combined,cross,own,final}` (default unchanged); results `experiments/10-unified/results/e5_final_version_{a6000,v100}_{full,full-s2}_{own,cross,combined}.json`.

**2. Path-matched code-only control** (`experiments/10-unified/analysis/e10_code_only_control.py` → `e10_code_only_control.json`). E10 endpoint 3b asks for the hybrid's own lines, path-based parse eligibility, the hybrid's retry policy (none) and the same execution. Rule, computed from the saved hybrid outputs: keep the hybrid's answer when it answered and every event on its answer path ran in code (each on-path line parsed, the graph passed the shape check, no learned step); otherwise refuse.

| Run | MathGAP | CLUTRR | ProofWriter | MedCalc |
|---|---|---|---|---|
| A6000 seed 17: hybrid / code-only accuracy | 94.6 / 94.6 | 84.6 / 83.7 | 97.5 / 97.5 | 79.9 / 79.0 |
| A6000 seed 2 | 88.8 / 88.8 | 86.0 / 85.6 | 99.0 / 99.0 | 78.6 / 77.7 |
| V100 seed 17 | 94.6 / 94.6 | 84.8 / 84.0 | 97.4 / 97.4 | 79.7 / 78.8 |
| V100 seed 2 | 88.8 / 88.8 | 86.1 / 85.7 | 98.9 / 98.9 | 78.6 / 77.9 |

- Extra refusals beyond the hybrid's own: none on MathGAP and ProofWriter; 10, 4, 9 and 4 on CLUTRR (the hybrid is right on 8, 4, 7 and 4 of them); 10, 10, 10 and 10 on MedCalc (right on 5, 5, 5 and 4).
- ProofWriter: every unparsed line (in 140 questions for seed 17 on the A6000) is off the answer path, so path-based eligibility never refuses; B5's 97 and 44 ProofWriter losses came only from its whole-theory rejection.
- Structural refusal alone, coverage / risk among answered (A6000 seed 17): MathGAP 96.8% / 2.3%, CLUTRR 85.6% / 2.2%, ProofWriter 100% / 2.5%, MedCalc 97.6% / 19.1%. Adding score-based selection: AURC of code-only minus hybrid on the assessment half is 0.0000–0.0007 on every task and run (intervals 0 to +0.002).
- Reading: with the hybrid's own eligibility, the learned fallback adds 0.4–0.9 points on CLUTRR and MedCalc and nothing on MathGAP or ProofWriter. This is the code-only control E10 should report under 3b; the archived B5 stays a separate system comparison, as the draft says.

**3. B5's two MathGAP items per seed.** Seed 17: one item has identical lines in both runs, but the hybrid's structural check rejects the graph (`invalid_graph_shape`) while `e4_formal.py` has no such check, executes it and is right; the other is a retry that repaired a line the hybrid's pass got wrong. Seed 2: one item the same shape-check difference, one a single line translated differently in B5's separate pass (batch composition on the GPU; B5 translates one task at a time). Opposite cases exist too (E2-d right, B5 wrong: 2 for seed 17). Not a scoring bug; B5 is a different pipeline in three ways (re-translation, retry, no shape check).

**4. Paper.** Table 1 gains a Final column (the final version on the V100, two-seed mean: 91.7, 85.4, 98.1, 79.2 and 36.7; per seed in Section 11.46), scaled to the column width. Limitations: "the adapter's own score alone certifies the same tasks". Table 2's ProofWriter seed-2 interval is labelled own minus self-consistency. The E2 appendix adds the path-matched control. The main text still ends on page 8.

**Still pending, needing the user's decision:** the E10 freeze (whether its primary formal ranking score becomes own, with cross secondary, as E3 and E5 now support; and the launch), and E8 (a second sub-1B model family).

### 11.49 E10 frozen and launched (December 7, 2026, 10:10 am; V100; held-out, blind)

User decisions (December 7): the producing adapter's own probability becomes the primary formal ranking and gate score, cross secondary; launch now; E8 skipped for now. E1-d's development result does not change E10's protocol (it is a reported comparator), so everything else launched at once; its held-out arm follows when its checkpoint is selected (the fit-half rule is fixed in the receipt).

**Freeze receipt:** `experiments/10-unified/e10/freeze.json`, frozen 9:57 am (`e10_freeze.py`; `--verify` re-hashes all 133 recorded files: panels, adapters, configs, code and run specs). Decisions are summarized at the top of [E10_PREREGISTRATION.md](E10_PREREGISTRATION.md). Choices made at the freeze that the draft had left open:
- Two seeds per system; the primary statistic is the two-seed mean of each per-seed statistic, as in development.
- Endpoint 3 self-consistency noninferiority margin: 0.01 AURC on the formal tasks, 0.02 on MuSiQue. CLUTRR is expected to fail it (development: own minus self-consistency +0.008, +0.001 to +0.017).
- Pointing (endpoint 4) stays cross, as drafted: on development data cross points better than own on every task (for example CLUTRR 71% against 52%, seed 17).
- Endpoint 5: the own score's Learn-then-Test cutoffs certified on V100 development data (targets MathGAP 20%, CLUTRR 10%, ProofWriter 20%, MedCalc 20%); the test holds if the upper 95% bound of accepted risk is at or below the target for both seeds.
- Holm over 18 tests (endpoints 2–5), plus E7's two in its addendum. Endpoint 1 and 3b are reported with intervals only; endpoint 6 is not run.

**Held-out panels** (`data/e10`, built before any model read them; `make_e10_panels.py`, `make_e10_musique.py`, `make_e10_eval.py`):

| Task | Items | Groups | Source |
|---|---|---|---|
| MathGAP | 1,280 | 320 canonical cases | fresh cases (D8, D16: 128; D32: 64; every case used anywhere excluded), F1 and F2, plus copies with "to match" reworded into the three held-out frames |
| CLUTRR | 1,800 | 1,800 stories | fresh stories from the test templates, 200 per chain length (seed name "e10"; none seen before) |
| ProofWriter | 8,008 | 482 theories | the ParaRules test split, never read by the unified pipeline |
| MedCalc | 1,100 | 1,074 notes | the official test set |
| MuSiQue | 641 | 322 connected groups | dev questions sharing no single-hop ID or supporting paragraph with the 500 development questions (548 in the stricter no-shared-answer subset) |

**Blindness.** The launcher copies `data/` into every run, so every E10 reference file was moved to the git-ignored `runs/local/e10-keys` before launch. Jobs receive inputs only; `e3_uncertainty_pilot.py` (also gained `--shard`), `e4_whole_sft.py` and `e4_frozen_dev.py` gained a blind mode that writes outputs without scoring (smoke-tested locally), and the whole-question baselines now read MedCalc test notes. ProofWriter's and MedCalc's public test references sit in `data/` as before; no E10 job reads them.

**Runs** (V100 cluster, submitted 10:00–10:08 am; `experiments/10-unified/specs/make_e10_specs.py`; watcher `followup-tasks-43.json`):

| Run | Job | What | Limit |
|---|---|---|---|
| `e10-hybrid-s17-1`, `e10-hybrid-s2-1` | 56309635, 56309649 | the final version per seed, cross-scored by the other, one step per task | 5 h, 3 GPUs each |
| `e10-sc-s17-1`, `e10-sc-s2-1` | 56309653, 56309692 | 8-sample self-consistency and P(True) on the fixed answers, after each seed's run | 11 h, 3 GPUs each |
| `e10-task-specific-1` | 56309703 | the four task-specific translators (endpoint 2) | 5 h |
| `e10-b3-1` | 56309706 | B3 direct, seeds 17 and 2 | 2 h |
| `e10-b3cot-1` | 56309713 | B3-CoT, seed 17 | 7 h |
| `e10-b5-1` | 56309717 | archived B5, both seeds | 5 h |
| `e10-musique-1` | 56309728 | E1's chosen MuSiQue pipeline and E1-d-CoT | 1.5 h |
| `e10-4b-musique-1` | 56309735 | frozen 4B reasoning first, 8,192 tokens, MuSiQue | 3.5 h |

Still to add before their inference: E1-d on MuSiQue (after `e1-whole-s17-selection`) and the E7 (2WikiMultiHopQA) addendum and runs. No held-out outcome has been read.

### 11.50 E1-d: the 0.8B fine-tuned on whole MuSiQue questions, answering directly, beats the pipeline by 10 points (December 7, 2026, 12:55 pm; V100; development only)

`e1-whole-s17-selection` (finished 12:19 pm) chose E1-d's final checkpoint on the fit half (45.2% against 41.6% for the midpoint) and scored it on the assessment half; `e4-b4-b3-hops-1` (12:50 pm) scored it on all 500 development questions and ran the post-hoc claim gate over its answers. E1-d is the matched direct-answer control: E1-d-CoT's questions, prompts and update budget, but trained to answer without writing the hops. Readout: `e1_cot_readout.py` (now includes E1-d) → `experiments/10-unified/results/e1_cot_readout.json`.

**Assessment half (250 questions, paired, 95% CI over groups):**

| System | Accuracy | Seconds per question | E1-d minus this |
|---|---|---|---|
| E1-d (direct answer) | **51.6%** | 0.42 | – |
| E1-d-CoT (gold hops first) | 48.4% | – | +3.2 (−3.2 to +9.6) |
| E1's chosen pipeline | 41.6% | 1.63 | **+10.0 (+3.2 to +17.2)** |
| First version | 42.0% | 0.67 | – |
| Frozen 4B, CoT, 512 tokens | 48.8% | 6.68 | +2.8 (−4.4 to +9.2) |
| Frozen 4B, CoT, 8,192 tokens | 59.6% | 42.65 | −8.0 (−15.2 to −1.2) |

- E1-d and E1-d-CoT are right on 93 questions together; 36 only E1-d, 28 only E1-d-CoT. Writing the gold hops first does not help on MuSiQue; the gain over the pipeline comes from training a whole-question 0.8B on the same questions.
- **Ranking:** E1-d's answer probability has AURC 0.306 (AUROC 0.77), against 0.349 for the pipeline's final hop and 0.344 for E1-d-CoT's whole output. So on MuSiQue the direct fine-tune is more accurate, faster, and ranks at least as well.
- **All 500 development questions:** 48.4%, 13.8 points above the first version (+9.2 to +19.2). The claim gate over its answers (B4) ranks below chance (AUROC 0.43 combined, 0.42 cross) against 0.74 for E1-d's own answer probability, as on every other task (Section 11.34).

**Reading.** On MuSiQue, the structured pipeline loses to the same-size model fine-tuned on whole questions, with or without the gold hops. Its remaining MuSiQue role is localization (pointing at a wrong read when the hop count is right; post hoc) and routing to the 4B; whether routing from E1-d beats routing from the pipeline is untested.

**Paper (abstract changed).** Abstract: "...and on MuSiQue the same kind of 0.8B fine-tune is 6.8 points more accurate, and 10.0 answering directly, where the pipeline's localization is inconclusive." Table 1's MuSiQue row gains the Tuned cell (51.6§); the MuSiQue paragraph adds E1-d; Limitations and the conclusion say MuSiQue is below 0.8B whole-question fine-tunes; the open "matched direct-answer control" item is closed. The main text still ends on page 8.

**E10.** E1-d's held-out MuSiQue arm was declared at the freeze; it is now recorded as amendment 1 in the receipt (12:51 pm: adapter, selection receipt and spec hashed; `--verify` passes) and launched as `e10-musique-e1d-1` (job 56314134, 1 GPU, 45 min; watcher `followup-tasks-44.json`). No held-out outcome has been read.

### 11.51 E10: first held-out results (MuSiQue, endpoint 3b) and the one-GPU resubmission (December 7, 2026, 1:40 pm; V100; held-out)

**Freeze choices confirmed (user, 1:30 pm):** the analysis choices of Section 11.49 stand unchanged. Scoring could then begin.

**Amendment 2 (1:36 pm, job layout only).** The eight pending multi-GPU E10 jobs were cancelled before any had started, and the same commands on the same inputs were resubmitted as 35 one-GPU jobs (`make_e10_specs.py --one-gpu`; plan `e10-one-gpu-plan.json`; job ids in `experiments/10-unified/e10/one-gpu-jobs.json`), which usually start sooner. Self-consistency jobs wait only for the seed run they read. Recorded with hashes in the receipt (`--verify` passes). `e10-b3-1`, `e10-musique-1` and `e10-musique-e1d-1` had already finished (fetched 12:40 pm and 1:23 pm) and are unchanged.

**MuSiQue held-out, endpoint 3b (descriptive; 641 questions, 322 connected groups; 95% group-bootstrap CI):**

| System | Accuracy | Seconds per question | Minus E1's pipeline | AURC (its own answer score) |
|---|---|---|---|---|
| E1-d-CoT (whole question, gold hops first) | **54.3%** (48.9–59.4) | 0.61 | **+8.0 (+2.7 to +13.2)** | 0.290 (whole output) |
| E1-d (whole question, direct answer) | 50.4% (44.6–56.1) | 0.40 | +4.1 (−1.9 to +9.8) | 0.300 |
| E1's chosen pipeline | 46.3% (41.1–51.8) | 1.37 | – | 0.320 (final hop) |

- E1-d minus E1-d-CoT: −3.9 (−8.7 to +0.8). On development data E1-d led (+3.2); held out, the order flips, and neither difference is conclusive. The development claim that "the gold hops add nothing" is not supported held out; what holds on both is that a whole-question 0.8B trained on the same questions beats the pipeline (clearly for E1-d-CoT).
- Endpoint 1 (pipeline against the frozen 4B at 8,192 tokens) waits for the 4B jobs.

**Paper (abstract changed again).** The abstract now quotes the held-out numbers: "...and on 641 held-out MuSiQue questions the same kind of 0.8B fine-tune is 8.0 points more accurate (4.1 answering directly, inconclusive)..." (was the development "6.8 ..., and 10.0 answering directly"). The MuSiQue paragraph gives both the development and held-out numbers, the latter marked as pre-registered. The main text still ends on page 8.

### 11.52 E11 option 1: a parent-trained 0.8B does not solve child hops, and calibration does not rescue the fallback; sixth teammate review (December 7, 2026, 11:10 pm; A6000 and CPU; development only)

`e11-parent-a6000-1` (A6000 GPU 0; crashed at 2:43 pm on a lookup bug of mine, fixed and restarted at 3:08 pm with finished steps kept; all 23 steps done and fetched at 5:15 pm). Solvers that already existed, nothing trained: option 1, **parent problems only** = E1-d (answer only) and E1-d-CoT (gold hops written first); option 2, **gold child problems only** = E1's reader (the pipeline's reader). Script `e11_parent_solver.py`.

**1. Unit tests on gold child problems** (1,324 gold hops of the 500 development questions, gold earlier answers substituted):

| Solver | Exact | Loose | AUROC of its own probability | Mean probability, right / wrong |
|---|---|---|---|---|
| Option 2: reader (gold child reads) | **65.3%** | 76.1% | **0.791** | 0.984 / 0.934 |
| Option 1: E1-d (parent, answer only) | 46.7% | 58.5% | 0.691 | 0.980 / 0.954 |
| Option 1: E1-d-CoT (parent, gold hops written) | 25.3% | 35.0% | 0.537 | 0.937 / 0.929 |

- Either the reader or E1-d is right on 72.6% (E1-d alone right on 96 hops the reader misses; the reader alone on 343).
- On earlier hops E1-d gives a later hop's answer 3.8% of the time, E1-d-CoT 11.5%: trained to finish whole questions, they sometimes jump ahead. Most other E1-d errors are a wrong entity among the 20 paragraphs ("the sibling of Haran" → Keturah; the cast member of *Forced Vengeance* → Cordell Walker, Chuck Norris's character).
- Note E1-d's wrong answers carry higher probability (0.954) than the reader's wrong answers (0.934).

**2. In the pipeline** (E1's chosen pipeline, rerun on the A6000; fit / assessment halves, 250 questions each):

| Arm | Fit | Assessment |
|---|---|---|
| Reader alone (option 2) | 40.8% | 41.6% |
| E1-d on every hop | 33.6% | 41.2% |
| E1-d-CoT on every hop | 23.6% | 27.2% |
| Reader + E1-d fallback below τ = 0.85 (the fit-selected arm, 9 repairs / 4 damages on fit) | 42.8% | **43.2% (+1.6, −0.8 to +4.4; 7 repairs / 3 damages)** |
| Same, τ = 0.95 (fails the 2:1 rule on fit: 16 / 16) | 40.8% | 44.4% |
| E1-d-CoT fallback, best τ | 41.2% | 42.0% |

- **E11's own stop rule** ("if the solver on every hop is not more accurate than the reader on the fit half, stop before tuning τ") is met: 33.6% against 40.8%. The τ arms were part of the option 1 spec and are reported as exploratory.
- **The fallback fires almost unconditionally once it is called:** below τ = 0.85 it is called on 63 hops per half and taken on 58 (fit) and 60 (assessment), because E1-d's raw probability is nearly always above the reader's low one.
- **It does not help the merged-hop questions it was meant for:** on the 65 assessment questions whose decomposer wrote fewer hops than the gold, 13 right with the reader alone and 12 with the fallback; the net +4 comes from questions with the gold hop count (91 → 95).
- **Calibration does not rescue it (CPU, unit-test hops):** with Platt or isotonic maps fitted on the fit half's hops, the calibrated rule "take E1-d when its calibrated probability is higher" is never better than the reader alone on the assessment half's 677 hops (reader alone 67.4%; calibrated fallback 65.3–67.4% across τ = 0.7–1.0, raw 61.6–67.4%; oracle 73.4%). E1-d's confidence cannot find the hops it gets right (AUROC 0.69).

**Reading.** Option 1 fails: a 0.8B trained only on whole questions and answers does not become a reliable child-step solver, so "train on parent problems, verify step by step" is not supported for MuSiQue at 0.8B. Option 2 (the existing reader) remains the best child solver. Neither touches the merged-hop failure, which lives in the decomposition, not the read.

**Sixth teammate review: verdicts.**

| Point | Verdict | Action |
|---|---|---|
| Held-out MuSiQue: E1-d-CoT beats the pipeline on accuracy and AURC (0.290 against 0.320) | Correct | Paper's held-out sentence now gives the AURCs; it makes no claim that decomposition helps MuSiQue ranking |
| E11 option 1 numbers (unit tests, stop rule, +1.6, merged hops 13 → 12, acceptance 58/63 and 60/63, probability means) | All reproduced | This section |
| Raw probability comparison instead of calibration | Correct about the code | Calibration tested on CPU: it does not help (above) |
| `e11-mixed-train-a6000-1` (option 3, about 27 h) still never sees merged sub-questions | Correct | Decision for the user (below); if it continues, it is reported as a co-training ablation, not a merged-hop fix |
| E8 deferred | Correct risk | The user deferred E8; restated as the main open generalization risk |
| 27 macOS `._*.py` sidecars hashed in the freeze receipt | Correct | `--verify` now reports sidecar changes separately and never fails on them; the verifier's new hash recorded (receipt amendment 3, verification only); `--verify` passes |
| Route from E1-d / E1-d-CoT to the 4B on held-out MuSiQue | Adopted as a pre-specified secondary analysis | Thresholds fitted on development data (`musique_deferral.py` operating points), applied unchanged to the held-out 641 when the 4B jobs land; written into FUTURE before any 4B held-out output exists |
| Keep E10 blind until every job finishes; score once | Adopted | No further E10 endpoint is scored until all held-out jobs are fetched (MuSiQue 3b was already scored, Section 11.51); then the frozen scorer runs once, Holm over the 18 tests, the expected CLUTRR self-consistency failure reported as such |

**Option 3 status.** `e11-mixed-train-a6000-1` started on GPU 0 at about 5:20 pm; segment 7 of 29 at 10:53 pm (about 52 min per segment; about 7 pm December 8 to finish).

### 11.53 Progress, December 8: E10 inference, the final version's third seed, E8 on Gemma 3 1B, and A40 GPUs (December 8, 2026, 12:05 pm; no new scored results)

**E10 (held-out; V100).** 13 of the 35 one-GPU jobs are done and fetched (both seeds of the final version on every task, the task-specific translators, B3-CoT MathGAP shards 0–1, seed 17's self-consistency on MathGAP), plus the three earlier runs (B3, E1's MuSiQue pipeline with E1-d-CoT, E1-d). Seed 17's CLUTRR self-consistency shards are running; 20 jobs are queued, and the last frozen-4B MuSiQue shard is submitted when a job slot frees (the cluster caps queued jobs per user). As frozen, nothing more is scored until every job is in; then the scorer runs once (Holm over 18 tests), together with the pre-specified held-out MuSiQue routing comparison.

**Final version, seed 3 (`e2-polarity-s3-1`, A6000).** E8 asks for three seeds of every headline arm; the final version had two (17 and 2). Seed 3 used the same recipe in ten resumable 1,000-update segments on the second A6000 in the user's window (1:08–6:55 am): **training finished** (final adapter and checkpoints 2,500 / 5,000 / 7,500 fetched). The window closed at step 13 of 24, during checkpoint scoring; the remaining development scoring, selection and wording audit (about 3–4 hours) resume automatically on the first A6000 after option 3's training. No seed-3 result yet.

**E11 option 3 (`e11-mixed-train-a6000-1`, A6000).** Segment 22 of 29 at noon; about 6–7 pm. When evaluated it is reported as a co-training ablation (parent and gold child problems in one 0.8B), not as a fix for merged hops (Section 11.52).

**E8: second model family = Google Gemma 3 1B** (user, December 7–8).
- `google/gemma-3-1b-it` (instruction-tuned; revision dcc83ea8) is the E8 base; `-pt` (fcf18a2a) is also cached. Used under the Gemma Terms of Use, which the user accepted; weights copied into each server's offline cache. Gemma-derived adapters are never committed (.gitignore); any release needs the terms and a NOTICE file.
- E10's frozen `src/` and `configs/` are untouched: E8 runs carry a loader overlay (Qwen keeps its class; other families load through AutoModelForCausalLM) and their own configs in `experiments/10-unified/e8/`.
- **Training:** the final version's translator recipe (E2-d mixture, rank 32, 10,000 updates, seed 17), then the first version's solver recipe, on Gemma. A first copy ran one segment on an A6000 and was stopped when the user moved E8 to A40 GPUs, so every E8 arm runs on one GPU type. `e8-gemma-train-a40-1` started at 7:10 am: segment 5 of 10 at noon (update about 4,970, loss 0.05–0.08), about 57 minutes per segment.
- **Checks:** runs load weights offline; Gemma 3 1B's `final_logit_softcapping` and `attn_logit_softcapping` are None, so the trainer's and scorer's direct `lm.model` + `lm.lm_head` logits equal `generate()`'s; all 28,603 solver examples fit the 4,096-token limit under Gemma's tokenizer (longest 3,917). The 10.5-hour job will end during the solver step (about 5:40 pm); the solver is then resubmitted on its own.
- **Plan added (review):** Gemma B3 and Gemma B3-CoT (at least MathGAP and MedCalc), so an instruction-tuned 1B with reasoning fine-tuning is tested against the pipeline.

**A40 GPUs.** A second ACCESS cluster with A40 GPUs (the same GA102 chip as the A6000) joined on December 8 with a small allocation (about 200 A40 GPU-hours). A one-time setup job (about 15 minutes) built an environment identical to the A6000 "kernels" image (native bf16, linear-attention kernels) and loaded Qwen3.5-0.8B and Gemma 3 1B offline. As everywhere, one comparison stays on one GPU type.

### 11.54 Run status and expected finish times (December 8, 2026, 5:35 pm; no new scored results)

Checked at 5:33 pm PST. Times are PST; finish times are estimates from the measured runtimes of matching jobs.

**E10 (held-out; V100).** 24 of the 35 one-GPU jobs are done (13 at noon); 5 are running and 6 queued. Nothing is scored until all 35 are in (Section 11.53).

| Job | State | Expected finish |
|---|---|---|
| B3-CoT, MathGAP shard 2 | running since 2:59 pm | by 6:00 pm (its time limit) |
| B5 seed 2, CLUTRR + MedCalc | running since 4:49 pm | ~6:25 pm (seed 17's matching job took 1 h 37 min) |
| Self-consistency seed 2, ProofWriter + MuSiQue | running since 4:18 pm | ~6:45–7:45 pm |
| B5 seed 17, MathGAP + ProofWriter | running since 4:18 pm | ~6:30–7:45 pm |
| Frozen 4B, MuSiQue shard 0 | running since 5:01 pm | ~7–8 pm |
| B3-CoT ProofWriter + MuSiQue; B3-CoT CLUTRR shards 0–1; self-consistency seed 2 CLUTRR; B5 seed 2 MathGAP + ProofWriter; frozen 4B MuSiQue shards 1–2 | queued (priority) | Slurm's start forecast: 7:14 am December 9 for the first, 1:19 am December 10 for the rest; these forecasts have run pessimistic, as jobs start when slots free |

**E10 complete:** most likely during December 9; at worst early December 10. The scorer then runs once (Holm over 18 tests) with the pre-specified held-out MuSiQue routing comparison.

**A6000.**
- *E11 option 3* (`e11-mixed-train-a6000-1`): training segment 27 of 29; done about 6:30 pm. Its evaluation (`e11-mixed-eval-a6000-1`, added 5:40 pm at the user's request) mirrors option 1's with the co-trained model's final adapter: unit tests on the gold child hops in the reader's and the parent format, then on E1's fit and assessment halves the pipeline with its own reader (rerun as the matched baseline), with the co-trained model as reader, with it on every hop, and as fallback below tau (0.5/0.7/0.85/0.95; tau chosen on the fit half by E1's 2:1 repair rule). It is queued on GPU 0 behind seed 3 (about 1.3 hours, from option 1's step times): done about 11:30 pm–12:30 am.
- *Final version, seed 3* (`e2-polarity-s3-1`): starts automatically on the first A6000 when option 3's training ends, resuming at step 12 of 24 (development scoring, selection, wording audit); done about 10–11 pm.

**A40.**
- *E8, Gemma 3 1B* (`e8-gemma-train-a40-1`): the translator finished; the first job hit its 10.5-hour limit at 5:40 pm at update 1,296 of the solver's 3,576 (the solver step cannot resume part-way). The A40 queue is full (2,485 jobs waiting; our low fair-share puts a 5.5-hour job far back), so at the user's request (about 6 pm) the solver was split into four resumable segments (900, 1,800, 2,700 and 3,576 updates; checkpoints 1,000/2,000/3,000 as before) run as 1-hour jobs, one segment per job, which can fill short gaps in the schedule. Measured A40 pace: about 44 minutes per 1,000 updates, so about 45 minutes per job and about 2.6 GPU-hours in all. Five jobs are queued (one spare, cancelled automatically when the last segment finishes); a lock keeps one job on the run at a time. The cut-off attempt's checkpoint at 1,000 updates is kept to check that the segmented run reproduces it. Finish: about 3 hours after the first job starts if the jobs start back to back; queue waits between segments add to that.
- *MedCalc reread* (`medcalc-reread-a40-1`): split at the user's request (about 6:10 pm) from one 2-hour job into 1-hour jobs. Its one generation step resumes from its saved generations, so each job works about 54 minutes, stops cleanly and queues the next if work remains; a lock keeps one job on the run, and a partly written last line is dropped before resuming. Two jobs queued; about 2 hours of work in all. Scored automatically (CPU) when it finishes.

### 11.55 E10 scored: all 20 pre-registered tests hold; the pointer reaches few CLUTRR failures (December 8, 2026, 9:26 pm; V100; held-out)

Scored once by `e10_score.py --unblind` (results `experiments/10-unified/results/e10_primary.json`), after amendments 4–7 were recorded and verified: 4, the E7 addendum; 5, the scorer and its p-value rule; 6, MuSiQue endpoints 3–4 on the final version; 7, the descriptive 2a, 2b, 2h and results-table designs. Holm over 20 tests; a test holds if its Holm-adjusted one-sided bootstrap p < 0.05. **All 20 hold, and every unadjusted bound rule holds too** (under the frozen chance comparator; with chance counted over path elements only, CLUTRR pointing's lower bound is +0.24, below the 0.25 margin, though the test still holds; Section 11.59). The final version, seeds 17 and 2, cross-scored by each other.

| Task | 2: accuracy, final (s17 / s2) vs task-specific; difference [95% CI] | 3: AURC own (or final hop) − self-consistency [CI], margin | 4: pointing − chance [CI], margin | 5: risk at the frozen cutoff, s17 / s2 (upper bound), target; coverage |
|---|---|---|---|---|
| MathGAP | 88.8 / 81.9 vs 66.6; +18.7 [+15.4, +22.1] | −0.046 [−0.057, −0.036], < 0.01 | +0.77 [+0.70, +0.84], > 0.25 | 6.7% (8.7) / 11.8% (14.2), 20%; 95% / 93% |
| CLUTRR | 84.6 / 83.3 vs 67.6; +16.4 [+14.5, +18.3] | **+0.005 [+0.001, +0.010]**, < 0.01 | **+0.37 [+0.28, +0.47]**, > 0.25 | 3.2% (4.1) / 2.8% (3.7), 10%; 86% / 85% |
| ProofWriter | 96.3 / 95.7 vs 95.6; +0.3 [−0.5, +1.2] | −0.023 [−0.029, −0.017], < 0.01 | +0.53 [+0.43, +0.62], > 0.25 | 3.7% (4.6) / 4.1% (5.1), 20%; 98% / 98% |
| MedCalc | 78.1 / 76.9 vs 74.4; +3.1 [+1.0, +5.3] | −0.082 [−0.094, −0.069], < 0.01 | +0.37 [+0.32, +0.42], > 0.25 | 3.4% (5.0) / 5.2% (6.8), 20%; 58% / 67% |
| MuSiQue (final version) | – | −0.025 [−0.049, −0.001], < 0.02 | +0.26 [+0.21, +0.32], > 0 | – |
| 2WikiMultiHopQA (E7) | – | −0.069 [−0.083, −0.055], < 0.02 | +0.32 [+0.26, +0.39], > 0 | – |

The closest calls are on CLUTRR: ranking (upper bound 0.0096 against 0.01; Holm p 0.019) and pointing (lower bound +0.28 against +0.25; Holm p 0.014). On CLUTRR the producing adapter's own probability ranks **worse** than self-consistency (+0.005) and passes only as non-inferior, as on development data.

**Pre-registered descriptive readouts** (amendment 7; `results/e10_tables.md`, `e2h_repair_e10_{cross,own}.json`, `e2b_scores_e10.json`):
- **Reach of the pointer (the localization funnel).** The share of failures where the frozen pointer names a labelled element and is right, per total failure, is 44% / 57% on MathGAP, **13% / 12% on CLUTRR**, 56% / 72% on ProofWriter and 62% / 72% on MedCalc.
  - On CLUTRR, 223 of 277 failures (seed 17) are refusals at the graph-shape check. The pointer then names the check, and endpoint 4 excludes these cases.
  - Endpoint 4 holds on CLUTRR over 53–54 eligible failures per seed.
- **One-line repair (2h; the experiment supplies the gold line).** Replacing the frozen pointer's line (mapped from a step to its weakest source line) with gold repairs 39% / 53% of MathGAP failures, against 3% for a random line. On CLUTRR it repairs 11% / 9% against 13–14% random, below random, as on development data.
  - The weakest translated line, the rule recorded beforehand that ignores structural flags, repairs 58% / 73% (MathGAP), 39% / 39% (CLUTRR), 45% / 64% (ProofWriter) and 38% / 42% (MedCalc). Two-seed differences from random: +0.63, +0.25, +0.42, +0.25, all intervals above zero.
  - With the own score: +0.61, +0.17, +0.27, +0.20.
- **Selective answering against structural refusal alone.** At the frozen targets, structural refusal already passes on MathGAP (7.4% / 12.2%), CLUTRR (3.2% / 2.8%) and ProofWriter (3.7% / 4.3%), and the scored cutoff adds almost nothing there. On MedCalc structural refusal alone has 18.7% / 20.2% risk (upper bounds 21% and 23%, failing the 20% target), and the score brings it to 3.4% / 5.2% at 58% / 67% coverage.
  - At the stricter descriptive targets (cutoffs fixed on development data): 2% is attained only on MedCalc seed 2 (1.0%). MathGAP reaches 2.4% at 85% / 62% coverage for the 1% cutoffs. CLUTRR's 1% cutoffs keep 19–22% of stories at 1.0–2.0% risk.
- **Cost.** Per question: generation 0.6–3.0 s; the second adapter's pass 0.5–2.0 s; self-consistency adds 4.8–24.9 s.
  - The second adapter improves pointing over own by +0.06 to +0.19 on the formal tasks and not at all on MuSiQue and 2WikiMultiHopQA.
  - The own score needs no extra pass (it comes with generation), yet ranks better than self-consistency on MathGAP, ProofWriter and MedCalc, which adds 7.4–24.9 s per question there.
- **Score combinations (2b).** Every rule is within about 0.005 AURC of the minimum. Restricting to the path matters on ProofWriter (all events +0.012). Cross minimum beats own minimum on MathGAP, CLUTRR and MedCalc (−0.002 to −0.007).

**What this means for the paper (G1, NEXT_STEP_FEEDBACK_DRAFT.md Section 7).** Endpoints 4 and 5 hold on the same four formal tasks, so the frozen tests support the reliability claim. But two qualifications decide the wording.
- Selective risk is met by structural refusal alone on three tasks; the score earns it only on MedCalc.
- The frozen pointer reaches few CLUTRR failures, and acting on its line repairs no more than a random line there.

The useful localization result is the weakest translated line: on fresh data, fixing that one line repairs 39–73% of failures against 3–15% for a random line, on all four formal tasks. That rule is descriptive (recorded beforehand, chosen on development data), not one of the 20 tests. The 2a whole-passage comparison (running) decides which part of the system earns it.

**Review follow-up (10:45 pm).**
- **MathGAP depth:** both seeds lose accuracy with depth in the looser wording F2. At 32 updates F2 is at 67% / 44% (seed 17 / seed 2), with the held-out-frame copies at 61% / 38%, against 98% / 91% in F1. The 6.9-point seed gap is mostly there. The counterexamples fixed one construction, not long chains in loose wordings.
- **CLUTRR graph-check refusals:** 223 / 247 of 277 / 300 failures.
- **Score combinations on CLUTRR:** token-weighted likelihood over all lines beats the path minimum (own −0.0065, cross −0.0123, intervals below zero). Including off-path lines hurts ProofWriter (+0.012).
- **Cross scoring and repair:** cross raises the weakest-line repair rate on CLUTRR (36% / 26% own → 39% / 39%) and ProofWriter (28% / 51% → 45% / 64%).
- **Post-hoc check** (`e10_tables_posthoc.py`; the hashed `e10_tables.py` is unchanged). The table's "own coverage at structural risk" is degenerate, and at matched coverage the own score and structural refusal keep identical answers on every task and seed. The own score is 0 exactly on the answers structural refusal removes, so the score can add value only below structural refusal's coverage.

**Not yet in:** the last frozen-4B MuSiQue shard (endpoint 1 and the routing comparison; resubmitted after a time-out at 208 of 213 questions) and the V100 E7 B3-CoT (descriptive).

### 11.56 Run status and expected finish times after moving off the A40 cluster (December 9, 2026, 12:25 am; no new scored results)

Checked at 12:23 am PST. Finish times are estimates from measured paces.

**The A40 cluster was dropped** (user, December 8, 11:20 pm): none of our jobs had started there in about six hours. Every Delta job was cancelled, and the finished Gemma translator was fetched (`runs/a40/e8-gemma-train-a40-1`).
- The rest of E8 (the Gemma step solver and the four Gemma whole-question fine-tunes) moved to the A6000: GPU 1 until 6:55 am, then GPU 0's queue. The A6000 has the same GA102 chip and software image as the A40, but strictly the Gemma translator was trained on one GPU type and the rest of E8 runs on another.
- The MedCalc reread (E13) moved to the V100.
- B3-CoT seed 2 (plan item 2d) was added on the V100: 17 jobs mirroring seed 17's recipe, with evaluation shards chained after their training and merged automatically.

**Peregrine GPU 0** (runs one after another):

| Order | Run | Now | Expected |
|---|---|---|---|
| 1 | 2a seed 17 | training, update 2,280 of 4,000 (about 2 s per update) | training ~1:20 am; with 5 checkpoint evaluations ~3:30–4 am |
| 2 | 2a seed 2 | queued | ~8–9:30 am |
| 3 | E11 option 3 evaluation | queued | ~9:30–11 am |
| 4 | Final version seed 3, development scoring (resumes at step 16 of 24) | queued | ~8–11 pm |
| 5 | Any Gemma run unfinished at 6:55 am | queued by the GPU 1 driver | early December 10 |

**Peregrine GPU 1** (until 6:55 am; driver `SLMsDecomposition-ops/gpu1_driver_e8.sh`, which fetches each run only when done):

| Order | Run | Now | Expected |
|---|---|---|---|
| 1 | Gemma step solver (3,576 updates, 4 segments) | update 1,608 (about 2 s per update) | ~1:30 am |
| 2 | Gemma B3, MathGAP | queued | ~2 am |
| 3 | Gemma B3, MedCalc | queued | ~2:40 am |
| 4 | Gemma B3-CoT, MedCalc | queued | ~4:30–5 am |
| 5 | Gemma B3-CoT, MathGAP | queued | training ~5:30 am; its evaluation is likely cut at 6:55 am and finishes on GPU 0 |

**V100 (Expanse):**

| Run | Now | Expected |
|---|---|---|
| MedCalc reread (E13) | **finished 12:17 am** (42 minutes) | scored automatically on fetch, within the half hour |
| B3-CoT seed 2, CLUTRR | training since 11:42 pm | training ~12:45 am, evaluation shards ~1:05 am |
| B3-CoT seed 2, MedCalc | training since 11:45 pm | training ~1:20 am, evaluation ~2:30 am |
| B3-CoT seed 2, ProofWriter | training since 12:18 am | training ~1:50 am, evaluation ~2:20 am |
| B3-CoT seed 2, MathGAP | segment 1 since 12:20 am | segment 2 ~2:05 am, evaluation shards ~4–4:30 am |

**Readouts this enables:**
- the 2a development comparison by depth, about 9:30 am December 9;
- the Gemma solver and whole-question controls, mostly by 5 am, then the Gemma pipeline's development evaluation;
- B3-CoT's seed spread, by about 4:30 am;
- E13's repair rule, within the hour.

### 11.57 E13: re-reading MedCalc's least confident value with the other seed's translator repairs about 2 points; progress (December 9, 2026, 12:40 am; V100; development only)

**E13, MedCalc re-read** (`medcalc-reread-v100-1`, finished 12:17 am in 42 minutes; scored by `medcalc_reread.py score`; results `experiments/10-unified/results/medcalc_reread.json`).

*Setup.* For each of MedCalc's 548 development questions, the final version (seeds 17 and 2) extracts every parameter, and code computes the answer. The least confident parameter (lowest own probability) is then read again by three candidates: the other seed's translator, the MedCalc-only translator, and four samples of the same translator. Code recomputes the answer.

*Rule selection.* The rule and its threshold are chosen on the fit half of the group split, by accuracy, requiring at least two repairs per damage. They are reported on the assessment half. Both seeds chose to re-read nearly every question with the other seed's translator:
- seed 17: "peer-always below 0.99", which always takes the other seed's reading when the own probability is below 0.99;
- seed 2: "peer below 1.01", which takes the other seed's reading when it is more confident.

| Seed | Base accuracy (assessment) | With the re-read | Difference [95% CI] | Repairs / damages | All 548 (includes the fit half): difference | Gold value for that parameter (ceiling, all 548) |
|---|---|---|---|---|---|---|
| 17 | 78.1% | 79.9% | +1.8 [−1.4, +5.0] | 9 / 5 | +2.4 [+0.4, +4.4] | 87.4% (base 79.7%) |
| 2 | 76.3% | 79.0% | +2.7 [0.0, +5.5] | 8 / 2 | +2.2 [+0.5, +4.2] | 85.8% (base 78.6%) |

*Reading.*
- A second adapter re-reading the one value the producer is least sure of fixes about a third of the headroom that knowing the right value would give (+7.1 to +7.7 points).
- On the assessment half the gain is small. Its interval includes zero for seed 17 and touches zero for seed 2.
- Seed 17's assessment repairs (9) are fewer than twice its damages (5). Seed 2 meets that bar (8 / 2).
- The MedCalc-only translator and the samples' majority add nothing or damage answers.
- Unlike 2h, it uses no gold line. Earlier, re-translating the sentences two translators disagreed on gained at most 1.1 points; targeting the least confident value does slightly better. But the effect is too small, and too close to zero, to claim beyond development data.

**Progress since 12:25 am (12:35 am):**
- **B3-CoT seed 2, CLUTRR:** training finished at 12:29 am, and its three evaluation shards are running.
- **B3-CoT seed 2, other tasks:** MedCalc, ProofWriter and MathGAP training are running. The MathGAP evaluation shards wait for its second segment.
- **Gemma step solver (GPU 1):** segment 3 of 4; expected about 1:30 am.
- **2a seed 17 (GPU 0):** still training; expected about 3:30–4 am with its checkpoint evaluations.

Other expected times are as in Section 11.56.

## Appendix: the status note this report carried until December 2, 2026

Kept verbatim; every result it lists is reported in the sections it names.

*Status on December 2, 2026, 4:10 pm PST for the translation phase (Section 11; what is running now is in Section 11.12). The ladder sections are as of November 25, 2026, 21:30. Phases P1–P5 are complete. Section 7 reports the P5 confirmation: Holm-corrected tests for seeds 17, 2 and 3 on D8 and D16, and seed 17 on the descriptive D32, U16a and U16b panels. Two related bugs in how chunk traces are read were found and fixed on November 25 (Section 7.7). They handicapped the feedback merger in L1, L1p and Flat, and affect how H3b, H5 and H6 should be read. The frozen results are reported as run. Exploratory re-runs with the fixes (L1 and L1m on D8; L1, L1p and Flat on D16) are complete and reported next to the frozen results (Section 7.7). Every other ladder number comes from **development panels**. These panels were used to choose settings, so they are not confirmatory evidence. Panels have 64–128 questions, so one question is worth 0.8–1.6 points. Section 11 (added November 28) reports two later translation-phase studies: more samples for the V3 verifier on CLUTRR (V6), and the same recipe on a second task, ProofWriter. Section 11.1 adds a second, clearer test of 8 against 4 samples on CLUTRR's released test, and a third on the release's generalisation stories (A6000 server), where 16 samples beat 4. Section 11.7 describes where the 0.8B translator's errors fall on both tasks, and how often the pipeline's least confident sentence points at the error. Section 11.8 measures what each signal of the score is worth. Section 11.9 reports two pre-registered tests on fresh stories: rules first with a neural fallback (94.4%, against 87.6% for the neural pipeline alone), and ranking with both translators' probability. Section 11.2 adds the ProofWriter translators trained longer (the 4B rises from 94.8% to 96.9% and leads on three training seeds) and the pipeline with that 4B, where only both translators' probability adds anything. Section 11.6 shows that V3's and V4's CLUTRR gains hold for translators trained with two more seeds, and that the CLUTRR 4B trained on its full schedule lifts N4 to 91.9–93.3% on test3. Section 11.8 adds both-translator rows to the ledger: they halve the General-only gap. Section 11.10 tests the full-schedule CLUTRR 4B on a fifth fresh set with three training seeds: it lifts the neural pipeline on every seed, by 2.5–5.4 points to 92.1–92.6%, and the rules-first hybrid only slightly (+0.4 to +0.9 points, significant for two seeds of three; 94.8–95.5%). Section 11.12 lists the studies of November 28–30. Section 11.13 reports MedCalc reliability (MA, pre-registered): neither test holds. Section 11.14 reports what the first step-solving readiness runs (B0) found: a gap in the training data, the fix, and the rerun's trained 0.8B, which reaches 100%, 100% and 98.4% on dev at steps of 1, 2 and 4 updates, the rerun's 0.8B trained in full (60–62%), the rerun's 2B LoRA (100%, 100% and 99.2% at its chosen stop), the rerun's 2B frozen (84.4% at one update per call, the frozen bar under the dev rule), the rerun's 4B LoRA (100%, 100% and 99.2%) and 4B frozen (8.6% at one update per call, through a format slip, and 70.3% at two), and three probes on the V100 cluster: SBD (harder panels of the same kind leave the trained 0.8B near the ceiling) SBD2 (where solvers do make errors, the weakest step's probability ranks answers far better than the final step alone), and SBD3 (the same probes with the trained 2B: also at the ceiling, and the same ranking pattern). Section 11.15 reads the evidence so far as a design: which parts of a translate–graph–solve–check–merge–gate framework need a model, which need code, and the smallest neural setup that has given reliable results. Section 11.16 reports R1 and R2 on fresh set 6 (pre-registered): all four tests hold. Sections 11.23–11.24 report the first version: one unified 0.8B translator matches the task-specific translators on CLUTRR and MedCalc, loses 2 points on ProofWriter and 29.5 on MathGAP (a held-out wording lost to cross-task interference, not to the data cap), code must execute kinship steps, and on MuSiQue the trained 0.8B pipeline beats a frozen 0.8B by 14–18 points but trails a frozen 4B by 11. Section 11.21 reports B1 on translated graphs (pre-registered, 768 fresh passages): all four tests hold. The trained 0.8B step solver beats the frozen 2B (69.8% vs 61.8%) and matches the trained 4B (69.7%); ranking by weakest step × weakest sentence beats the final step (AURC 0.141 vs 0.251); the weakest sentence points at a mistranslated one in 40.5% of wrong answers (3.4% by chance). Section 11.20 reports D0 on MuSiQue and Section 11.22 the seed check. Section 11.18 reports C1-dev: on graphs built from translations, the trained step solver adds no errors at one update per call (83.8% against code's 83.6% on the same graphs), the frozen 2B falls to 74.1%, and ranking by the weakest step and weakest sentence together gives the lowest ranking error. Section 11.17 reports G0 and G1: the graph built from translated facts, and its neuro-symbolic review (code checks catch every structural error; other translators' probabilities find the flipped comparisons, and repair helps the 2B and 4B translators but not the 0.8B).*

### 11.58 B3-CoT seed 2 replicates; first Gemma whole-question results; E11 option 3 scored; run status (December 9, 2026, 10:30 am; V100 and A6000; development only)

Checked at 10:18 am PST. Finish times are estimates from measured paces.

**B3-CoT seed 2 (plan item 2d; V100, all 17 jobs done by 3:54 am, merged and fetched by the watcher).** The 0.8B fine-tuned on gold step-by-step reasoning, second seed, same panels as seed 17's matched V100 run. Readout `experiments/10-unified/results/e4_b3cot_readout_s2.json` (`e4_b3cot_readout.py --cot runs/v100/e4-b3cot-merged-s2`).

| Task | B3-CoT seed 2 | Seed 17 | First version − seed 2 | Seed 2 − B3 (direct) |
|---|---|---|---|---|
| MathGAP | 4.4% | 4.3% | +50.4 (+48.0 to +52.8) | −21.7 (−26.1 to −17.4) |
| CLUTRR | 57.9% | 56.3% | +9.4 (+5.8 to +13.2) | −5.4 (−9.3 to −1.7) |
| ProofWriter | 85.4% | 86.7% | +11.2 (+9.3 to +13.1) | −3.9 (−5.2 to −2.5) |
| MedCalc | 20.8% | 21.9% | +50.5 (+46.2 to +55.1) | +5.1 (+1.1 to +8.9) |

- **Seed 17's conclusion now holds for two seeds:** every first version − B3-CoT interval lies above zero, and the seeds differ by at most 1.6 points. Reasoning text again helps only on MedCalc.

**Gemma whole-question controls (E8; A6000 GPU 1 overnight; seed 17; development panels).** The Qwen B3 and B3-CoT recipes with only the base model changed.

| Gemma 3 1B fine-tune | MathGAP | MedCalc |
|---|---|---|
| Direct answer (B3) | 15.3% (12.4–18.2) | 15.5% (12.8–18.6) |
| Reasoning first (B3-CoT) | queued (stopped at 6:55 am when the GPU 1 window closed) | 14.6% (11.9–17.7) |
| Qwen 0.8B, same recipes (for reference) | 26.0% / 4.3% | 15.7% / 21.9% |

- Gemma's direct-answer fine-tune is weaker than Qwen's on MathGAP and equal on MedCalc. Reasoning first does not help Gemma on MedCalc (89 of 548 answers hit the output cap).
- The Gemma step solver finished (3,576 updates). **The Gemma pipeline evaluation** (`e8-gemma-eval-a6000-1`, built by `make_e8_eval_specs.py`) runs the Gemma translator's four checkpoints with the Gemma solver through the frozen pipeline on the five development panels, settings as E2-d, checkpoint chosen by the final version's rule. A local smoke test (final checkpoint, 3 questions each of MathGAP, MedCalc, MuSiQue) ran end to end. Moved up behind 2a seed 17 (user, 10 am).

**E11 option 3: the co-trained 0.8B (`e11-mixed-eval-a6000-1`; A6000 GPU 0, 8:26–9:41 am; scored on the Mac as option 1 was, Section 11.52).** One 0.8B trained on both gold child reads and whole parent questions (28,294 updates), in place of E1-d.

*Unit tests on the 1,324 gold child hops:*

| Solver | Exact | Loose | AUROC of its own probability |
|---|---|---|---|
| E1's reader (option 2, Section 11.52) | 65.3% | 76.1% | 0.791 |
| Co-trained, reader format | 62.5% | 71.6% | 0.745 |
| Co-trained, parent format | 61.2% | 70.3% | 0.723 |
| E1-d (option 1, parent only) | 46.7% | 58.5% | 0.691 |

- Co-training fixes option 1's main failure: in the parent format the co-trained model is 14.5 points better than E1-d on child hops (273 against 81 hops), and it rarely jumps ahead to a later hop's answer (1.2% of earlier hops, against E1-d's 3.8%).
- It is still 2.9–4.2 points below the dedicated reader. Its probability ranks slightly worse (AUROC 0.72–0.75 against 0.79). Either E1's reader or the co-trained model is right on 72.9% of hops.

*In E1's pipeline (fit / assessment halves, 250 questions each; differences against the reader alone rerun here, with repairs/damages):*

| Arm | Fit | Assessment |
|---|---|---|
| E1's reader alone (rerun) | 39.6% | 41.2% |
| Co-trained model as the hop reader | 36.0% (−3.6) | 40.4% (−0.8) |
| Co-trained model, parent format, on every hop | 38.0% (−1.6) | 42.0% (+0.8, 25/23) |
| Reader + co-trained fallback below τ = 0.7 | 41.6% (+2.0, 5/0) | 42.4% (+1.2, 4/1) |
| τ = 0.85 | 41.6% (+2.0, 7/2) | 43.6% (+2.4, 0.0 to +5.2; 9/3) |
| **τ = 0.95 (fit-selected: highest fit accuracy among arms passing the 2:1 repair rule, 17/8)** | 43.2% (+3.6) | **44.8% (+3.6, 0.0 to +7.2; 15/6)** |

- **The fit-selected fallback gains +3.6 points on the assessment half, with the interval touching zero.** Option 1's selected fallback gained +1.6 (−0.8 to +4.4). At τ = 0.95 the fallback is called on 161 assessment hops and taken on 133, so as in option 1 it is accepted almost whenever it is called.
- **It barely touches merged-hop questions:** on the 64 assessment questions whose decomposer wrote fewer hops than the gold, 12 right with the reader alone and 15 with the fallback; most of the gain is on questions with the gold hop count (91 → 96). As planned, this is reported as a co-training ablation, not a merged-hop fix.
- The reader-alone baseline differs slightly from option 1's rerun (39.6/41.2 against 40.8/41.6), from GPU nondeterminism across runs.
- **Reading.** Training one 0.8B on both kinds of problem gives a child-step solver nearly as good as the dedicated reader and a fallback that adds about 3–4 points on MuSiQue development data. It is still worse as the only reader, and it does not repair decomposition errors. Development data and one seed only; a held-out claim would need a frozen τ and a fresh test.

**2a cut to three checkpoints (user, 2:15 am).** Both 2a seeds now evaluate the 1,000-update, 2,000-update and final checkpoints only (deviation record `experiments/10-unified/specs/e2a-deviation-2026-12-09.json`; the hashed amendment-7(a) specs are unchanged). Another user's training job held GPU 0 from about 1:30 am until before 8:26 am, so 2a was paused; E11's evaluation ran first, and 2a seed 17 restarted at 9:45 am.

**Peregrine GPU 0** (runs one after another; GPU 1's window ended at 7 am):

| Order | Run | Now | Expected |
|---|---|---|---|
| 1 | 2a seed 17 | evaluating checkpoint 1,000 (training done) | ~1–4 pm |
| 2 | Gemma pipeline evaluation (4 checkpoints, about 6 h) | queued | ~7–10 pm |
| 3 | 2a seed 2 | queued (train ~3 h, then 3 evaluations) | ~4–10 am December 10 |
| 4 | Gemma B3-CoT, MathGAP (resumes at step 3 of 6) | queued | ~7 am – 1 pm December 10 |
| 5 | Final version seed 3, development scoring (resumes at step 16 of 24, about 3.5 h) | queued | ~10:30 am – 4:30 pm December 10 |

**V100 (Expanse):** nothing running; every B3-CoT seed 2 job finished and was fetched.

**Readouts this enables:** the 2a comparison by depth (seed 17 this afternoon, seed 2 tomorrow morning); E8's Gemma pipeline against its whole-question controls and the Qwen final version (this evening); Gemma B3-CoT on MathGAP and the final version's third seed (December 10).

### 11.59 Review check: the pointing comparator, two unreported held-out reading results, and an amendment-log correction (December 9, 2026, 1:30 pm; CPU; held-out, descriptive)

Two external reviews (December 9) were checked against the code and results; every number below was recomputed here.

**1. Pointing's chance comparator (endpoint 4).** `e10_score.py`, like the development code (`unified_metrics.pointing`), takes the pointer from the scored path but computes each case's chance as the share of wrong labels among **all labelled events of the question**, on or off the path. The paper had described it as "picking a path element at random". The scorer follows the protocol ("chance comparator as on development data"); the paper's description was wrong.
- **Sensitivity, chance over labelled path elements only** (`experiments/10-unified/analysis/e10_pointing_sensitivity.py`, result `experiments/10-unified/results/e10_pointing_path_chance.json`; the frozen scorer rerun with only that comparator changed, all 20 tests and the Holm family recomputed):

| Task | Frozen comparator | Path-only comparator | Holm p (path-only) |
|---|---|---|---|
| MathGAP | +0.769 [0.697, 0.836] | +0.764 [0.691, 0.831] | <0.001 |
| CLUTRR | +0.375 [0.285, 0.467] | **+0.332 [0.238, 0.428]** | 0.045 |
| ProofWriter | +0.525 [0.432, 0.619] | +0.493 [0.398, 0.583] | <0.001 |
| MedCalc | +0.370 [0.322, 0.417] | +0.370 [0.322, 0.417] | <0.001 |
| MuSiQue, 2WikiMultiHopQA | unchanged | unchanged | <0.001 |

- All 20 tests still hold. CLUTRR's lower bound falls below the 25-point margin, so the statement in Section 11.55 that every bound rule holds is true only under the frozen comparator (now qualified there).

**2. Held-out reading controls that had not been reported** (`experiments/10-unified/analysis/e10_reading_controls.py`, result `experiments/10-unified/results/e10_reading_controls.json`; group bootstrap of `e10_score.py`, 2,000 resamples).

*2WikiMultiHopQA, 1,000 held-out questions (944 article groups; B3-CoT recorded in amendment 4, fetched December 8, 11:21 pm):*

| Arm | Accuracy | B3-CoT minus arm |
|---|---|---|
| B3-CoT (0.8B fine-tuned to write the gold hops, then answer) | **74.5%** | |
| Final version, seed 17 | 71.1% | +3.4 [+1.0, +5.8] |
| Final version, seed 2 | 72.0% | +2.5 [+0.3, +4.8] |
| Two-seed mean | 71.55% | **+3.0 [+0.8, +5.1]** |

- On development data B3-CoT matched the pipeline (+1.0, −1.8 to +3.7). On held-out data it is more accurate. The paper had kept the development "matches".

*MuSiQue, 641 held-out questions (322 groups), with the frozen 4B (8,192 output tokens; 28 answers cut off):*

| Arm | Accuracy | Minus the 4B |
|---|---|---|
| Frozen 4B, reasoning first | 55.5% | |
| E1-d-CoT (whole question, gold hops first) | 54.3% | −1.2 [−7.0, +4.6] |
| E1-d (whole question, answer only) | 50.4% | −5.2 [−11.1, +0.8] |
| E1's pipeline | 46.3% | −9.2 [−15.3, −3.4] |

*Routing to the 4B, the secondary analysis adopted in Section 11.52 before any held-out 4B output existed; development thresholds (`musique_deferral.json`, 8,192-token operating points) applied unchanged:*

| Router | Threshold rule | Sent to the 4B | Accuracy | Minus the 4B alone |
|---|---|---|---|---|
| Pipeline, final-hop probability | match 4B (τ 0.9926) | 56.2% | 57.7% | +2.2 [−1.2, +5.6] |
| Pipeline, final-hop probability | best (τ 0.9997) | 87.2% | 54.9% | −0.6 [−2.3, +0.8] |
| E1-d-CoT, whole-output probability | match 4B (τ 0.9731) | 52.6% | **60.1%** | **+4.5 [+1.1, +7.9]** |
| E1-d-CoT, whole-output probability | best (τ 0.9955) | 86.1% | **60.4%** | **+4.8 [+2.9, +6.9]** |

- **The development result reverses.** On development data routing from the pipeline beat the 4B at every budget and routing from E1-d-CoT did not. On held-out data, routing from the pipeline does not beat the 4B, and routing from E1-d-CoT does. The paper had kept the development claim ("still routes well").

**3. Amendment-log correction** (`experiments/10-unified/e10/amendment-log-correction-2026-12-09.json`).
- Amendments 4–7 (December 8) each state that no held-out outcome had been read. That holds for the 20 registered tests only.
- The descriptive MuSiQue comparison (endpoint 3b, Section 11.51, December 7, 1:40 pm) had been read: E1's pipeline 46.3% and AURC 0.320, against the whole-question fine-tunes. So amendment 6 chose the MuSiQue system for ranking and pointing knowing E1's held-out accuracy and AURC, though no ranking-against-self-consistency or pointing outcome.
- `freeze.json` is unchanged, because `e10_primary.json` records its hash; `--verify` still reports all files matching.

**4. Smaller corrections.**
- The weakest-line repair range is 38–73%, not 39–73%: MedCalc seed 17 is 37.8%. ProofWriter is 45–63%, not 45–64%: seed 2 is 63.5%.
- On CLUTRR, acting on the registered pointer repairs **fewer** answers than a random line, not "no more": −3.6 points (−5.7 to −1.4).
- ProofWriter accuracy (+0.3, −0.5 to +1.2) and CLUTRR ranking (+0.005 against a 0.01 margin) pass as non-inferior, so "at least as accurate" and "no worse" are replaced by margin wording.

**Paper changes** (`docs/sample_paper/main.tex`; main text still ends on page 8):
- **Abstract:** non-inferiority wording; 38–73%; CLUTRR pointer "fewer than a random line"; whole-question fine-tunes more accurate on both held-out reading panels (+8.0 MuSiQue, +3.0 2WikiMultiHopQA).
- **Setup:** the amendments are dated against the 20 outcomes; the MuSiQue 3b readout before amendment 6 is disclosed.
- **Metrics:** the chance comparator is described as implemented.
- **Table 1 caption:** chance defined.
- **Results:** path-only sensitivity for CLUTRR; held-out 2WikiMultiHopQA and MuSiQue (4B, routing).
- **Repair paragraph:** −3.6 for the CLUTRR pointer.
- **Limitations:** B3-CoT now has two seeds on formal development data; CLUTRR pointer.
- **Conclusion.**
- **Appendices:** MuSiQue held-out routing; 2WikiMultiHopQA held-out accuracy.
- **Shortened to stay within 8 pages:** the post-hoc gating, guarantees and abstention limitations.

Not changed, by judgment:
- **"Five task families" in contribution 1:** 2WikiMultiHopQA uses a task-specific decomposer and reader, not the shared translator, so five is accurate.
- **The ICML 2027 style file:** not yet released.
- **The A40-versus-A6000 provenance of the Gemma runs:** stated when E8 is reported.

### 11.60 Run status and expected finish times; 2a seed 17 finished (December 9, 2026, 2:15 pm; A6000; no scored comparison yet)

Checked at 2:05 pm PST. Finish times are estimates from measured paces.

**2a seed 17 finished** (`e2a-whole-s17-a6000-1`; restarted 9:45 am, done about 12:50 pm, fetched by watcher 54 at 12:59 pm). Each checkpoint evaluation took about an hour (62, 61 and 57 minutes); training had taken 133 minutes. The final version's selection rule chose the 1,000-update checkpoint:

| Checkpoint | MathGAP | CLUTRR | Mean |
|---|---|---|---|
| **1,000 updates (selected)** | 82.7% | 66.1% | 74.4% |
| 2,000 updates | 78.1% | 70.0% | 74.1% |
| Final (4,000) | 86.3% | 62.0% | 74.1% |

The paired comparison with the per-sentence final version on the same panels (by depth, with truncation, pointing and repair, as recorded in amendment 7(a)) is run once seed 2 is in.

**Peregrine GPU 0** (runs one after another; GPU 1 idle, its window ended at 7 am; nothing on the V100):

| Order | Run | Now | Expected |
|---|---|---|---|
| 1 | Gemma pipeline evaluation (four translator checkpoints) | started 12:50 pm; first checkpoint's translation round in progress for 75 minutes | ~7–11 pm |
| 2 | 2a seed 2 | queued: training (~2.2 h), then 3 checkpoint evaluations (~1 h each) | ~12:30–4:30 am December 10 |
| 3 | Gemma B3-CoT, MathGAP | queued; resumes at step 3 of 6 | ~4–9 am December 10 |
| 4 | Final version seed 3, development scoring | queued; resumes at step 16 of 24 (~3.5 h) | ~7:30 am – 12:30 pm December 10 |

- The Gemma estimate is the least certain: the evaluation writes its generations only when a round ends, so its pace is not yet measurable. The Qwen final version took about 1.4 hours per checkpoint on this GPU; Gemma appears slower. It will be refined after the first checkpoint.
- Watchers fetch the Gemma evaluation (59), 2a seed 2 (54) and the final version's seed 3 (55); the GPU 1 driver fetches the Gemma B3-CoT run.


### 11.61 Run status and expected finish times; Gemma pipeline checkpoint selected; descriptive held-out runs fetched (December 9, 2026, 9:20 pm; A6000 and V100; no scored comparison yet)

Checked at 9:10 pm PST. Finish times are estimates from measured paces.

**Gemma pipeline evaluation finished** (`e8-gemma-eval-a6000-1`; started 12:50 pm, done and fetched by watcher 59 at 6:33 pm, about 1.4 hours per checkpoint). The final version's selection rule (macro accuracy on the development panels) chose the 7,500-update checkpoint:

| Checkpoint | MathGAP | CLUTRR | ProofWriter | MedCalc | MuSiQue | Mean |
|---|---|---|---|---|---|---|
| 2,500 updates | 89.1% | 69.3% | 90.2% | 65.7% | 22.0% | 67.2% |
| 5,000 updates | 90.7% | 75.2% | 96.3% | 70.3% | 24.4% | 71.4% |
| **7,500 updates (selected)** | 93.2% | 79.0% | 96.7% | 68.1% | 23.6% | 72.1% |
| Final (10,000) | 92.4% | 77.6% | 93.4% | 70.4% | 23.6% | 71.5% |

These are development numbers for Gemma 3 1B trained with the final version's recipe. The paired comparisons, against Gemma's whole-question controls (Section 11.58: direct answers 15.3% MathGAP and 15.5% MedCalc, reasoning first 14.6% MedCalc) and against the Qwen final version on the same panels, are not yet run. Gemma B3-CoT on MathGAP is still running (below).

**Descriptive held-out runs on the V100 (all eight done).** These were specified after E10's primary scoring and recorded before any output existed (`experiments/10-unified/specs/e10-descriptive-2026-12-09.json`). They were submitted at about 4:20 pm, finished between 5:06 and 8:03 pm, and were fetched by watcher 60 by 8:28 pm:

| Run | Jobs | Finished |
|---|---|---|
| B3-CoT seed 2 on the held-out formal panels (same commands and limits as seed 17) | MathGAP ×3, CLUTRR + ProofWriter, MedCalc ×2 | 6:36–8:03 pm |
| 2a seed 17 (checkpoint 1,000) on held-out MathGAP and CLUTRR | 2 | 5:06 pm (CLUTRR), 6:32 pm (MathGAP) |

Scoring happens on the Mac, because the answer keys stay in `runs/local/e10-keys`. It has not been run yet. Nothing of ours is running on Expanse now.

**Peregrine GPU 0** (runs one after another; GPU 1 idle since its window ended at 7 am):

| Order | Run | Now | Expected |
|---|---|---|---|
| 1 | 2a seed 2 | training done at 8:34 pm (about 2 hours); evaluating checkpoint 1,000 (1 of 3, about 1 hour each) | ~11:30 pm – 12:15 am December 10 |
| 2 | Gemma B3-CoT, MathGAP | queued; resumes at step 3 of 6 | ~12:30–4:30 am December 10 |
| 3 | Final version seed 3, development scoring | queued; resumes at step 16 of 24 (~3.5 h) | ~4–8:30 am December 10 |

- After 2a seed 2's checkpoint is selected, its held-out MathGAP and CLUTRR jobs go to the V100 in the same form as seed 17's (about 1.5–2.5 hours including the queue). The two-seed development comparison of 2a with the final version runs at the same point.
- Watchers fetch 2a seed 2 (54) and the final version's seed 3 (55). The GPU 1 driver fetches the Gemma B3-CoT run.

### 11.62 Final version's third seed; Gemma 3 1B replicates the formal result; 2a falls behind with depth; held-out system comparisons (December 10, 2026, 3:30 pm; A6000 development and V100 held-out)

Everything queued on December 9 has finished and been fetched. 2a seed 2 chose its 2,000-update checkpoint at 11:30 pm. Gemma B3-CoT MathGAP finished at 2:26 am. The final version's seed 3 finished at 5:37 am.

**1. Final version, third seed (development, A6000; `e2-polarity-s3-1`, selected the final weights).** Source: `experiments/10-unified/results/e2d_three_seed_readout.json` (`e2d_three_seed_readout.py`).

| Task | Seed 17 | Seed 2 | Seed 3 | Rank-32 s17 / s2 | Seed 3 − mean of seeds 17, 2 | Three-seed mean − rank-32 two-seed mean |
|---|---|---|---|---|---|---|
| MathGAP | 94.6% | 88.8% | 87.4% | 46.2 / 56.2% | −4.3 (−5.8 to −2.6) | +39.0 (+36.6 to +41.3) |
| CLUTRR | 84.6% | 86.0% | 85.0% | 83.2 / 86.3% | −0.3 (−2.1 to +1.4) | +0.4 (−0.9 to +1.7) |
| ProofWriter | 97.5% | 99.0% | 96.4% | 97.9 / 97.9% | −1.8 (−2.7 to −1.0) | −0.2 (−0.7 to +0.2) |
| MedCalc | 79.9% | 78.6% | 81.0% | 80.3 / 82.1% | +1.7 (−0.9 to +4.2) | −1.3 (−3.0 to +0.2) |
| MuSiQue | 37.0% | 36.4% | 35.0% | 39.2 / 36.0% | −1.7 (−4.2 to +0.7) | −1.5 (−3.2 to +0.3) |

Held-out wording, sentence accuracy:

| Wording | Seed 17 | Seed 2 | Seed 3 |
|---|---|---|---|
| "would need N more to match" | 99.8% | 99.8% | 99.5% |
| "It would take N more for X to reach Y" (held out) | 99.5% | 98.4% | 95.8% |
| "X must collect N more before catching up with Y" (held out) | 98.2% | 98.7% | **74.9%** |
| "Only with N extra would X tie with Y" (held out) | 97.5% | 95.0% | **81.9%** |
| "lacks" | 97.3% | 91.6% | 95.3% |
| short questions | 91.1% | 86.1% | **44.6%** |

- **The trained wording ("to match") holds for all three seeds, but the transfer to unseen frames does not.** Seed 3 reads two of the three held-out frames at 75–82%, against 95–99% for seeds 17 and 2. The paper's "three frames never trained on are read correctly 95–99.5%" is a two-seed statement and should say so, or be given as a range over three seeds (74.9–99.5%).
- MathGAP's seed spread is now 87.4–94.6%. Seed 3 loses on F2 (69.7% of passages; 46 graph-shape errors) and on short questions.
- Every other task is within 2.5 points of the other seeds. The three-seed mean stays level with the rank-32 version on CLUTRR, ProofWriter, MedCalc and MuSiQue (all intervals include zero) and 39 points ahead on MathGAP. The MuSiQue cost found in Section 11.32 shrinks to −1.5 (−3.2 to +0.3).
- Seed 3 against B3 (A6000): MathGAP +60.3, CLUTRR +22.0, ProofWriter +7.3, MedCalc +65.3 points; every interval is above zero.
- All three seeds get the same result on 82.5–97.0% of questions, depending on the task.

**2. Gemma 3 1B with the final version's recipe (E8, development, A6000).** Source: `experiments/10-unified/results/e8_gemma_readout.json` (`e8_gemma_readout.py`).

| Task | Gemma pipeline (7,500 updates) | Qwen final s17 / s2 | Gemma − Qwen two-seed mean | AURC own score, Gemma / Qwen s17 |
|---|---|---|---|---|
| MathGAP | 93.2% | 94.6 / 88.8% | +1.6 (−0.1 to +3.2) | 0.004 / 0.004 |
| CLUTRR | 79.0% | 84.6 / 86.0% | −6.3 (−8.7 to −3.9) | 0.061 / 0.027 |
| ProofWriter | 96.7% | 97.5 / 99.0% | −1.5 (−2.7 to −0.4) | 0.013 / 0.006 |
| MedCalc | 68.1% | 79.9 / 78.6% | −11.2 (−14.8 to −7.7) | 0.092 / 0.051 |
| MuSiQue | 23.6% | 37.0 / 36.4% | −13.1 (−17.2 to −8.8) | 0.558 / 0.439 |

Gemma's whole-question controls on the same questions (same recipes as Qwen's B3 and B3-CoT):

| Control | Accuracy | Gemma pipeline − control | Notes |
|---|---|---|---|
| B3 direct, MathGAP | 15.3% | +77.9 (+74.6 to +81.0) | |
| B3 direct, MedCalc | 15.5% | +52.6 (+47.4 to +57.3) | |
| B3-CoT, MathGAP | **2.2%** | +91.0 (+89.3 to +92.7) | 60 malformed answers, 34 cut off; 479 output tokens on average |
| B3-CoT, MedCalc | 14.6% | +53.5 (+48.7 to +58.0) | 89 cut off |

- **The headline formal result repeats in a second model family.** Gemma's pipeline beats Gemma's own direct and reasoning-first fine-tunes by 53–91 points on MathGAP and MedCalc. Reasoning fine-tuning does not close the gap for the instruction-tuned 1B either: Qwen's B3-CoT was 4.3% and 21.9%, Gemma's is 2.2% and 14.6%.
- Gemma is as accurate as Qwen on MathGAP and close on ProofWriter, but clearly worse on CLUTRR (−6.3), MedCalc (−11.2) and MuSiQue (−13.1). The recipe was tuned on Qwen, and Gemma ran one seed.
- **Pointing**, the weakest element by the own score, wrong elements found against chance:

  | | MathGAP | CLUTRR | ProofWriter | MedCalc | MuSiQue |
  |---|---|---|---|---|---|
  | Gemma | 95.8% / 3.2% (24) | 75.0% / 29.5% (36) | 26.7% / 10.2% (131; +1.4 to +33.1) | 73.4% / 34.0% (173) | 97.2% / 71.9% (107) |
  | Qwen seed 17 | 77.3% / 3.1% | 57.1% / 17.1% | 68.0% / 12.4% | 67.3% / 31.6% | 85.6% / 61.3% |

  All five Gemma lower bounds are above chance, but ProofWriter is far weaker than Qwen's.
- Not yet run for Gemma: 8-sample self-consistency, P(True) and Learn-then-Test (E8 steps E3/E5), and a second seed. The E8 plan asks for one seed first and a second only if a headline result is close; none is.

**3. 2a, the whole-passage translator, two seeds (development, A6000).** Source: `experiments/10-unified/results/e2a_dev_readout.json` (`e2a_dev_readout.py`). Each seed is paired with the final version of the same seed on the same 960 MathGAP and 900 CLUTRR questions.

| | Seed 17 (1,000 updates) | Seed 2 (2,000 updates) | Two-seed 2a − final version |
|---|---|---|---|
| MathGAP | 82.7% (final version 94.6%) | 79.5% (88.8%) | **−10.6 (−12.6 to −8.6)** |
| CLUTRR | 66.1% (84.6%) | 64.8% (86.0%) | **−19.8 (−22.4 to −17.3)** |

| Stratum | 2a s17 / s2 | Final version s17 / s2 | Two-seed difference | 2a output tokens |
|---|---|---|---|---|
| MathGAP depth 8 | 91.1 / 90.6% | 95.6 / 91.4% | −2.6 (−4.9 to −0.3) | 285 |
| MathGAP depth 16 | 82.0 / 79.7% | 95.1 / 89.3% | −11.3 (−14.2 to −8.5) | 537 |
| MathGAP depth 32 | 67.2 / 56.8% | 91.7 / 82.3% | −25.0 (−30.2 to −20.1) | 1,043 |
| MathGAP wording F0 | 100 / 100% | 99.7 / 100% | +0.2 (0.0 to +0.5) | 517 |
| MathGAP wording F1 | 85.0 / 86.2% | 99.1 / 93.4% | −10.6 (−14.1 to −7.2) | 517 |
| MathGAP wording F2 | 63.1 / 52.2% | 85.0 / 72.8% | −21.2 (−25.6 to −16.7) | 579 |
| CLUTRR short stories | 89.0 / 88.0% | 94.2 / 94.8% | −6.0 (−8.7 to −3.4) | ~77 |
| CLUTRR medium | 66.8 / 67.1% | 84.5 / 86.5% | −18.6 (−22.9 to −14.5) | ~192 |
| CLUTRR long | 37.8 / 34.1% | 73.0 / 74.8% | −38.0 (−43.5 to −32.6) | ~368 |

- **Translating one sentence at a time earns its cost on long and reworded passages.** With the same executor and solver, the whole-passage translator is level on the plainest wording (F0) and nearly level at depth 8. It falls 25 points behind at depth 32 and 38 points behind on the longest CLUTRR stories.
- **This is not truncation.** No MathGAP output reached the cap and one CLUTRR output did. Malformed outputs are rare (0–5 per seed and task). The losses are wrong or missing lines, which show up as graph-shape errors and broken chains (CLUTRR "no chain" 260–290 against 111–119).
- **It is length extrapolation and wording together.** The longest training target was 189 tokens. Depth 8 outputs already average 285 tokens and lose only 2.6 points, while wording F2 at the same length loses more. So the honest claim is: on outputs 3–7 times longer than the training targets, and on reworded comparisons, sentence-level translation holds up and whole-passage translation does not.
- Ranking: 2a's own-score AURC is 2–4 times worse (MathGAP 0.023/0.032 against 0.004/0.013; CLUTRR 0.082/0.088 against 0.027/0.023). Time per question is about the same on the A6000.

**4. Held-out (E10 panels, V100; descriptive).**

*4a. Endpoint 3b on the formal tasks, computed now.* The freeze receipt lists it as a descriptive comparison: B3 direct (two seeds), B3-CoT on its whole output (seed 17, plus seed 2 from the run recorded on December 9) and B5. Until now only MuSiQue's 3b (Section 11.51) and the code-only control had been computed. Source: `experiments/10-unified/results/e10_formal_systems.json` (`e10_formal_systems.py`; B3-CoT shards merged without keys into `runs/local/e10-b3cot-merged-s{17,2}`).

| Task (n) | Final version s17 / s2 | B3 s17 / s2 | B3-CoT s17 / s2 | B5 s17 / s2 | Final − B3 | Final − B3-CoT | Final − B5 |
|---|---|---|---|---|---|---|---|
| MathGAP (1,280) | 88.8 / 81.9% | 24.2 / 29.2% | 3.3 / 3.0% | 89.0 / 82.0% | +58.6 (+53.8 to +63.5) | +82.2 (+79.9 to +84.4) | −0.2 (−0.4 to 0.0) |
| CLUTRR (1,800) | 84.6 / 83.3% | 62.7 / 64.8% | 54.2 / 56.8% | 83.3 / 82.5% | +20.2 (+17.8 to +22.6) | +28.4 (+26.1 to +30.9) | +1.1 (+0.6 to +1.6) |
| ProofWriter (8,008) | 96.3 / 95.7% | 89.8 / 90.1% | 88.6 / 86.9% | 95.0 / 95.2% | +6.0 (+4.8 to +7.2) | +8.2 (+7.0 to +9.5) | +0.9 (+0.4 to +1.5) |
| MedCalc (1,100) | 78.1 / 76.9% | 13.0 / 14.7% | 20.0 / 22.7% | 77.6 / 76.4% | +63.6 (+60.7 to +66.3) | +56.1 (+53.3 to +58.8) | +0.5 (+0.1 to +1.0) |

Differences are two-seed means of each system, paired by question, with 95% group-bootstrap intervals.

- **The development margins over the whole-question fine-tunes hold on held-out data**, for both seeds of every system. B3-CoT's two seeds are 2–3 points apart on CLUTRR, ProofWriter and MedCalc and identical on MathGAP.
- **Ranking (AURC over all questions):**

  | System | MathGAP | CLUTRR | ProofWriter | MedCalc |
  |---|---|---|---|---|
  | Final version | 0.014–0.038 | 0.030–0.034 | 0.014–0.015 | 0.053–0.055 |
  | B3 | 0.67–0.68 | 0.22–0.24 | 0.022–0.024 | 0.82–0.84 |
  | B3-CoT | 0.91–0.92 | 0.20–0.22 | 0.035–0.038 | 0.57–0.60 |

  Among answered items, B3 ranks ProofWriter better (AUROC 0.85 against 0.72–0.77), as on development. **Risk at 50% coverage:** the final version 0.4–2.3%, against 20–94% for B3 and B3-CoT except on ProofWriter (1.0–1.5%).
- **The archived B5 (formal translation only, whole-translation rejection) is level with the final version on MathGAP and 0.5–1.1 points behind elsewhere**, the same picture as development (Section 11.29). The learned fallback adds about a point.
- Time per question on the V100: the final version 1.5–5.0 s, B3 0.05–0.17 s, B3-CoT 0.7–21.7 s.

*4b. 2a seed 17 on held-out MathGAP and CLUTRR (amendment 7(a)'s comparison).* Source: `experiments/10-unified/results/e10_e2a_readout.json` (`e10_e2a_readout.py`). Seed 2's held-out jobs were submitted at 3:02 pm on December 10 (Expanse 56371080 and 56371170, recorded in `specs/e10-descriptive-e2a-s2-2026-12-10.json` before any output existed). The CLUTRR job id was recorded by hand after an sbatch transport error.

| | 2a s17 | Final version s17 | 2a − final version |
|---|---|---|---|
| MathGAP | 75.2% | 88.8% | −13.7 (−16.9 to −10.6) |
| depth 8 / 16 / 32 | 87.5 / 72.9 / 55.1% | 93.6 / 87.9 / 81.2% | −6.1 / −15.0 / −26.2 |
| wording F1 / F2 | 86.7 / 63.6% | 99.4 / 78.3% | −12.7 / −14.7 |
| CLUTRR | 66.7% | 84.6% | −17.9 (−20.1 to −15.7) |
| short / medium / long stories | 87.1 / 66.5 / 41.3% | 92.8 / 85.7 / 73.2% | −5.7 / −19.2 / −31.9 |

- The held-out result matches development: same size, same growth with depth and length, no truncation on MathGAP and 3 cut-off outputs on CLUTRR.
- **Own-score AURC:** 0.055 against 0.014 (MathGAP), 0.089 against 0.034 (CLUTRR).
- **Correct pointers per total failure:**

  | | MathGAP | CLUTRR |
  |---|---|---|
  | 2a, own score | 0.38 | 0.11 |
  | Final version, own score | 0.47 | 0.11 |
  | Final version, frozen cross-scored pointer | 0.44 | 0.13 |

  2a fails more than twice as often: 318 against 143 failures on MathGAP, 600 against 277 on CLUTRR.
- Generation time on the V100: 2a 2.3 / 1.1 s per question, the final version 4.9 / 1.8 s.

**Paper changes (made December 10, 3:25 pm; main text still ends on page 8):**
1. The polarity-fix sentence, for the third seed.
2. A Gemma sentence: the formal advantage over whole-question fine-tuning repeats in a second model family, with Gemma weaker on CLUTRR, MedCalc and MuSiQue.
3. The 2a result, as the answer to "why translate per sentence": level on short and plain passages, 10–20 points behind over two seeds, growing to 25–38 points on the deepest and longest, not from truncation.
4. Held-out 3b numbers, so the B3 and B3-CoT margins in Table 1 can be quoted as held-out, not only development.

In the paper, the wording-fix heading now reads "transfer to unseen frames varies by seed", with the third seed's 74.9% and 81.9%. The fair-bar paragraph quotes the held-out margins and the Gemma comparison. A new Analysis paragraph covers 2a. Scope now names Gemma's one seed and its 6–13-point deficits and drops "is being tested". New appendices: whole-passage translation (Table 8), Gemma 3 1B (Table 9) and held-out system comparisons (Table 10), plus a third-seed paragraph. To make room, the post-hoc gating and abstention limits moved to the formal-only appendix, and the development B3-CoT AURC sentence was replaced by the held-out one.

After a third review (December 10, about 3:45 pm; checked point by point in `NEXT_STEP_FEEDBACK_DRAFT.md` Section 2c), five more changes. (1) Appendix K wrongly said every Gemma run used one A6000. The translator was trained on an A40, the solver and controls on the A6000, and every evaluation ran on the A6000; this is fixed. (2) Seed 3's reworded MathGAP passages are added: 75.0% (F1) and 54.1% (F2), against 92.5% and 69.7% on the base wordings. (3) 2a's pointer is as good per eligible failure (0.78 and 0.66, against 0.74 and 0.54); what it loses is accuracy and ranking. (4) Scope now says the reasoning-trained baselines have two seeds on held-out formal data. (5) In `e10_formal_systems.py`, single-seed B5, B3 and B3-CoT differences against the final version's two-seed mean were replaced by same-seed pairs. MathGAP final − B5 is −0.2 for each seed; no reported number changes.

**Runs.** 2a seed 2 on held-out MathGAP and CLUTRR is running on the V100 (both started about 3:10 pm, done about 3:45–4:05 pm; watcher 61). Nothing else is running or queued, and the A6000 is idle.

### 11.63 Run status and expected finish times: the final version's third seed on held-out panels, Gemma self-consistency, and the 2a seed-2 resubmissions (December 10, 2026, 4:30 pm; V100 and A6000; no new scored results)

Checked at 4:26 pm PST. Two runs from FUTURE_EXPERIMENTS were scheduled at the user's request (items 2d and 2e). Finish times are estimates from measured paces.

**V100 (Expanse):**

| Run | Jobs | Now | Expected |
|---|---|---|---|
| Final version, seed 3, held-out panels (descriptive; `e10-1g-hybrid-s3-{rules,qh,kc}`) | 56372274, 56372284, 56372290 (limits 0:40, 1:40, 2:05) | queued since 4:05 pm (priority) | 23, 79 and 102 minutes once started (seed 17's times); **~6–9 pm** if they start within 1–2 hours |
| 2a seed 2, held-out CLUTRR (`e10-e2a-s2-kinship`) | 56372303 (2:30) | cut off at its 1:00 limit at 4:10 pm, resubmitted | **~6–8 pm** |
| 2a seed 2, held-out MathGAP (`e10-e2a-s2-quantity`) | 56372430 (3:00) | cut off at its 1:15 limit at 4:25 pm, resubmitted | **~7–9 pm** |

- **Seed 3** runs exactly the commands of seeds 17 and 2; only the translator differs from seed 17's jobs. Seed 2 is the cross-scoring peer. The plan and hashes were recorded before any output in `experiments/10-unified/specs/e10-descriptive-s3-2026-12-10.json`. It is descriptive and outside the Holm family. Seed 3 has no certified cutoff, so there is no endpoint-5 analogue.
- **2a seed 2.** Both jobs ran together on one node (exp-4-59) and were much slower than seed 17's 34 and 46 minutes. The step keeps no partial progress, so both restart from the beginning. Their limits were raised in the run's job script (`expanse start` reuses it).
- Watchers: 61 (2a seed 2) and 62 (seed 3 and Gemma) fetch each run when it finishes. Scoring follows on the Mac, where the answer keys stay.

**A6000 GPU 0 (Peregrine):**

| Run | Now | Expected |
|---|---|---|
| Gemma 3 1B, 8-sample self-consistency and P(True) on the pipeline's fixed development answers (`e8-gemma-sc-a6000-1`; checkpoint 7,500; five tasks, fastest first) | started 4:10 pm; step 1 of 5 (ProofWriter) | ProofWriter ~4:45 pm, MuSiQue ~5:30 pm, MedCalc ~6:40 pm, CLUTRR ~9:30 pm, MathGAP **~3:30–5 am December 11** |

- It follows the Qwen E3 protocol with Gemma's config. The code is an E8 overlay of `e3_uncertainty_pilot.py`: it adds `--config` and `--model`, and its summary covers only the scores a one-seed run has. It was smoke-tested on the Mac, where the test caught a summary crash that would have stopped the run after its first task.
- Learn-then-Test for Gemma follows on the Mac from the same outputs.
- GPU 1 is idle and not ours to use without asking. The A6000 temp folder holds about 38.8 of its 40 GB budget; seed 3's development copy is still on the server and can be cleaned.

**Also fixed:** `e10_e2a_readout.py` labelled MathGAP's held-out "P" passages as pronoun variants. They are the passages reworded into the three held-out polarity frames (`data/e10/mathgap-frames`), and they are now labelled as such. On them, 2a seed 17 trails by 15.5 points (−19.2 to −12.0), against 11.9 on the base wordings. No number in the paper or Section 11.62 used that label.
