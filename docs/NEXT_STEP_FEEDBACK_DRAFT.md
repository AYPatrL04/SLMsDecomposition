# Merged Research & Experiment Plan (ICML Framing)

**Date:** December 2, 2026 (merges `SLMsDecomposition` Parts 1–10 with teammate's `REVISED_PROPOSAL_METHODOLOGY_RESULTS.md`)  
**Status:** Unified research narrative, methodological adjustments after Dec 2 `U1`/`U2`/MuSiQue runs, and concrete pre-`U3` experiment plan.

This document synthesizes both project tracks—(1) the multi-task `SLMsDecomposition` pipeline (`docs/REPORT.md` §§1–11.24) and (2) the controlled world-transition feasibility & representation/verdict study (`docs/REVISED_PROPOSAL_METHODOLOGY_RESULTS.md`)—into a single ICML-competitive research plan. Every plan adjustment below is driven directly by the December 2 results (`u1-v100-eval-1`, `u1-mathgap-uncapped-1`, `u2-cross-comparison.json`, `u1-musique-retrieval-dev-1`, `u1-musique-hop-controls-dev-1`, and `world-transition-feasibility-2026-12-02`).

---

## 1. What the December 2 Results Changed (Plan Adjustments)

The latest runs in `REPORT.md` §11.23–11.24 were mostly consistent with our expectations, **with four concrete empirical results that require specific adjustments to the plan before `U3`**:

1. **Two-seed 0.8B cross-scoring (`Lb_0.8b`) decisively beat both trained 0.8B verifiers (`V-synth`, `V-real`) — drop discrete LM judges from the main method.**
   - In `U2` (V100 job `56192735`), `Lb_0.8b` had the **highest AUROC at every single boundary**, including **0.845** on aligned MuSiQue reads vs. **0.699** (`V-synth`) and **0.703** (`V-real`).
   - `Lb_0.8b` beat `V-synth` and `V-real` in case-level AURC on 4/5 tasks (CLUTRR 0.089 vs 0.124, MedCalc 0.077 vs 0.100, MuSiQue 0.456 vs 0.496/0.515, ProofWriter tie at 0.0125). On MathGAP, `V-synth` had lower case-level AURC (0.192 vs 0.219), but `Lb_0.8b` was **2× better at pointing** (42.9% vs 21.1%) and faster in batch wall-time (1.85s vs 2.04s per item).
   - On formal-neural ProofWriter, `V-synth` catastrophically inverted (**AUROC 0.001**), scoring 16 empty-value failures *higher* than 1,190 valid steps.
   - Combined with teammate's independent finding that a trained 0.8B discrete 3-way judge accepted **207/207** valid claims (all 7 wrong ones) and frozen 0.8B/4B judges collapsed coverage to 1/32 and 0/32, **we now have double independent replication that discrete/Yes-No 0.8B verifiers fail while continuous two-seed cross-scoring (`Lb_0.8b`) works.**
   - *Plan change:* Promote **Tier-0 Code + Two-Seed 0.8B Cross-Scoring (`Lb_0.8b`)** to the primary verification method. Demote `V-synth`, `V-real`, and discrete judges to negative baselines. (Do not waste more GPU time fixing `V-real` mining unless `Lb_0.8b` fails a specific requirement.)

2. **Widening MuSiQue retrieval from top-10 to all 20 paragraphs does not help — drop it as a retry mechanism.**
   - On A6000 (predicted decompositions), all 20 paragraphs gave 39.4% vs 38.0% (+1.4 pts, 95% CI `[−1.0, +4.0]`, NS) at **+86% input tokens** and **+35% wall time**. On V100 (gold decompositions), all 20 gave **44.2%** vs **44.4%** for top-10.
   - *Plan change:* Remove "widen retrieval to all 20 paragraphs" from the retry policy. Keep top-10 lexical filtering.

3. **MuSiQue's real bottleneck is bridge propagation (+11.8 pts) and decomposition (+5.6 pts) — and MuSiQue `own P` fails to rank.**
   - Exact V100 oracle cascade (`u1-musique-hop-controls-dev-1`):
     - Predicted decomp + generated bridges (top-10): **38.8% EM**
     - + Gold decomposition: **44.4% EM** (**+5.6 pts**, CI `[+2.2, +9.4]`)
     - + Gold bridge answers: **56.2% EM** (**+11.8 pts**, CI `[+9.0, +15.0]`, **+10.2 pts above frozen 4B CoT's 46.0%!**; support recall rises 91.5% $\to$ 96.0%)
     - + Guaranteed gold paragraph: **57.2% EM** (+1.0 pt; single-hop read F1 $\ge 0.8$ = **67.1%**)
   - Meanwhile, at the 10% dev-calibrated error threshold, all U2 methods answered **0–1 of 200** MuSiQue items (coverage collapses when base error is >60%), and `own P` got AURC 0.477 vs 0.427 final-step-only.
   - *Plan change:* Attack MuSiQue accuracy **before** `U3` by (a) increasing MuSiQue training capacity/data (uncap 8k + MLP LoRA targets / 2–3 epochs) to lift single-hop reading from 67% toward 80%+ and improve decomposition, and (b) leveraging `Lb_0.8b`'s **0.845 AUROC** on aligned hops for **two-seed hop selection / localized `R2` hop cascade** (replacing blind retry or retrieval widening).

4. **MathGAP's −29.5 pt drop in `U1` is cross-task interference on held-out loose wordings (not the 8k cap), and `U1` macro selection hurt MuSiQue (−4.2 pts).**
   - Uncapping MathGAP (`u1-mathgap-uncapped-1`) gave **0.0 gain** (46.8% vs 46.8%), while flipping CLUTRR by +7.3 pts. The unified translator flipped `"X would need N more to match Y"` **797 times** vs **129** for task-specific 0.8B.
   - Macro checkpoint selection (`ck3000/ck1000`) sacrificed 4.2 EM on MuSiQue (38.8% $\to$ 34.6%) to partially rescue MathGAP (46.7% $\to$ 54.8%).
   - *Plan change:* Directly combine **teammate's literal action-field IR / target-only scope insight** (which eliminates sign/actor inversion at the representation level!) with a clean **Capacity vs. Modularity comparison**: higher-capacity unified LoRA (`r=32/64` + MLP targets) vs. **Shared 0.8B Base + Per-Task LoRA Adapters** (keeping the exact same unified IR, graph builder, and sub-1B deployment footprint).

---

## 2. Unified ICML Narrative (Merging Both Tracks to Maximize Novelty)

By merging `SLMsDecomposition` (5 diverse tasks, unified hybrid DAG, continuous cross-scoring, pre-registered fresh splits) with teammate's controlled study (representation × scope interactions, literal vs. canonical fidelity, autoregressive draft-copying & discrete-judge failure audits, 116-paper related-work map), we get a cohesive, high-novelty ICML paper that neither track achieves alone:

> **Title Concept:** *Constructive Hybrid-Graph Decomposition and Two-Boundary Risk Control for Sub-1B Reasoning: Why Local Representation and Cross-Scoring Beat Self-Review and Learned Judges*

### Four Tightly Linked ICML Contributions

1. **Constructive Hybrid-Graph Decomposition for Sub-1B Models (vs. CGRiC [ICML 2026], Logic-LM++, VFR-LLM).**
   - Post-hoc claim-graph certification (**CGRiC**, ICML 2026) fails at 0.8B because end-to-end generation collapses before any graph can be extracted (e.g., 1.6% MathGAP D16, 16–20% MuSiQue, 7/32 teammate count panel).
   - Formal-only neuro-symbolic pipelines (**Logic-LM++**, **VFR-LLM**, **PAL**) cannot handle open-ended non-formal steps.
   - We present one unified typed IR (`unified.py`) and deterministic DAG builder spanning **5 task families**—both formal executable nodes (`quantity`, `kinship`, `rules`, `calculator`) and non-formal neural nodes (`read` hops)—proving where code execution is mandatory (e.g., kinship composition +30.7 pts over neural execution) and where a trained 0.8B solver excels.

2. **Interface × Scope Laws for Sub-1B Local Semantic Translation (Integrating Teammate's Core Finding).**
   - Teammate's controlled factorial (`REVISED_PROPOSAL` §7.2) established a sharp interaction between **Representation** (canonical equation vs. literal action fields), **Context Scope** (target-only vs. window), and **Adaptation** (`F08At` target-only equations: **32/32** vs `5/32` windowed; frozen 4B actions: `30/32` windowed vs `17/32` target-only; literal vs. canonical fidelity exposing silent error cancellation).
   - Applying **literal action-field extraction** (model extracts `{actor, verb, amount, other}`, code performs algebraic sign inversion) directly to MathGAP F1/F2 loose wordings tests whether representation choice solves the exact cross-task interference bottleneck (`"X would need N more to match Y"`) that extra data failed to fix.

3. **Double-Replicated Empirical Disproof of 0.8B Self-Critique, Discrete Judges, and Draft-Conditioned Repair (High-Value Negative Science).**
   - Across two independent codebases, datasets, and hardware stacks, we show **why** common LLM verification/repair recipes fail under 1B parameters:
     - **Self-review & source review damage correct outputs:** `R` near-random (`SBD2`); teammate's source review repaired **0** errors and damaged **9** correct relations (26/32 $\to$ 19/32); weaker reviewers in `G1`/`TR1` damaged 122–183 graphs.
     - **Discrete / Yes-No 0.8B judges collapse:** Teammate's trained 0.8B judge accepted **207/207** valid claims (all 7 wrong ones); frozen 0.8B/4B judges rejected 128–152/200 correct claims; `Vpw` dropped from 0.998 (synth) to 0.823 (real); `V-synth` hit 0.0002 train loss, inverted to **0.001 AUROC** on failed neural ProofWriter steps, and lost to cross-scoring at every boundary.
     - **Candidate-conditioned revision suffers from autoregressive copying:** Teammate's crossed updater copied **124/128** wrong drafts even under explicit repair supervision; `TR1` resampling gained only +1.1 pts on confident 0.8B errors.
   - *Related-work tie-in:* Complements [When Small Models Are Right for Wrong Reasons](https://arxiv.org/abs/2601.00513) (2026) and [F02 Self-Verification Limitations](https://proceedings.iclr.cc/paper_files/paper/2025/file/f3c5e56274140e0420baa3916c529210-Paper-Conference.pdf) (ICLR 2025), while pinpointing the exact operational remedy.

4. **Two-Boundary Compositional Risk Control via Tier-0 Code + Two-Seed 0.8B Cross-Scoring (`Lb_0.8b`), Localized Cascade, and Faithful Partial-DAG Early Stopping.**
   - Decomposes active-path risk $\pi(G)$ cleanly into **Boundary 1 (Translation/Grounding)** and **Boundary 2 (Child-Step Execution)**:
     $$\hat{R}(\pi(G)) = 1 - \prod_{e \in \pi(G)} (1 - \hat{r}_{\text{tr}}(e)) \prod_{v \in \pi(G)} (1 - \hat{r}_{\text{step}}(v))$$
     with $\hat{r}_{\text{step}}(v) = 0$ whenever Tier-0 code certifies/executes a formal node, and calibrated two-seed cross-scoring (`Lb_0.8b`) scoring semantic translation edges and non-formal `read` hops (**0.845 AUROC** on MuSiQue reads, **0.90–0.99** on formal translations).
   - Drives **(i) diagnostic-guided structural retry** (code errors only), **(ii) `Lb_0.8b`-guided localized candidate cascade (`R2`)** on uncertain sentences/bridge hops (avoiding autoregressive draft-copying by generating fresh candidates rather than editing a wrong draft!), and **(iii) topological early stopping** emitting a causally faithful partial DAG + weakest-node pointer whenever $\hat{R}(\pi_{\le t}) > \delta$.

### Novelty Positioning Against Closest Prior Work

| Dimension | **Logic-LM++** (2024) | **VFR-LLM** (2026) | **GoV** (AAAI 2026) | **CGRiC** (ICML 2026) | **Merged Plan (Ours)** |
|---|---|---|---|---|---|
| **Model regime** | Frontier LLM | Local 4B (prompted) | Large LLM | Large LLM (post-hoc) | **Strictly sub-1B (0.8B LoRA)** |
| **DAG construction** | Pre-solve formal | Pre-solve constraints | Post-hoc on CoT | Post-hoc claim graph from $y$ | **Constructive pre-solve hybrid DAG** |
| **Non-formal steps** | No | No | Verification only | Verification only | **Yes (neural `read` hops + code formal nodes)** |
| **Representation study** | Fixed FOL/LP | Fixed finite-domain | Free text | Observable spans | **Controlled Equation vs. Action × Scope factorial** |
| **Verification mechanism** | Pairwise LLM refine | Symbolic diagnostics | Multi-granular LLM | External verifier + info-lift | **Tier-0 code + Two-seed 0.8B `Lb_0.8b`** (plus empirical disproof of discrete 0.8B judges) |
| **Intervention & Stopping** | Self-refine + backtrack | Symbolic repair | None | Local repair or full abstain | **Fresh-candidate `R2` cascade + topological early stopping emitting verified partial DAG** |
| **Audit & Rigor** | Standard benchmarks | 2 small synthetic sets | Standard benchmarks | Calibrated risk–coverage | **5 benchmarks + paired-world micro-audit + pre-registered fresh `U3` + literal/canonical & repair/damage accounting** |

*(Leverage teammate's 116-paper Appendix A in `REVISED_PROPOSAL_METHODOLOGY_RESULTS.md` directly for the paper's Related Work section, explicitly contrasting with PAL, LINC, ARCHER, LEAD, SCoRe, REFINER, SSV, COVER, SAFE, Neuro-symbolic PRM, and CGRiC.)*

---

## 3. Concrete Pre-`U3` Experiments (Closing Gates 1 & 2)

Do **not** freeze or spend `U3` holdout splits yet. Run **three tightly scoped dev experiments** to clear Gates 1 & 2 first:

### Experiment P1: Solve MathGAP Loose-Wording Interference (Gate 1) — Merging Teammate's Representation Insight
Test three targeted levers on MathGAP dev (960 items: F0, F1, F2) + the 4 other tasks (same GPU type, matched budget):
1. **Action-field IR for `quantity` (from teammate §4.2):** Instead of asking the 0.8B translator to mentally invert `"X would need N more to match Y"` directly into signed equations, emit literal action/comparison fields `{subject, target, relation_verb, amount, unit}` and let Tier-0 code normalize the sign. Score **both** literal field fidelity and canonical relation fidelity (per teammate §4.2).
2. **Higher-capacity Unified LoRA (`U1+`):** Upgrade `configs/unified-translator.yaml` from `rank=16`, attention-only (`q/k/v/o_proj`), 1 epoch to **`rank=32` or `64` + MLP targets (`gate_proj, up_proj, down_proj`)**, 2 epochs, balanced task sampling (so one task doesn't overwrite another's gradients late in the epoch).
3. **Modular Control — Shared 0.8B Base + Per-Task LoRA Adapters:** Compare `U1+` (one adapter) against one frozen 0.8B base + 5 tiny task-specific LoRA adapters (~10–20 MB each) feeding the exact same unified IR/DAG/risk controller.
- **Decision rule:** If `U1+` (with or without action-field IR) restores MathGAP to $\ge 82\%$ without hurting CLUTRR/ProofWriter/MedCalc/MuSiQue, keep one unified adapter; otherwise adopt **Shared 0.8B + Per-Task LoRA** as the primary arm and report the shared-adapter interference curve as a clean multi-task capacity finding.

### Experiment P2: Push MuSiQue Past Frozen 4B CoT's 46.0% EM (Gate 2 — Critical ICML Hero Test)
Directly targets the two proven bottlenecks from `u1-musique-hop-controls-dev-1` (**+5.6** decomposition, **+11.8** bridge propagation, **67.1%** single-hop reading):
1. **Remove the 8,000 cap & boost LoRA capacity for MuSiQue:** Train on all ~20k answerable MuSiQue decompositions and all ~45k+ training hops (with `q/k/v/o` + MLP targets, 2 epochs) using two seeds (Seed 1 & Seed 2) so `Lb_0.8b` is available out of the box.
2. **Test `Lb_0.8b`-guided Hop Cascade (no draft editing, no retrieval widening):** Because `Lb_0.8b` already achieved **0.845 AUROC** on aligned MuSiQue reads:
   - Run Seed 1 & Seed 2 greedy (or sample $K=4$ candidates only when `Lb_0.8b` falls below a dev threshold $\tau_{\text{hop}}$) at each hop and pick the highest-`Lb_0.8b` candidate *before* passing the bridge string to the next hop.
   - Measure: (a) single-hop F1 uplift (target: 67.1% $\to$ ~78%+), (b) chained EM (target: **>46.0% EM**, decisively beating frozen 4B CoT), (c) **repair vs. damage** counts per hop and per question (teammate §6.3 discipline), and (d) whether higher base accuracy unlocks non-zero coverage at $\delta \in \{0.10, 0.20\}$ and beats final-step AURC!
3. **Same-data Whole-Question 0.8B SFT Control (`B3`):** Train a matched-budget 0.8B whole-question CoT/direct baseline on MuSiQue (and teammate's matched whole-question control on the count grammar) to isolate the exact gain of constructive DAG decomposition over matched supervised fine-tuning.

### Experiment P3: Representation × Scope & Calibration Audit (Connecting Both Tracks Directly)
1. **Cross-task Scope × Interface check:** On teammate's controlled paired-world generator (expanded beyond 32 items to a properly powered fresh panel, e.g., $\ge 128$ paired worlds, and harder depths/loose wordings where frozen 4B is *not* at 100% ceiling), add **two-seed `Lb_0.8b` continuous scoring + risk–coverage** right next to the existing `J0–J7` discrete judge ablations. This proves in the *exact same controlled micro-benchmark* that continuous cross-scoring succeeds where discrete 0.8B judges accepted 207/207.
2. **Optional Cross-Dataset Non-Formal Generalization (`U3` stretch):** Evaluate the trained MuSiQue `hop` pipeline (or fine-tuned on the same `hop` IR) on **2WikiMultiHopQA** or **HotpotQA** so the non-formal claim does not rest on MuSiQue alone.

---

## 4. Final `U3` Pre-Registered Evaluation Matrix (After P1–P3 Pass)

### Table A: System & Baseline Comparisons (All 5 Task Families)
- **B1:** Frozen 0.8B Direct / CoT
- **B2:** Frozen 4B CoT (**primary size bar**)
- **B3:** Matched-budget Whole-Question 0.8B SFT (addresses teammate §8 gap)
- **B4:** CGRiC-style Post-Hoc Claim DAG on B2 / B3 (direct ICML 2026 comparator)
- **B5:** Formal-only self-refine baseline (Logic-LM++ / VFR-LLM style; N/A on MuSiQue)
- **Ours-Hybrid:** 0.8B Translator + Tier-0 Code (`formal: True`) + 0.8B Solver (`formal: False`) + Two-Seed `Lb_0.8b` Cascade & Topological Early Stopping
- **Ours-Neural (ablation):** 0.8B Solver on all nodes + Tier-0 `C` certification (shows where neural matches code—MathGAP/ProofWriter—and where code is strictly needed—CLUTRR kinship)

### Table B: Verification & Intervention Ablation (Identical Candidate Banks + Closed-Loop Utility)
1. Final-step `P` only (atomic baseline)
2. Tier-0 Code only (`K1–K4`, `C`)
3. Tier-0 + Own `P`
4. Tier-0 + Self-Review / Source Review (`R`) — *negative control*
5. Tier-0 + Discrete / Yes-No Trained 0.8B Verifier (`V-synth`, `V-real`, 3-way judge) — *negative control*
6. **Tier-0 + Two-Seed 0.8B Cross-Scoring (`Lb_0.8b`)** — *primary signal*
7. **Full System:** Tier-0 + `Lb_0.8b` + Diagnostic Structural Retry + Localized Fresh-Candidate `R2` Cascade + Calibrated Topological Early Stopping

### Table C: Unified Audit, Fidelity & Explainability Metrics (Merging Both Tracks' Standards)
- **Fidelity hierarchy:** literal extraction accuracy, canonical relation accuracy, all-intermediate-state joint accuracy, and final answer accuracy (catching silent error cancellation).
- **Intervention accounting:** natural source/hop **repair vs. damage** counts and complete-problem gains vs. losses (never accept a policy that damages more than it repairs).
- **Risk–coverage & calibration:** AURC, ECE, and empirical error vs. coverage at pre-registered target risks $\delta \in \{0.05, 0.10, 0.20\}$ on fresh unseen splits.
- **Explainability & early stopping:** Causal faithfulness by on-path vs. off-path intervention (0% off-path flip), Pointing@1 (vs. random chance), Oracle One-Step Repair Uplift, and compute/steps saved by topological early stopping.
- **Strict statistical & cost discipline:** Problem-group / whole-world bootstrapping (resampling paired worlds & ProofWriter theories as units), multiple training seeds, honest full-coverage denominators (including `no_chain`, `bad_reference`, and caps), and full standalone token/call/latency accounting (including cross-scoring and retries, compared on one GPU type per table).

---

## 5. Updated ICML Go / No-Go Decision Gates

| Gate | Target Condition | Current Status (Dec 2) | Next Action |
|---|---|---|---|
| **Gate 1: Multi-Task / MathGAP Fidelity** | MathGAP F1/F2 restored to task-specific level ($\ge 82\%$) with zero regression on CLUTRR/ProofWriter/MedCalc. | **Red** (54.8% unified vs 84.3% task-specific due to F1/F2 interference). | Run **Experiment P1** (Action-field IR + higher-rank MLP LoRA vs. Shared-0.8B + Per-Task LoRA). |
| **Gate 2: Non-Formal Hero Win (MuSiQue)** | 0.8B pipeline **decisively beats frozen 4B CoT (46.0% EM)** on MuSiQue AND achieves meaningful coverage at $\delta \in \{0.10, 0.20\}$ with AURC beating final-step-only. | **Red/Amber** (38.8% EM vs 46.0% frozen 4B; 0% coverage at $\delta=0.10$; *but* gold bridges = 56.2% and `Lb_0.8b` hop AUROC = **0.845**!). | Run **Experiment P2** (uncapped MuSiQue + MLP LoRA + two-seed `Lb_0.8b` hop cascade). |
| **Gate 3: Verification Frontier Established** | Clean head-to-head proof that Tier-0 + `Lb_0.8b` dominates self-review, discrete 3-way judges, and Yes/No `V-synth`/`V-real` across formal + non-formal tasks. | **Green** (`U2` job `56192735` + teammate's §7.4 already confirm this!). | Fold `Lb_0.8b` into teammate's micro-panel (**P3**) and re-verify on the stronger P1/P2 models. |
| **Gate 4: Pre-Registered Fresh `U3`** | Frozen SHA-256 protocol on unseen test splits confirming accuracy, empirical risk $\le \delta$, pointing, and matched-budget cost advantage over 4B CoT & CGRiC-style post-hoc. | **Pending** (correctly held until Gates 1–2 are green). | Freeze `U3` only after P1 and P2 pass on dev. |

---

## 6. Teammate Alignment Checklist

1. **Agree on the merged ICML storyline (§2):** Are we aligned on merging both tracks into one paper (*Constructive Hybrid-Graph Decomposition + Interface/Scope Laws + Double-Replicated Failure of 0.8B Discrete Judges/Repair + Two-Seed `Lb_0.8b` Risk Control*), dropping draft-conditioned `KEEP/REVISE` repair as a main system requirement?
2. **Test the Action-Field IR on MathGAP F1/F2 (P1):** Can we port teammate's literal `{actor, verb, amount, other}` schema into `unified.py`'s `quantity` translator to directly attack the 797 `"X would need N more to match Y"` flips?
3. **Architecture choice for the main paper (P1):** If `rank=32/64` + MLP unified LoRA still trails per-task LoRA on MathGAP/MuSiQue, are we happy positioning **Shared frozen 0.8B backbone + lightweight per-task LoRA adapters + one unified IR/DAG/risk controller** as the primary architecture (with single-adapter multi-task LoRA as the capacity-interference ablation)?
4. **MuSiQue Gate 2 push (P2):** Prioritize uncapped MuSiQue training + two-seed `Lb_0.8b` hop cascade immediately—this single win (>46.0% EM on MuSiQue + calibrated risk–coverage) is the #1 determinant of ICML acceptance.

---

## Source Pointers

- `SLMsDecomposition` full results & summary: [`docs/REPORT.md`](REPORT.md) (§§11.20–11.24), [`docs/SUMMARY.md`](SUMMARY.md)
- Teammate's feasibility study & 116-paper related-work map: [`docs/REVISED_PROPOSAL_METHODOLOGY_RESULTS.md`](REVISED_PROPOSAL_METHODOLOGY_RESULTS.md)
- Experiment plan (Parts 1–10, §§46–47): [`docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md`](LEARNED_PIPELINE_EXPERIMENT_PLAN.md)
- Unified IR, graph builder & executor: [`src/slm_decomposition/unified.py`](../src/slm_decomposition/unified.py)
- Dec 2 key diagnostics: `experiments/10-unified/results/u2-cross-comparison.json`, `experiments/10-unified/results/u1-hops-misses.json`, `experiments/10-unified/results/u2-mining-audit.json`, `runs/v100/u1-musique-hop-controls-dev-1/out/controls/comparison.json`, `runs/a6000/u1-musique-retrieval-dev-1/out/comparison.json`
