# Component Ladder: Analysis Specification

**Drafted:** November 22, 2026 (phase P0), before any ladder model run.  
**Status:** **Frozen on November 23, 2026, at the end of P4.** Hypotheses, tests, decision rules and operational settings are fixed. Gate A failed during development, so H3a, H3b and H4 are tested on oracle-route versions of their conditions (see "Amendments"). Any later change must be recorded under "Amendments" with its date and reason.

This specification implements Section 7 of the [experiment plan](../../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md). The executable version is the `ladder.analysis` block of [`configs/ladder.yaml`](../../configs/ladder.yaml), applied by `slm_decomposition.ladder_score`.

## Data

Confirmation panels: D8, D16, D32, U16a and U16b (`data/ladder/*-confirm.*`). Each is run once, with the frozen settings and the A1 adapters for seeds 17, 2 and 3. These adapters were trained during development (`p2-router-2` and `p2-seeds-1`) on the frozen training mixture (SHA-256 `658e4a45…`, 1,025 updates). They are reused unchanged and are never retrained after a confirmation result is seen. Development panels, including D16n, are never used for confirmatory tests. Panel construction is described in [`data/ladder/README.md`](../../data/ladder/README.md).

## Conditions

| ID | Route | Carry check | Merge | Final gate |
|---|---|---|---|---|
| B1 | — Trained Direct | | | |
| B2 | — Whole Review, with checker feedback | | | |
| B3 | — Direct, majority of 3 samples (T = 0.7, top-p 0.95) | | | |
| B4 | Oracle, one call per operand | None | Compact with checker feedback | — |
| B5 | — Whole-source symbolic solver (zero model calls) | | | |
| L0 | Oracle | None | Executed subtraction | — |
| L1 | Oracle | Deterministic replacement | Compact with checker feedback | — |
| L2m | Learned, unchecked | Deterministic replacement | Compact with checker feedback | — |
| L2 | Learned + route check, one retry | Deterministic replacement | Compact with checker feedback | — |
| L2n | Learned + route check, one retry | None | Compact, no feedback | — |
| L3 | Learned + route check, one retry | Learned verifier, one retry | Compact, no feedback | — |
| L4 | as L3 | as L3 | as L3 | Learned evaluator |
| L4d | as L3 | as L3 | as L3 | Deterministic certification |
| L2no | Oracle | None | Compact, no feedback | — |
| L3o | Oracle | Learned verifier, one retry | Compact, no feedback | — |
| L4o | as L3o | as L3o | as L3o | Learned evaluator |
| L4do | as L3o | as L3o | as L3o | Deterministic certification |
| B6 | — Whole-question program, executed (PAL baseline) | | | |
| L0p | Oracle | None | Executed subtraction | — |
| L1p | Oracle | Deterministic replacement | Compact with checker feedback; chunks written as programs | — |
| L1m | Oracle | Deterministic replacement | Model-written merge program, executed | — |

L2no, L3o, L4o and L4do are the oracle-route versions of L2n, L3, L4 and L4d. They were added because Gate A failed (see "Amendments"). Program conditions are specified in Section 3.6 of the plan and are implemented in phase P0b. L2n and L3 differ only in the learned verifier, and neither uses the deterministic checker anywhere except the structural route check. B4 has the same merge as L1, so B4 versus L1 isolates splitting.

## Primary hypotheses

All use the seed-17 shared adapter (A1) on the named confirmation panel. Every assigned question is in the denominator. Invalid, missing, unrouted and capped outputs count as wrong.

| ID | Panel | Claim | Test | Supported if |
|---|---|---|---|---|
| H1 | D8 | Learned routing is noninferior to oracle routing | L2 − L1, paired bootstrap; p = share of draws with difference ≤ margin | Margin −2.0 points; Holm-adjusted p < .05 |
| H2a | D16 | Reference pipeline beats Direct | L1 versus B1, two-sided exact McNemar | Positive difference; Holm-adjusted p < .05 |
| H2b | D16 | Reference pipeline beats the Direct vote | L1 versus B3, as H2a | as H2a |
| H2c | D16 | Splitting beats one call per operand | L1 versus B4, as H2a | as H2a |
| H3a | D8 | Learned carry verification helps | L3o versus L2no, as H2a | as H2a |
| H3b | D8 | Learned verification is noninferior to deterministic | L3o − L1, as H1 | Margin −1.0 point |
| H4 | D8 | The learned gate raises accepted-answer accuracy | Accuracy among answers L4o accepts minus L3o's overall accuracy, paired bootstrap; one-sided p | Coverage ≥ 0.90 and Holm-adjusted p < .05 |
| H2d | D16 | Decomposition beats the PAL whole-question baseline | L1 versus B6, two-sided exact McNemar | Positive difference; Holm-adjusted p < .05 |
| H5 | D16 | Program chunks differ from text chunks | L1p versus L1, two-sided exact McNemar | Holm-adjusted p < .05 within the execution family; the direction is reported either way |
| H6 | D8 | An executed merge program beats the neural merger on signed answers | L1m versus L1, as H2a | Positive difference; Holm-adjusted p < .05 within the execution family |

- **Statistics:** 20,000 paired bootstrap draws over questions with seed 27987, and exact McNemar tests, as in the study scorer.
- **Multiplicity:** two families, each Holm-corrected separately with `ladder_score combine`. The ladder family has eight tests (H1, H2a–H2d, H3a, H3b, H4). The execution family has two (H5, H6).
- **Decision gate (H2d):** if B6 matches or beats L1, the claim that decomposition is useful does not survive an executable baseline, and the write-up must say so.
- **Seeds:** a primary claim counts as confirmed only if the seed-2 and seed-3 adapters show an effect in the same direction. Report every seed.
- **Confirmation runs:** with seed 17, every condition except the learned-route ones runs on every confirmation panel: B1–B6, L0, L1, L2no, L3o, L4o, L4do, L0p, L1p and L1m. L2 runs on D8 only, for H1. L2m, L2n, L3, L4 and L4d are not run. With seeds 2 and 3, only the conditions named in a hypothesis run, each on its hypothesis panel.

## Secondary and descriptive analyses

None of these is tested for confirmation.

- **Depth:** each condition's accuracy at D8, D16 and D32, and the gap to L1. Report the shallowest depth at which each learned component falls more than 5 points below L1.
- **Branches:** U16a and U16b against D16 at the same total number of updates.
- **Handoffs:** carry accuracy by handoff index, compared with the independent-error forecast from four-update chunk accuracy.
- **Routing:** exact-route rate, complete-route rate, error types, router calls, and the share the route check rejects. This applies to L2 at D8 only.
- **Verification:** flags against chunk outputs that are wrong given their incoming carry; repairs and regressions from the retry; extra cost.
- **Evaluation:** risk–coverage for L4o and L4do. No error type is held out.
- **Merge feedback:** L1 and L2no differ in two ways: L1 has the deterministic carry check and gives the merger checker feedback. When no carry is wrong, as for every D32 development question, the whole difference comes from the merge feedback. Report L1 − L2no next to the number of wrong carries. No condition separates the two effects.
- **Retention:** A1 against A0 on chunk, Compact and Direct accuracy; A1 against the role-specific A2 on L2 and L3.
- **Cost:** calls, input and output tokens, batched GPU seconds, and cap hits for every condition.
- **Subsets:** accuracy by answer sign, with positive answers only as a sensitivity analysis because all training answers are positive. Also D16n against D16 (name effect) and range-matched subsets if D32 quantities cluster at the bound.

- **Execution, descriptive:**
  - chunk errors classified as direction, arithmetic, increment or citation, under text (L1) and program (L1p) chunks;
  - how often the text and program versions of the same chunk agree, and their accuracy when they agree;
  - L1m against L1, separately for positive, negative and zero answers.

## Amendments

- **November 22, 2026, before any model run:** added the PAL-style program conditions (B6, L0p, L1p, L1m), the decision-gate test H2d, and an execution family (H5, H6) with its own Holm correction. The margins and coverage floor were accepted.
- **November 23, 2026, P4 freeze (after development runs P1–P4; no confirmation panel opened):**
  - **Oracle-route fallback.** Gate A failed after its one revision. The learned router completed 66% of routes at D8 and 14% at D16, and L2 was 21.1 points below L1 at D8. As Section 8 of the plan prescribes, P3–P5 use oracle routes. H3a, H3b and H4 now test L3o vs L2no, L3o − L1, and L4o vs L3o. H1 stays as registered and is reported as the router result.
  - **Margins kept; power check recorded.** Development discordance and 512 confirmation questions give a standard error of about 1.8–2.0 points for the paired difference. If the true difference were zero, power would be 0.25 for H1 (margin −2) and 0.14 for H3b (margin −1). The margins are not loosened after seeing development data. Development differences (−21.1 points for H1, −6.2 for H3b) already lie well outside them. Failing either test therefore means "not shown to be noninferior". H3a has power 0.99 at its development effect (+3.9 points, 3.9% discordance).
  - **Learned evaluator not revised.** L4o kept only 64–70% of answers on every development panel, below the 0.90 coverage floor. It is carried into confirmation unchanged, and H4 is expected to fail.
  - **Operational settings frozen at the values in `configs/ladder.yaml`:** caps unchanged, router budget 3, 16 router calls, no evaluator holdout. Uncapped whole-question answers at D32 have a median of about 1,160 output tokens and a maximum of 3,906, below the 4,096-token cap. The capped outputs inspected were repetition loops or derailed traces, so caps are not what makes those baselines fail.
