# Part 7: re-translating the sentences the translators disagree on (plan Section 42; TR)

C1-dev (Part 6) showed that the end-to-end loss is the translation's, mostly comparisons whose direction is flipped. TR tries the CLUTRR cascade on MathGAP. It flags the sentences where the three trained translators (0.8B, 2B, 4B) disagree, has the 0.8B propose 8 samples for each, and chooses one candidate per flagged sentence by translator probabilities or a vote. Then it rebuilds the graph and solves it. Nothing is trained, and no model reviews its own output.

**Status: TR1 done (development panels, exploratory; December 1, 2026, 9:30–11:45 am).** On 640 loosely worded dev passages (baseline 75.5%), choosing by the 0.8B's own probability gains 1.1 points (7 passages repaired, none damaged). Choosing by the three translators' mean probability falls to 60.0% (122 damaged), and by the other two to 50.3%: the weaker translators overrule the better one. The 0.8B's samples rarely differ from its greedy translation. Under plan Section 43's rule no repair is adopted for B1.

## Files

- `src/slm_decomposition/retranslate.py`: the stages `units` (flag), `sample`, `candidates`, `choose` (arms base, pair, lb3, own, other, vote) and `sentences` (units for scoring every final sentence). Candidates are scored with `src/slm_decomposition/graph_review.py`.
- `specs/make_tr_specs.py` writes `specs/tr1-dev.json`.
- `analysis/verify_tr.py`: per arm, accuracy by code and by the trained 0.8B solver, passages repaired and damaged, ranking by P × P\_other, and Section 43's adoption rule. Results go to `results/verify_tr.json`.

## Runs

| Run | Ran on | What it does |
|---|---|---|
| [`tr1-dev-1`](specs/tr1-dev.json) | A6000 | flag, sample, score and choose on the F1 and F2 dev panels at D8, D16 and D32 (640 passages), then the trained 0.8B solver at k = 1 on every arm |
