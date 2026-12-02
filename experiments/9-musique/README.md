# Part 9: a task whose steps code cannot express (plan Section 44; Stage D)

Every solving result so far is on tasks where code could execute each step exactly. Stage D moves to MuSiQue-Ans multi-hop questions (Trivedi et al., TACL 2022; CC BY 4.0). Each hop is a reading-comprehension step over 20 paragraphs, which no rule executes, so a neural solver has to justify itself, and the step probability has to point at errors without a code check.

**Status: D0 done (frozen models, 500 dev questions, exploratory; V100 cluster, December 1). D1 and D2 are drafted (plan Section 44), not frozen.** Exact match, directly / reasoning first / hop by hop with the gold decomposition: 0.8B 16.4 / 20.2 / 24.6%; 2B 28.2 / 36.4 / 36.4%; 4B 34.0 / 46.0 / 40.2%. Results: [docs/REPORT.md](../../docs/REPORT.md), Section 11.20.

## Files

- `analysis/make_d0.py` → `data/musique-d0/`: the stratified dev sample, with an attribution README.
- `src/slm_decomposition/musique.py`: the D0 runner, with three arms:
  - direct;
  - step-by-step reasoning;
  - hop by hop along the gold decomposition, recording each hop's P.
- `analysis/verify_d0.py`: EM and F1 by size, arm and hop count; hop F1; pointing; AURC. Results go to `results/verify_d0.json`.

## Runs

| Run | Ran on | What it does |
|---|---|---|
| [`d0-08b-1`](specs/d0-08b.json) | V100 | the frozen 0.8B, three arms |
| [`d0-2b-1`](specs/d0-2b.json) | V100 | the frozen 2B, three arms |
| [`d0-4b-1`](specs/d0-4b.json) | V100 | the frozen 4B, three arms |
