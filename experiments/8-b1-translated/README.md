# Part 8: B1 on translated graphs, the step solver's pre-registered test (plan Section 43)

Section 39's B1 supplied the structure, and there every trained solver was at the ceiling. This B1 tests the step solver, and the checks around it, in the full pipeline: text, then the translator's facts, then a code-built graph, then the step solver, then a code merge. It runs on fresh MathGAP panels nobody has seen. The tests:
- **HB1:** trained 0.8B solver against the frozen 2B bar;
- **HB2:** 0.8B against 4B solver, non-inferiority;
- **HB3:** weakest step × weakest sentence against the final step, for ranking;
- **HB4:** pointing;
- **HB5:** the review's repair, tested only if Section 43's rule adopts it from TR1's dev result.

**Status: done (pre-registered; frozen December 1, 2026, 9:40 am; ran on the A6000 server's second GPU, 11:55 am–3:49 pm). All four tests hold:**
- **HB1:** trained 0.8B 69.8% vs frozen 2B 61.8%.
- **HB2:** trained 0.8B vs trained 4B: 69.8% vs 69.7%.
- **HB3:** AURC 0.141 vs 0.251 for the final step.
- **HB4:** the weakest sentence is a wrong one in 40.5% of wrong answers, against 3.4% by chance.

Results: [docs/REPORT.md](../../docs/REPORT.md), Section 11.21; [verify_b1.json](results/verify_b1.json).

## Files

- `analysis/make_fresh.py` → `data/b1-fresh/`: D16 (256 cases) and D32 (128 cases), each rendered in F1 and F2 (768 passages), excluding every case used before.
- `specs/make_b1_specs.py` writes the three run specs. `b1-solve` is written once the adoption rule has been applied (`--solve-arm`).
- `analysis/verify_b1.py` (frozen): the tests and the descriptive readouts. Results go to `results/verify_b1.json`.

## Runs

| Run | Ran on | What it does |
|---|---|---|
| [`b1-translate-1`](specs/b1-translate.json) | A6000 | the trained T1a translators (0.8B, 2B, 4B) translate the fresh passages |
| [`b1-review-1`](specs/b1-review.json) | A6000 | the TR review of the 0.8B's translations, and P\_other of every final sentence |
| [`b1-solve-1`](specs/b1-solve.json) | A6000 | the trained 0.8B, frozen 2B and trained 4B solvers at k = 1 on the base graphs (no review arm adopted) |
