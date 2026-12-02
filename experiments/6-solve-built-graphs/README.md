# Part 6: the step solver on graphs built from translated facts (plan Section 41; stage C1-dev)

Part 4's step solver was given each problem's true structure, and Part 5 measured the graph that code builds from the translator's facts. This part joins them: text, then the translator's facts (T1a, greedy), then code finds each queried person's chain in those facts, then the trained step solver works the chain in steps of k updates, then the merge step compares. It measures what is lost when the structure is no longer given, whether the solver adds errors of its own, and whether the weakest step (P, C) or the weakest sentence (G1's P_other) points at the cause. Design: plan Section 41, written before any of its data.

**Status: done (exploratory, development panels only; December 1, 2026, 1:31–8:57 am).** Results: [docs/REPORT.md](../../docs/REPORT.md), Section 11.18.

**Headline.** One update per call, the trained 0.8B and 2B solvers add no errors on graphs built from translations: on the 0.8B translator's graphs they answer 83.8% of 960 dev passages, against 83.6% for code on the same graphs (100% on gold facts). The frozen 2B answers 74.1% (87.8% on gold facts). Every remaining error is the graph's: no chain found (45) or a flipped comparison on the path (109). Ranking answers by the weakest step's probability times the weakest sentence's P\_other gives AURC 0.093 against 0.244 at random on F1 and F2.

## Files

- `analysis/make_c1.py` (CPU): the inputs. For each passage of the nine dev panels (D8, D16, D32 × F0, F1, F2; `data/phase2`), and for each source (`gold` facts, or the 0.8B, 2B and 4B translators' facts from `runs/a6000/t1a-sweep-1`), the document is one canonical line per fact in the question's unit, in sentence order. Written to `runs/local/c1-inputs/` (not in Git; rerun the script to make them).
- `specs/make_c1_specs.py`: writes the run specs below.
- `analysis/verify_c1s.py`: the seed check (plan Section 45) → [verify_c1s.json](results/verify_c1s.json). At k = 1, seeds 17, 2 and 3 add 0.0%, 0.2% and 0.6% errors of their own on the 0.8B translator's graphs.
- `analysis/verify_c1.py`: the readout ([verify_c1.json](results/verify_c1.json)). It reports:
  - accuracy, and code's answer on the same built graph;
  - the solver's own loss;
  - wrong answers split by cause;
  - the ranking of answers by P, C, the final step, the K1–K4 flags, P_other, M_other and P × P_other;
  - pointing.

  Results go to `results/verify_c1.json`.

## Runs

| Run | Ran on | What it does |
|---|---|---|
| [`c1-08b-1`](specs/c1-08b.json) | A6000 (GPU 0) | the trained 0.8B solver (LoRA, update 800), k = 1, 2, 4, on all four sources and nine panels |
| [`c1-2b-1`](specs/c1-2b.json) | A6000 (GPU 1) | the trained 2B solver (LoRA, update 900), k = 1, 2, 4, sources `gold` and `0.8b` |
| [`c1-frozen-2b-1`](specs/c1-frozen-2b.json) | A6000 (GPU 0) | the frozen 2B with worked examples, k = 1 (the bar F\*), sources `gold` and `0.8b` |
| [`c1v-08b-1`](specs/c1v-08b.json) | V100 | check: the trained 0.8B on D16-F1 and D16-F2 (`0.8b`) and D16-F2 (`gold`); also reproduces part of `c1-08b-1` |
| [`c1v-4b-1`](specs/c1v-4b.json) | V100 | check: the trained 4B (LoRA, update 800) on the same three panels, compared only with `c1v-08b-1` |
| [`c1s-seeds-1`](specs/c1s-seeds.json) | V100 | plan Section 45: the trained 0.8B solver retrained with seeds 2 and 3 (update 800) and seed 17, on the F1/F2 graphs from gold facts and the 0.8B translator and on the ladder's D16-dev, k = 1 and 2 |

Run from the repository root: `python experiments/6-solve-built-graphs/analysis/make_c1.py`, then `python experiments/6-solve-built-graphs/specs/make_c1_specs.py`.
