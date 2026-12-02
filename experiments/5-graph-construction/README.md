# Part 5: building the graph from translated facts, and reviewing it (plan Section 40; stage C1 groundwork)

The step solver (Part 4) has so far been given the true structure of each problem. In the full system, code builds that structure, the graph, from the translator's facts. People and quantities are the nodes, and each stated comparison is an edge with a signed difference. The graph is also the final verification layer and the explanation layer: it shows what was read, how it connects, and which node is weakest. This part measures whether the graph is right, and which of its errors a review can catch. Here a review is neuro-symbolic: code checks plus model probabilities, never a model reviewing its own work. Design: plan Sections 31.4 and 40.

**Status: G0 and G1 done (exploratory, development panels). G0 ran on CPU; G1 (the neural half of the review: translators' probabilities of the translations and of code-written direction flips; plan Section 40.1) ran on the V100 cluster. Results: [docs/REPORT.md](../../docs/REPORT.md), Section 11.17.**

**Headline (G0).** On template wording the built graph is exact for 959 of 960 passages. On loosely worded passages, code checks catch every structural error: 98 of 98, with 1 false alarm in 1,105 correct graphs. They catch almost none of the value errors (10 of 715). These are nearly all one comparison's direction flipped, for example by "X would need N more to match Y". So code alone can make the graph's structure reliable, but its values need the neural half of the review (G1).

**Headline (G1).** The other translators' probability separates wrong comparison sentences from right ones with AUROC 0.95–0.99 and, ranked by the weakest sentence, points at the wrong sentence in 50–90% of wrong graphs (5–6% by chance). Flipping a line when both other translators prefer the flip (rule r2) raises the 2B's graphs from 52.8% to 60.5% right and the 4B's from 45.0% to 63.0%, but lowers the 0.8B's (75.5%, the best translator) to 62.8%. Review should rank and flag; repair needs a reviewer stronger than the translator.

## Files

- `analysis/graph_g0.py`: builds each passage's graph from the T1a translations (`runs/a6000/t1a-sweep-1`, Part 2), scores it against the gold chains and runs the code checks:
  - K1: every line parses;
  - K2: names and numbers are grounded in the text;
  - K3: both queried people are reachable from an anchor;
  - K4: the question's unit forms exactly two anchored paths.
- `analysis/make_g1.py` (CPU): G1's candidates. For each comparison sentence of the F1 and F2 panels, these are the three translators' translations plus one copy per comparison line with that line's direction flipped, 40,335 texts in all. They are written to `runs/local/g1-units/` (not in Git; rerun the script to make them).
- `analysis/graph_g1.py`: G1's readout. It covers sentence AUROC per signal, passages ranked by their weakest on-path sentence (AURC, accuracy at 50% and 80% coverage, alone and after the code checks), pointing, and the repair rules r1–r3.
- Scorer: `src/slm_decomposition/graph_review.py` gives the mean token log-probability of fixed candidate texts under a trained translator or the untuned 4B with worked examples.
- `results/graph_g0.json`: per size and panel, the share of exact graphs, the error classes, each check's flag rate on wrong and on exact graphs, the coverage and accuracy after dropping flagged graphs, and the commonest on-path error types.
- The built graphs themselves (nodes, edges, anchors, flags, and which sentence each edge came from), for the explanation layer, are written to `runs/local/g0-graphs.json.gz` (not in Git; rerun the script to make them).
- Shared code: `src/slm_decomposition/source_check.py` (fact parser and graph resolution) and `fuzzy.py` (segmentation, error types); data [data/phase2/](../../data/phase2/README.md). Tests: `tests/test_graph_g0.py`.

## Analysis scripts and their results

| Script | What it reads out | Result |
|---|---|---|
| [`graph_g0.py`](analysis/graph_g0.py) | G0: graph correctness, error classes, code-check catch and false-alarm rates | [graph_g0.json](results/graph_g0.json) |
| [`make_g1.py`](analysis/make_g1.py) | G1's candidate texts | `runs/local/g1-units/` |
| [`graph_g1.py`](analysis/graph_g1.py) | G1: each signal's AUROC, ranking, pointing and repair | [graph_g1.json](results/graph_g1.json) |

Run from the repository root: `python experiments/5-graph-construction/analysis/graph_g0.py --output experiments/5-graph-construction/results/graph_g0.json --graphs runs/local/g0-graphs.json.gz`. It needs only a CPU and the fetched `t1a-sweep-1` outputs, and takes a few seconds.

## Runs

G0 starts no new runs; it reads Part 2's `t1a-sweep-1` (A6000). G1 scores fixed texts on the V100 cluster (float32, `SLM_DTYPE=float32`). All of its scorers run on that one GPU type. Each spec reads its candidates from `runs/local/g1-units/`, so run `make_g1.py` first.

| Run | Stage | Plan section | Ran on | What it does |
|---|---|---|---|---|
| [`g1-a3-08b-1`](specs/g1-a3-08b.json) | G1 | 40.1 | V100 | the trained T1a translator A3 at 0.8b scores every G1 candidate (translations and their direction flips) of D8-F1-dev, D8-F2-dev, D16-F1-dev, D16-F2-dev, D32-F1-dev, D32-F2-dev |
| [`g1-a3-2b-1`](specs/g1-a3-2b.json) | G1 | 40.1 | V100 | the trained T1a translator A3 at 2b scores every G1 candidate (translations and their direction flips) of D8-F1-dev, D8-F2-dev, D16-F1-dev, D16-F2-dev, D32-F1-dev, D32-F2-dev |
| [`g1-a3-4b-long-1`](specs/g1-a3-4b-long.json) | G1 | 40.1 | V100 | the trained T1a translator A3 at 4b scores every G1 candidate (translations and their direction flips) of D32-F1-dev, D32-F2-dev |
| [`g1-a3-4b-short-1`](specs/g1-a3-4b-short.json) | G1 | 40.1 | V100 | the trained T1a translator A3 at 4b scores every G1 candidate (translations and their direction flips) of D8-F1-dev, D8-F2-dev, D16-F1-dev, D16-F2-dev |
| [`g1-icl-4b-d16-f1-1`](specs/g1-icl-4b-d16-f1.json) | G1 | 40.1 | V100 | the untuned 4B with T1a's eight worked examples scores every G1 candidate of D16-F1-dev |
| [`g1-icl-4b-d16-f2-1`](specs/g1-icl-4b-d16-f2.json) | G1 | 40.1 | V100 | the untuned 4B with T1a's eight worked examples scores every G1 candidate of D16-F2-dev |
| [`g1-icl-4b-d32-f1-1`](specs/g1-icl-4b-d32-f1.json) | G1 | 40.1 | V100 | the untuned 4B with T1a's eight worked examples scores every G1 candidate of D32-F1-dev |
| [`g1-icl-4b-d32-f2-1`](specs/g1-icl-4b-d32-f2.json) | G1 | 40.1 | V100 | the untuned 4B with T1a's eight worked examples scores every G1 candidate of D32-F2-dev |
| [`g1-icl-4b-d8-f1-1`](specs/g1-icl-4b-d8-f1.json) | G1 | 40.1 | V100 | the untuned 4B with T1a's eight worked examples scores every G1 candidate of D8-F1-dev |
| [`g1-icl-4b-d8-f2-1`](specs/g1-icl-4b-d8-f2.json) | G1 | 40.1 | V100 | the untuned 4B with T1a's eight worked examples scores every G1 candidate of D8-F2-dev |
