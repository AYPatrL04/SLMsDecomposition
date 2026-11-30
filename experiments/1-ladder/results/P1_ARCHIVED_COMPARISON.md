# P1: retrained A0 compared with the archived study

P1 (`p1-environment-1`, November 22–23, 2026) retrained the A0 adapter with the study settings (`configs/study.yaml`, seed 17, 336 updates) and replayed the full 1,024-question study panel. This file compares that run with the archived study results on four measures: accuracy, average tokens per correctly answered question, average tokens per question, and average generation time per correctly answered question.

## Sources and limits

| | Archived study | P1 |
|---|---|---|
| Adapter | SHA-256 `53a55341…` (not available locally) | Retrained A0 (`runs/a6000/p1-environment-1/out/a0/adapter.pt`, local only) |
| Hardware | One RTX GPU (model not recorded) | NVIDIA RTX A6000 (A6000 server) |
| Software | PyTorch 2.14.1, Transformers 5.20.1 | PyTorch 2.7.1+cu118, Transformers 5.22.2 |
| Batch size | 8 | 8 |
| Data kept | Totals per arm only ([`experiments/0-original-study/results/mathgap.json`](../../0-original-study/results/mathgap.json)) | Every generation (`outputs.json`) and totals (`scores.json`) |

- **The archived run has no per-question records,** and none were found in the repository, the earlier project's run folder or on the server. Its averages over correctly answered questions therefore cannot be computed; the tables below give them for P1 only. Without per-question records, the two runs also cannot be compared question by question (for example, with a paired test).
- **Tokens** are charged as in the study: each arm pays for all its calls, including shared upstream ones (plan and operand calls). Each certification arm has the same calls as the arm it certifies, so its costs match that arm's.
- **Time** is synchronized generation time per batch, split equally among the 8 questions in the batch, then summed over an arm's calls. It excludes tokenization, source checks and model loading. Because of the equal split, a question that stops early is charged the same as the slowest question in its batch. Time therefore reflects batch composition more than any single answer, and it says little about correct versus wrong answers.
- **Timing is not comparable across the two runs,** because the hardware and software differ. Compare times only within a run.

The tables come from [`compare_p1.py`](../analysis/compare_p1.py). It recomputes per-question values with the study scorer's rules, and checks that they sum to the totals in P1's `scores.json` (all match).

## Accuracy

| Arm | Archived | P1 | Change (questions) | Change (points) |
|---|---:|---:|---:|---:|
| Frozen Direct | 433 (42.3%) | 448 (43.8%) | +15 | +1.5 |
| Trained Direct | 852 (83.2%) | 876 (85.5%) | +24 | +2.3 |
| Whole Review | 825 (80.6%) | 853 (83.3%) | +28 | +2.7 |
| Flat Full | 912 (89.1%) | 900 (87.9%) | −12 | −1.2 |
| Nested Compact | 1,012 (98.8%) | 1,003 (97.9%) | −9 | −0.9 |
| Nested Full | 1,007 (98.3%) | 1,002 (97.9%) | −5 | −0.5 |
| Review without checker feedback | 812 (79.3%) | 834 (81.4%) | +22 | +2.1 |
| Nested Full without checker feedback | 987 (96.4%) | 986 (96.3%) | −1 | −0.1 |
| Whole Review + certification | 1,001 (97.8%) | 1,011 (98.7%) | +10 | +1.0 |
| Nested Compact + certification | 1,020 (99.6%) | 1,012 (98.8%) | −8 | −0.8 |
| Nested Full + certification | 1,021 (99.7%) | 1,012 (98.8%) | −9 | −0.9 |

The symbolic solver answers all 1,024 questions in both runs.

- **P1 passes its gate.** The plan allows Compact to differ from the archived result by up to 3 points; it differs by 0.9.
- **Every arm is within 3 points of its archived result, but the changes lean one way.** Whole-problem arms (Direct, Review) gained 2–3 points, and decomposed arms lost up to 1.2. Nested Full's lead over Whole Review fell from +182 to +149 questions; it remains large.
- **The Frozen Direct arm uses no adapter, and it still gained 15 questions.** Part of the shift therefore comes from the software and hardware, not from retraining.
- **The archived 5-answer advantage of Compact over Full shrank to 1.** It is within run-to-run variation and should not be reported as a finding.

## Average tokens per question, all questions

| Arm | Archived input | P1 input | Archived output | P1 output | Archived total | P1 total |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Direct | 645.4 | 645.4 | 500.9 | 498.8 | 1,146.3 | 1,144.2 |
| Trained Direct | 645.4 | 645.4 | 352.1 | 354.3 | 997.4 | 999.6 |
| Whole Review | 1,684.0 | 1,686.2 | 705.6 | 708.4 | 2,389.6 | 2,394.6 |
| Flat Full | 2,283.2 | 2,281.3 | 407.7 | 409.9 | 2,690.9 | 2,691.2 |
| Nested Compact | 2,183.1 | 2,183.2 | 425.6 | 426.9 | 2,608.6 | 2,610.1 |
| Nested Full | 2,553.0 | 2,552.5 | 426.5 | 429.6 | 2,979.5 | 2,982.1 |
| Review without checker feedback | 1,665.8 | 1,668.0 | 706.6 | 709.3 | 2,372.4 | 2,377.3 |
| Nested Full without checker feedback | 2,515.8 | 2,515.1 | 427.2 | 442.2 | 2,943.1 | 2,957.3 |
| Whole Review + certification | 1,684.0 | 1,686.2 | 705.6 | 708.4 | 2,389.6 | 2,394.6 |
| Nested Compact + certification | 2,183.1 | 2,183.2 | 425.6 | 426.9 | 2,608.6 | 2,610.1 |
| Nested Full + certification | 2,553.0 | 2,552.5 | 426.5 | 429.6 | 2,979.5 | 2,982.1 |

Token use reproduces almost exactly: every arm's total is within 0.5% of the archived figure. The largest change is in Nested Full without checker feedback, whose output is 15 tokens (3.5%) longer per question.

## Average tokens per correctly answered question (P1 only)

| Arm | Correct | Input | Output | Total | Total, all questions | Difference |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Direct | 448 | 646.3 | 439.4 | 1,085.7 | 1,144.2 | −58.5 |
| Trained Direct | 876 | 645.0 | 355.9 | 1,000.9 | 999.6 | +1.3 |
| Whole Review | 853 | 1,683.5 | 709.4 | 2,392.8 | 2,394.6 | −1.8 |
| Flat Full | 900 | 2,283.6 | 397.4 | 2,681.0 | 2,691.2 | −10.2 |
| Nested Compact | 1,003 | 2,182.6 | 425.4 | 2,608.1 | 2,610.1 | −2.0 |
| Nested Full | 1,002 | 2,552.4 | 427.3 | 2,979.7 | 2,982.1 | −2.5 |
| Review without checker feedback | 834 | 1,668.4 | 710.6 | 2,378.9 | 2,377.3 | +1.6 |
| Nested Full without checker feedback | 986 | 2,515.6 | 441.9 | 2,957.6 | 2,957.3 | +0.3 |
| Whole Review + certification | 1,011 | 1,686.5 | 709.8 | 2,396.3 | 2,394.6 | +1.7 |
| Nested Compact + certification | 1,012 | 2,183.0 | 426.8 | 2,609.8 | 2,610.1 | −0.3 |
| Nested Full + certification | 1,012 | 2,553.0 | 429.0 | 2,982.0 | 2,982.1 | −0.2 |

Correct answers cost about the same as the average answer, except in two arms:
- **Frozen Direct:** correct answers are 59 tokens shorter. Many wrong answers run until the 1,024-token cap stops them (110 hit the cap).
- **Flat Full:** correct answers are 10 tokens shorter.

In the trained arms, cost is set by the prompt and the fixed number of calls, not by whether the answer is right.

## Average generation seconds per question

| Arm | Archived, all | P1, all | P1 / archived | P1, correct only | P1 time on correct questions (s) |
|---|---:|---:|---:|---:|---:|
| Frozen Direct | 2.26 | 6.44 | 2.84× | 6.28 | 2,816 |
| Trained Direct | 1.00 | 2.83 | 2.83× | 2.82 | 2,475 |
| Whole Review | 2.16 | 5.73 | 2.65× | 5.71 | 4,874 |
| Flat Full | 1.52 | 4.08 | 2.69× | 3.92 | 3,524 |
| Nested Compact | 1.37 | 3.83 | 2.80× | 3.81 | 3,819 |
| Nested Full | 1.44 | 3.99 | 2.77× | 3.97 | 3,981 |
| Review without checker feedback | 2.14 | 5.72 | 2.67× | 5.71 | 4,765 |
| Nested Full without checker feedback | 1.47 | 4.53 | 3.08× | 4.52 | 4,458 |
| Whole Review + certification | 2.16 | 5.73 | 2.65× | 5.73 | 5,791 |
| Nested Compact + certification | 1.37 | 3.83 | 2.80× | 3.82 | 3,867 |
| Nested Full + certification | 1.44 | 3.99 | 2.77× | 3.98 | 4,033 |

The archived run did not record per-question time, so its column covers all questions.

- **P1 generation is 2.7–3.1× slower than the archived run in every arm,** even though both runs generate nearly the same number of tokens. The slowdown therefore comes from the environment. Likely contributors are the A6000, the older PyTorch build that driver 525 requires, and the fallback `causal_conv1d` path, which the container warns about; P1 did not measure each one separately.
- **Within each run, the arms rank the same way.** Trained Direct is fastest. Nested Compact is the fastest decomposed arm, slightly ahead of Nested Full. Review is the slowest trained arm, at about twice Direct's time in both runs (2.2× archived, 2.0× P1). Relative cost conclusions are therefore unchanged.
- **Correct answers take about the same time as the average answer,** except in Frozen Direct and Flat Full. This mostly reflects the equal split of batch time (see Sources and limits).

## Consequences for the ladder study

- Use P1, not the archived run, as the reference for ladder results, because both use the same image, GPU and adapter recipe.
- Base time estimates for P2–P5 on P1's rates (about 2.8 s per Direct question and 3.8–4.0 s per nested question at batch 8). The archived rates underestimate run time by about 2.8×.
- A0 has no measurable cost drift, so token-based comparisons with the archived study remain valid.
