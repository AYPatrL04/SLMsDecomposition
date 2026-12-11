# E10 first results table

*development code test (V100 dev; not E10)*

## A. Localization funnel (seed 17 / seed 2)

| Task | Questions | Wrong or refused | Labelled error on path | Pointer on labelled element | Correct pointers | Hit − chance | Hits per total failure | Pointer names (failures) |
|---|---|---|---|---|---|---|---|---|
| quantity | 960 / 960 | 52 / 108 | 52 / 108 | 22 / 66 | 19 / 64 | +0.83 / +0.94 | 0.37 / 0.59 | graph_check 30; translated_line 22 (s17) |
| kinship | 900 / 900 | 137 / 125 | 137 / 125 | 21 / 17 | 15 / 12 | +0.54 / +0.45 | 0.11 / 0.10 | graph_check 116; translated_line 21 (s17) |
| rules | 4004 / 4004 | 104 / 45 | 104 / 45 | 104 / 45 | 75 / 29 | +0.60 / +0.52 | 0.72 / 0.64 | translated_line 104 (s17) |
| calculator | 548 / 548 | 111 / 117 | 111 / 117 | 108 / 111 | 74 / 79 | +0.37 / +0.39 | 0.67 / 0.68 | step 3; translated_line 108 (s17) |
| musique | 500 / 500 | 316 / 317 | 125 / 116 | 85 / 74 | 76 / 66 | +0.31 / +0.27 | 0.24 / 0.21 | graph_check 1; step 249; translated_line 66 (s17) |

## B. Selective answering

| Task | Seed | Target | Scored: accepted / total, errors, risk (upper) | Structural refusal: accepted, errors, risk (upper) | 2% target: risk, coverage | 1% target: risk, coverage | Own coverage at structural risk |
|---|---|---|---|---|---|---|---|
| quantity | 17 | 0.2 | 929/960, 21, 0.023 (0.033) | 929/960, 21, 0.023 (0.033) | 0.019, 0.96 | 0.009, 0.91 | 0.97 vs 0.97 |
| quantity | 2 | 0.2 | 918/960, 66, 0.072 (0.087) | 918/960, 66, 0.072 (0.087) | 0.019, 0.81 | 0.010, 0.76 | 0.96 vs 0.96 |
| kinship | 17 | 0.1 | 769/900, 17, 0.022 (0.033) | 773/900, 17, 0.022 (0.033) | 0.019, 0.76 | 0.006, 0.17 | 0.86 vs 0.86 |
| kinship | 2 | 0.1 | 785/900, 15, 0.019 (0.030) | 786/900, 15, 0.019 (0.029) | 0.019, 0.87 | 0.010, 0.22 | 0.87 vs 0.87 |
| rules | 17 | 0.2 | 3854/4004, 69, 0.018 (0.028) | 4004/4004, 104, 0.026 (0.037) | 0.019, 0.97 | 0.009, 0.90 | 1.00 vs 1.00 |
| rules | 2 | 0.2 | 3886/4004, 37, 0.010 (0.017) | 4004/4004, 45, 0.011 (0.020) | 0.010, 0.98 | 0.010, 0.98 | 1.00 vs 1.00 |
| calculator | 17 | 0.2 | 324/548, 7, 0.022 (0.039) | 535/548, 103, 0.193 (0.227) | 0.019, 0.58 | 0.008, 0.45 | 0.98 vs 0.98 |
| calculator | 2 | 0.2 | 374/548, 20, 0.053 (0.078) | 532/548, 105, 0.197 (0.232) | 0.017, 0.54 | 0.007, 0.49 | 0.97 vs 0.97 |

## C. Cost and stability

| Task | Generation s/question | Second adapter s/question | Self-consistency added s/question | Pointing − chance: own / cross (gain) | Endpoint 3 |
|---|---|---|---|---|---|
| quantity | 2.90 | 1.88 | – | +0.76 / +0.88 (+0.12) | – |
| kinship | 1.15 | 0.55 | – | +0.31 / +0.49 (+0.18) | – |
| rules | 1.07 | 0.47 | – | +0.46 / +0.56 (+0.10) | – |
| calculator | 1.26 | 1.73 | – | +0.33 / +0.38 (+0.05) | – |
| musique | 0.70 | 0.90 | – | +0.25 / +0.29 (+0.04) | – |
