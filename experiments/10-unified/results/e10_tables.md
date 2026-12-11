# E10 first results table

*E10 held-out*

## A. Localization funnel (seed 17 / seed 2)

| Task | Questions | Wrong or refused | Labelled error on path | Pointer on labelled element | Correct pointers | Hit − chance | Hits per total failure | Pointer names (failures) |
|---|---|---|---|---|---|---|---|---|
| quantity | 1280 / 1280 | 143 / 232 | 143 / 232 | 91 / 146 | 63 / 132 | +0.66 / +0.88 | 0.44 / 0.57 | graph_check 52; translated_line 91 (s17) |
| kinship | 1800 / 1800 | 277 / 300 | 277 / 300 | 54 / 53 | 35 / 37 | +0.33 / +0.42 | 0.13 / 0.12 | graph_check 223; translated_line 54 (s17) |
| rules | 8008 / 8008 | 298 / 345 | 298 / 345 | 298 / 345 | 168 / 250 | +0.44 / +0.61 | 0.56 / 0.72 | translated_line 298 (s17) |
| calculator | 1100 / 1100 | 241 / 254 | 241 / 254 | 212 / 227 | 149 / 182 | +0.32 / +0.42 | 0.62 / 0.72 | step 29; translated_line 212 (s17) |
| musique | 641 / 641 | 414 / 384 | 197 / 176 | 154 / 137 | 143 / 120 | +0.26 / +0.26 | 0.35 / 0.31 | step 329; translated_line 85 (s17) |
| e7 | 1000 / 1000 | 289 / 280 | 181 / 168 | 160 / 150 | 126 / 119 | +0.33 / +0.32 | 0.44 / 0.42 | step 244; translated_line 45 (s17) |

## B. Selective answering

| Task | Seed | Target | Scored: accepted / total, errors, risk (upper) | Structural refusal: accepted, errors, risk (upper) | 2% target: risk, coverage | 1% target: risk, coverage | Own coverage at structural risk |
|---|---|---|---|---|---|---|---|
| quantity | 17 | 0.2 | 1219/1280, 82, 0.067 (0.087) | 1228/1280, 91, 0.074 (0.094) | 0.064, 0.95 | 0.024, 0.85 | 0.96 vs 0.96 |
| quantity | 2 | 0.2 | 1188/1280, 140, 0.118 (0.142) | 1194/1280, 146, 0.122 (0.147) | 0.033, 0.67 | 0.024, 0.62 | 0.93 vs 0.93 |
| kinship | 17 | 0.1 | 1556/1800, 50, 0.032 (0.041) | 1566/1800, 50, 0.032 (0.041) | 0.029, 0.76 | 0.020, 0.19 | 0.87 vs 0.87 |
| kinship | 2 | 0.1 | 1531/1800, 43, 0.028 (0.037) | 1536/1800, 43, 0.028 (0.037) | 0.028, 0.85 | 0.010, 0.22 | 0.85 vs 0.85 |
| rules | 17 | 0.2 | 7880/8008, 289, 0.037 (0.046) | 8008/8008, 298, 0.037 (0.046) | 0.037, 0.98 | 0.033, 0.93 | 1.00 vs 1.00 |
| rules | 2 | 0.2 | 7831/8008, 324, 0.041 (0.051) | 8008/8008, 345, 0.043 (0.053) | 0.041, 0.98 | 0.041, 0.98 | 1.00 vs 1.00 |
| calculator | 17 | 0.2 | 639/1100, 22, 0.034 (0.050) | 1050/1100, 196, 0.187 (0.211) | 0.033, 0.58 | 0.012, 0.46 | 0.95 vs 0.95 |
| calculator | 2 | 0.2 | 734/1100, 38, 0.052 (0.068) | 1053/1100, 213, 0.202 (0.227) | 0.010, 0.54 | 0.004, 0.49 | 0.96 vs 0.96 |

## C. Cost and stability

| Task | Generation s/question | Second adapter s/question | Self-consistency added s/question | Pointing − chance: own / cross (gain) | Endpoint 3 |
|---|---|---|---|---|---|
| quantity | 2.98 | 1.97 | 24.92 | +0.69 / +0.77 (+0.08) | -0.0463 [-0.0574, -0.0359] |
| kinship | 1.22 | 0.56 | 10.34 | +0.32 / +0.37 (+0.06) | +0.0047 [+0.0006, +0.0096] |
| rules | 1.02 | 0.47 | 7.40 | +0.34 / +0.53 (+0.19) | -0.0231 [-0.0287, -0.0172] |
| calculator | 1.11 | 1.39 | 9.16 | +0.31 / +0.37 (+0.06) | -0.0818 [-0.0943, -0.0688] |
| musique | 0.59 | 0.77 | 4.75 | +0.29 / +0.26 (-0.03) | -0.0252 [-0.0492, -0.0007] |
| e7 | 0.65 | 0.66 | 5.39 | +0.32 / +0.32 (-0.00) | -0.0690 [-0.0829, -0.0551] |
