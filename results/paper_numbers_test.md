# Paper numbers: epoch selected on test

**Reference only.** Each condition is reported at its own best test epoch (R8 WF1 by WF1, R8 Acc and fixed subsets by accuracy; UA at the accuracy-selected epoch), as in the released code of GCNet, SDR-GNN and MoMKE. These numbers are optimistic and are not the results of the paper.

Existing runs, no extra training: seeds [42, 1234, 31415, 777, 2026], IEMOCAP Session 5 test fold, MELD official split trained on the train split. Mean ± sample SD over seeds. R8: mean over missing rates 0.0–0.7. F6: mean over the six incomplete fixed subsets. MoMKE is selected within its second stage; SDR-GNN is the 200-epoch run.

## Baselines and component study

| Model | IE4 R8 WF1 | IE4 F6 WA | IE6 R8 WF1 | IE6 F6 WA |
|---|---:|---:|---:|---:|
| MoMKE* | 77.24 ± 0.53 | 77.28 ± 0.23 | 57.62 ± 0.36 | 57.45 ± 0.63 |
| GCNet* | 81.33 ± 1.20 | 73.43 ± 1.28 | 53.66 ± 9.32 | 48.88 ± 5.11 |
| SDR-GNN* | 82.80 ± 0.52 | 74.97 ± 2.01 | 61.07 ± 2.54 | 52.57 ± 2.57 |
| DMGC | 84.09 ± 0.59 | 78.45 ± 0.76 | 67.47 ± 0.57 | 60.35 ± 0.46 |
| w/o speaker gate | 82.81 ± 0.56 | 77.41 ± 0.53 | 64.76 ± 0.30 | 58.76 ± 0.34 |
| Shuffled speakers | 83.01 ± 0.42 | 77.36 ± 0.71 | 65.13 ± 0.26 | 58.96 ± 0.34 |
| No graph | 82.65 ± 0.63 | 77.10 ± 0.45 | 66.23 ± 0.25 | 59.32 ± 0.23 |
| No same-modality | 84.05 ± 0.43 | 75.21 ± 0.74 | 67.25 ± 0.60 | 57.31 ± 0.30 |
| Local-only | 70.54 ± 0.33 | 67.79 ± 0.24 | 53.01 ± 0.32 | 50.59 ± 0.55 |
| Context-only | 83.88 ± 0.32 | 78.37 ± 0.54 | 67.19 ± 0.44 | 60.07 ± 0.45 |

## DMGC against the re-run baselines

Δ = DMGC − baseline (seeds where DMGC is higher, paired t-test).

| Baseline | IE4 R8 WF1 | IE4 F6 WA | IE6 R8 WF1 | IE6 F6 WA |
|---|---:|---:|---:|---:|
| MoMKE* | +6.85 (5/5, p<.001) | +1.17 (5/5, p=0.019) | +9.85 (5/5, p<.001) | +2.90 (5/5, p=0.003) |
| GCNet* | +2.75 (5/5, p=0.015) | +5.03 (5/5, p=0.003) | +13.81 (5/5, p=0.034) | +11.47 (5/5, p=0.009) |
| SDR-GNN* | +1.29 (5/5, p=0.044) | +3.49 (5/5, p=0.041) | +6.41 (5/5, p=0.005) | +7.78 (5/5, p=0.003) |

## Ablations against DMGC

Δ = ablation − DMGC (seeds where the ablation is higher, paired t-test).

| Ablation | IE4 R8 WF1 | IE4 F6 WA | IE6 R8 WF1 | IE6 F6 WA |
|---|---:|---:|---:|---:|
| w/o speaker gate | -1.27 (0/5, p<.001) | -1.04 (0/5, p=0.006) | -2.71 (0/5, p<.001) | -1.59 (0/5, p=0.005) |
| Shuffled speakers | -1.07 (0/5, p<.001) | -1.09 (0/5, p=0.008) | -2.34 (0/5, p<.001) | -1.39 (0/5, p=0.002) |
| No graph | -1.44 (0/5, p=0.003) | -1.35 (0/5, p=0.002) | -1.25 (0/5, p=0.013) | -1.03 (1/5, p=0.024) |
| No same-modality | -0.03 (2/5, p=0.769) | -3.24 (0/5, p<.001) | -0.22 (1/5, p=0.148) | -3.04 (0/5, p<.001) |
| Local-only | -13.54 (0/5, p<.001) | -10.66 (0/5, p<.001) | -14.46 (0/5, p<.001) | -9.76 (0/5, p<.001) |
| Context-only | -0.21 (2/5, p=0.458) | -0.08 (2/5, p=0.823) | -0.28 (2/5, p=0.317) | -0.27 (1/5, p=0.204) |

No same-modality, text only (WA): IE4 -8.35 (0/5, p<.001); IE6 -8.43 (0/5, p<.001).

MELD, DMGC − w/o speaker gate, R8 WF1: +0.18 (5/5, p=0.006).

## DMGC, all tasks

| Task | R8 Acc | R8 WF1 | F6 WA | F6 UA |
|---|---:|---:|---:|---:|
| IE4 | 84.17 ± 0.62 | 84.09 ± 0.59 | 78.45 ± 0.76 | 78.03 ± 0.69 |
| IE6 | 68.00 ± 0.56 | 67.47 ± 0.57 | 60.35 ± 0.46 | 56.65 ± 0.58 |
| MELD | 60.37 ± 0.13 | 57.55 ± 0.13 | 57.15 ± 0.11 | 32.13 ± 0.28 |

## DMGC, fixed subsets (WA)

| Kept | IE4 | IE6 | MELD |
|---|---:|---:|---:|
| TAV | 87.24 ± 0.45 | 71.34 ± 0.84 | 67.05 ± 0.34 |
| TA | 84.72 ± 0.57 | 71.44 ± 0.21 | 66.59 ± 0.11 |
| TV | 85.27 ± 0.55 | 67.58 ± 0.97 | 66.68 ± 0.13 |
| AV | 79.87 ± 0.82 | 59.37 ± 1.98 | 49.96 ± 0.24 |
| T | 79.90 ± 0.52 | 66.62 ± 0.55 | 65.95 ± 0.30 |
| A | 72.43 ± 2.19 | 54.70 ± 1.74 | 45.57 ± 0.80 |
| V | 68.53 ± 0.82 | 42.38 ± 2.09 | 48.15 ± 0.06 |

## Fixed subsets, DMGC and re-run baselines (WA)

| Task, model | TAV | TA | TV | AV | T | A | V |
|---|---:|---:|---:|---:|---:|---:|---:|
| IE4 DMGC | 87.24 | 84.72 | 85.27 | 79.87 | 79.90 | 72.43 | 68.53 |
| IE4 MoMKE* | 83.14 | 84.79 | 81.77 | 71.73 | 82.11 | 77.47 | 65.82 |
| IE4 GCNet* | 83.43 | 81.48 | 82.88 | 72.09 | 79.73 | 56.26 | 68.12 |
| IE4 SDR-GNN* | 84.06 | 80.31 | 83.27 | 74.60 | 78.20 | 62.27 | 71.15 |
| IE6 DMGC | 71.34 | 71.44 | 67.58 | 59.37 | 66.62 | 54.70 | 42.38 |
| IE6 MoMKE* | 64.95 | 67.26 | 62.81 | 51.46 | 64.88 | 53.67 | 44.60 |
| IE6 GCNet* | 56.09 | 55.16 | 55.54 | 46.36 | 53.73 | 38.72 | 43.78 |
| IE6 SDR-GNN* | 63.04 | 59.10 | 62.23 | 48.63 | 57.47 | 43.46 | 44.50 |

## DMGC per missing rate

| Row | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | R8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IE4 Acc | 87.24 | 86.85 | 85.77 | 85.82 | 84.48 | 82.37 | 81.32 | 79.48 | 84.17 ± 0.62 |
| IE4 WF1 | 87.17 | 86.76 | 85.70 | 85.77 | 84.44 | 82.37 | 81.19 | 79.29 | 84.09 ± 0.59 |
| IE6 Acc | 71.34 | 71.21 | 70.65 | 68.82 | 67.46 | 66.61 | 63.39 | 64.51 | 68.00 ± 0.56 |
| IE6 WF1 | 70.94 | 70.81 | 70.05 | 68.01 | 66.75 | 66.44 | 62.90 | 63.89 | 67.47 ± 0.57 |

The baseline logs are not stored in this repository.
