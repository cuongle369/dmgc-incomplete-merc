# Paper numbers: epoch selected on validation

**Main result.** One epoch per run, the first with the highest full-modality validation WF1, used for every test condition. Every variant and baseline selects its own epoch.

Existing runs, no extra training: seeds [42, 1234, 31415, 777, 2026], IEMOCAP Session 5 test fold, MELD official split trained on the train split. Mean ± sample SD over seeds. R8: mean over missing rates 0.0–0.7. F6: mean over the six incomplete fixed subsets. MoMKE is selected within its second stage; SDR-GNN is the 200-epoch run.

## Baselines and component study

| Model | IE4 R8 WF1 | IE4 F6 WA | IE6 R8 WF1 | IE6 F6 WA |
|---|---:|---:|---:|---:|
| MoMKE* | 75.26 ± 0.28 | 73.42 ± 0.44 | 55.85 ± 0.62 | 54.18 ± 1.05 |
| GCNet* | 79.58 ± 1.87 | 66.53 ± 2.00 | 51.05 ± 8.97 | 42.88 ± 5.62 |
| SDR-GNN* | 81.16 ± 0.88 | 69.58 ± 2.57 | 58.63 ± 3.64 | 47.93 ± 3.89 |
| DMGC | 82.51 ± 0.71 | 75.13 ± 1.42 | 65.19 ± 0.80 | 56.92 ± 0.68 |
| w/o speaker gate | 80.77 ± 1.27 | 74.26 ± 1.17 | 63.51 ± 0.70 | 56.54 ± 0.91 |
| Shuffled speakers | 81.20 ± 0.92 | 74.58 ± 0.90 | 62.97 ± 0.49 | 55.92 ± 1.01 |
| No graph | 80.89 ± 0.61 | 73.77 ± 0.59 | 64.14 ± 1.13 | 56.18 ± 1.02 |
| No same-modality | 82.21 ± 0.53 | 72.03 ± 0.57 | 65.11 ± 0.89 | 53.69 ± 0.39 |
| Local-only | 68.03 ± 0.71 | 64.41 ± 0.79 | 51.54 ± 0.75 | 48.34 ± 0.63 |
| Context-only | 81.76 ± 0.71 | 74.67 ± 0.96 | 65.07 ± 1.08 | 56.95 ± 1.16 |

## DMGC against the re-run baselines

Δ = DMGC − baseline (seeds where DMGC is higher, paired t-test).

| Baseline | IE4 R8 WF1 | IE4 F6 WA | IE6 R8 WF1 | IE6 F6 WA |
|---|---:|---:|---:|---:|
| MoMKE* | +7.25 (5/5, p<.001) | +1.70 (5/5, p=0.084) | +9.34 (5/5, p<.001) | +2.74 (5/5, p=0.004) |
| GCNet* | +2.93 (5/5, p=0.048) | +8.60 (5/5, p<.001) | +14.14 (5/5, p=0.024) | +14.05 (5/5, p=0.004) |
| SDR-GNN* | +1.35 (4/5, p=0.108) | +5.55 (5/5, p=0.021) | +6.55 (5/5, p=0.009) | +8.99 (5/5, p=0.009) |

## Ablations against DMGC

Δ = ablation − DMGC (seeds where the ablation is higher, paired t-test).

| Ablation | IE4 R8 WF1 | IE4 F6 WA | IE6 R8 WF1 | IE6 F6 WA |
|---|---:|---:|---:|---:|
| w/o speaker gate | -1.74 (0/5, p=0.013) | -0.86 (2/5, p=0.276) | -1.68 (0/5, p=0.013) | -0.39 (1/5, p=0.553) |
| Shuffled speakers | -1.31 (0/5, p=0.003) | -0.55 (2/5, p=0.361) | -2.22 (0/5, p=0.017) | -1.00 (1/5, p=0.082) |
| No graph | -1.62 (0/5, p=0.041) | -1.35 (2/5, p=0.184) | -1.04 (1/5, p=0.151) | -0.74 (2/5, p=0.226) |
| No same-modality | -0.30 (2/5, p=0.455) | -3.10 (0/5, p=0.011) | -0.08 (3/5, p=0.866) | -3.23 (0/5, p=0.002) |
| Local-only | -14.48 (0/5, p<.001) | -10.72 (0/5, p<.001) | -13.64 (0/5, p<.001) | -8.59 (0/5, p<.001) |
| Context-only | -0.74 (2/5, p=0.119) | -0.45 (2/5, p=0.488) | -0.11 (2/5, p=0.863) | +0.02 (2/5, p=0.974) |

No same-modality, text only (WA): IE4 -7.72 (0/5, p=0.003); IE6 -8.84 (0/5, p<.001).

MELD, DMGC − w/o speaker gate, R8 WF1: +0.22 (5/5, p=0.004).

## DMGC, all tasks

| Task | R8 Acc | R8 WF1 | F6 WA | F6 UA |
|---|---:|---:|---:|---:|
| IE4 | 82.56 ± 0.78 | 82.51 ± 0.71 | 75.13 ± 1.42 | 75.17 ± 1.18 |
| IE6 | 65.53 ± 0.59 | 65.19 ± 0.80 | 56.92 ± 0.68 | 53.63 ± 0.81 |
| MELD | 59.57 ± 0.53 | 57.11 ± 0.27 | 55.73 ± 0.76 | 33.31 ± 0.58 |

## DMGC, fixed subsets (WA)

| Kept | IE4 | IE6 | MELD |
|---|---:|---:|---:|
| TAV | 85.90 ± 0.39 | 69.44 ± 0.68 | 66.65 ± 0.35 |
| TA | 82.27 ± 1.73 | 69.23 ± 1.32 | 66.09 ± 0.22 |
| TV | 83.53 ± 0.44 | 65.41 ± 1.58 | 66.03 ± 0.36 |
| AV | 77.97 ± 1.59 | 54.89 ± 2.39 | 48.25 ± 1.64 |
| T | 77.07 ± 1.98 | 63.81 ± 1.72 | 65.13 ± 0.24 |
| A | 66.67 ± 3.73 | 49.57 ± 0.60 | 41.88 ± 1.90 |
| V | 63.26 ± 2.32 | 38.63 ± 3.41 | 47.00 ± 0.79 |

## Fixed subsets, DMGC and re-run baselines (WA)

| Task, model | TAV | TA | TV | AV | T | A | V |
|---|---:|---:|---:|---:|---:|---:|---:|
| IE4 DMGC | 85.90 | 82.27 | 83.53 | 77.97 | 77.07 | 66.67 | 63.26 |
| IE4 MoMKE* | 81.74 | 81.22 | 80.21 | 69.02 | 78.92 | 71.27 | 59.90 |
| IE4 GCNet* | 82.34 | 75.68 | 82.03 | 63.76 | 73.46 | 41.19 | 63.05 |
| IE4 SDR-GNN* | 82.87 | 75.94 | 81.77 | 69.69 | 72.99 | 51.93 | 65.17 |
| IE6 DMGC | 69.44 | 69.23 | 65.41 | 54.89 | 63.81 | 49.57 | 38.63 |
| IE6 MoMKE* | 62.81 | 65.03 | 59.63 | 48.55 | 62.59 | 51.03 | 38.27 |
| IE6 GCNet* | 54.45 | 49.04 | 54.02 | 41.92 | 47.94 | 26.54 | 37.78 |
| IE6 SDR-GNN* | 61.20 | 55.70 | 59.72 | 45.62 | 53.85 | 31.31 | 41.40 |

## DMGC per missing rate

| Row | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | R8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IE4 Acc | 85.90 | 85.19 | 84.53 | 84.32 | 83.05 | 80.52 | 79.44 | 77.58 | 82.56 ± 0.78 |
| IE4 WF1 | 85.82 | 85.10 | 84.43 | 84.25 | 82.99 | 80.53 | 79.42 | 77.53 | 82.51 ± 0.71 |
| IE6 Acc | 69.44 | 69.23 | 68.55 | 66.24 | 64.87 | 64.14 | 60.48 | 61.29 | 65.53 ± 0.59 |
| IE6 WF1 | 69.04 | 68.85 | 68.25 | 65.78 | 64.37 | 64.07 | 60.24 | 60.89 | 65.19 ± 0.80 |

## Selected epoch of DMGC

| Task | 42 | 1234 | 31415 | 777 | 2026 |
|---|---:|---:|---:|---:|---:|
| IE4 | 17 | 20 | 9 | 16 | 32 |
| IE6 | 31 | 36 | 43 | 27 | 36 |
| MELD | 16 | 13 | 15 | 7 | 10 |

The baseline logs are not stored in this repository.
