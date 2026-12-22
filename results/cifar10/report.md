# Results: cifar10

Accuracy in %, mean ± std over seeds (each seed: new init, data order, and new random tying / sparsity).
Protocol: AdamW (wd 2.6e-06), batch 128, constant LR tuned per model (7 LRs × 1 seed(s) on validation), max 100 epochs, early stopping patience 16 on val accuracy (best checkpoint restored), crop+flip augmentation.

## Equal training weights

| model | training weights | inference weights | biases | LR | seeds | train acc | val acc | test acc | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2  CNN | 211,808 | 18,454,912 | 73,738 | 3.00e-04 | 3 | 90.77 ± 0.35 | 84.01 ± 0.38 | **83.78 ± 0.42** | 100 |
| 1  MLP (= training weights) | 213,005 | 213,005 | 270 | 3.00e-04 | 3 | 57.10 ± 1.39 | 54.41 ± 0.86 | **54.42 ± 1.03** | 90 |
| 3  MLP, random tying within layer | 211,809 | 18,451,641 | 8,086 | 1.00e-04 | 3 | 62.29 ± 0.50 | 58.02 ± 0.38 | **57.25 ± 0.60** | 89 |
| 4  MLP, random tying across layers | 211,809 | 18,451,641 | 8,086 | 1.00e-04 | 3 | 62.87 ± 0.86 | 59.18 ± 0.17 | **58.04 ± 0.51** | 95 |
| 5  Random sparse MLP | 211,809 | 211,809 | 8,086 | 1.00e-03 | 3 | 64.72 ± 0.12 | 60.06 ± 0.21 | **59.39 ± 0.08** | 100 |

## Equal inference weights

| model | training weights | inference weights | biases | LR | seeds | train acc | val acc | test acc | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2  CNN | 211,808 | 18,454,912 | 73,738 | 3.00e-04 | 3 | 90.77 ± 0.35 | 84.01 ± 0.38 | **83.78 ± 0.42** | 100 |
| 1  MLP (= inference weights) | 18,451,641 | 18,451,641 | 8,086 | 3.00e-05 | 3 | 81.57 ± 1.70 | 63.32 ± 0.15 | **62.85 ± 0.39** | 99 |
| 3  MLP, random tying within layer | 211,809 | 18,451,641 | 8,086 | 1.00e-04 | 3 | 62.29 ± 0.50 | 58.02 ± 0.38 | **57.25 ± 0.60** | 89 |
| 4  MLP, random tying across layers | 211,809 | 18,451,641 | 8,086 | 1.00e-04 | 3 | 62.87 ± 0.86 | 59.18 ± 0.17 | **58.04 ± 0.51** | 95 |
| 6  Locally connected | 18,454,912 | 18,454,912 | 73,738 | 3.00e-04 | 3 | 89.75 ± 1.60 | 79.71 ± 0.47 | **79.35 ± 0.45** | 97 |

## LR tuning (mean validation accuracy per LR)

| model | 1.00e-05 | 3.00e-05 | 1.00e-04 | 3.00e-04 | 1.00e-03 | 3.00e-03 | 1.00e-02 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2  CNN | 57.44 | 67.98 | 78.64 | **83.76** | 83.46 | 76.54 | 60.16 |
| 1  MLP (= training weights) | 44.48 | 49.68 | 53.64 | **54.18** | 53.60 | 52.72 | 41.78 |
| 1  MLP (= inference weights) | 61.32 | **64.14** | 60.90 | 58.40 | 60.36 | 55.76 | 17.70 |
| 3  MLP, random tying within layer | 51.16 | 56.00 | **58.32** | 57.32 | 56.40 | 52.94 | 22.74 |
| 4  MLP, random tying across layers | 50.62 | 55.48 | **59.22** | 57.26 | 55.26 | 27.48 | 16.22 |
| 5  Random sparse MLP | 39.98 | 46.80 | 53.56 | 57.88 | **60.08** | 59.08 | 55.62 |
| 6  Locally connected | 63.20 | 71.36 | 77.90 | **80.08** | 74.50 | 65.76 | 44.78 |

## Pairwise comparisons of test accuracy (Welch t-test, two-sided)

**Equal training weights**

| A | B | A − B (points) | p-value |
|---|---|---:|---:|
| 3  MLP, random tying within layer | 1  MLP (= training weights) | +2.82 | 0.023 |
| 4  MLP, random tying across layers | 1  MLP (= training weights) | +3.62 | 0.013 |
| 3  MLP, random tying within layer | 5  Random sparse MLP | -2.14 | 0.024 |
| 4  MLP, random tying across layers | 5  Random sparse MLP | -1.35 | 0.042 |
| 5  Random sparse MLP | 1  MLP (= training weights) | +4.97 | 0.014 |
| 2  CNN | 3  MLP, random tying within layer | +26.53 | 1.5e-06 |
| 2  CNN | 4  MLP, random tying across layers | +25.74 | 4.7e-07 |
| 4  MLP, random tying across layers | 3  MLP, random tying within layer | +0.80 | 0.16 |

**Equal inference weights**

| A | B | A − B (points) | p-value |
|---|---|---:|---:|
| 3  MLP, random tying within layer | 1  MLP (= inference weights) | -5.60 | 0.00043 |
| 4  MLP, random tying across layers | 1  MLP (= inference weights) | -4.80 | 0.0003 |
| 2  CNN | 6  Locally connected | +4.43 | 0.00024 |
| 6  Locally connected | 1  MLP (= inference weights) | +16.51 | 1.4e-06 |
| 2  CNN | 1  MLP (= inference weights) | +20.93 | 3.9e-07 |


Final runs that reached the epoch cap: 14 / 21. Summed training time of final runs: 2.61 h.
