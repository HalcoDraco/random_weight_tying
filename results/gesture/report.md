# Results: gesture

Accuracy in %, mean ± std over seeds (each seed: new init, data order, and new random tying / sparsity).
Protocol: AdamW (wd 2.6e-06), batch 128, constant LR tuned per model (13 LRs × 3 seed(s) on validation), max 200 epochs, early stopping patience 16 on val accuracy (best checkpoint restored).

## Equal training weights

| model | training weights | inference weights | biases | LR | seeds | train acc | val acc | test acc | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2  CNN | 77,196 | 2,011,128 | 10,757 | 3.16e-03 | 15 | 84.54 ± 8.21 | 62.26 ± 1.54 | **61.13 ± 1.91** | 82 |
| 1  MLP (= training weights) | 77,113 | 77,113 | 598 | 3.16e-03 | 15 | 82.64 ± 6.70 | 62.59 ± 1.42 | **59.90 ± 1.59** | 98 |
| 3  MLP, random tying within layer | 77,196 | 2,011,315 | 3,111 | 1.00e-03 | 15 | 89.77 ± 5.13 | 65.07 ± 1.20 | **63.21 ± 1.41** | 112 |
| 4  MLP, random tying across layers | 77,196 | 2,011,315 | 3,111 | 1.00e-03 | 15 | 91.06 ± 2.28 | 66.61 ± 0.62 | **64.55 ± 0.92** | 106 |
| 5  Random sparse MLP | 77,196 | 77,196 | 3,111 | 5.62e-03 | 15 | 71.91 ± 5.32 | 59.99 ± 0.87 | **57.66 ± 1.10** | 89 |

## Equal inference weights

| model | training weights | inference weights | biases | LR | seeds | train acc | val acc | test acc | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2  CNN | 77,196 | 2,011,128 | 10,757 | 3.16e-03 | 15 | 84.54 ± 8.21 | 62.26 ± 1.54 | **61.13 ± 1.91** | 82 |
| 1  MLP (= inference weights) | 2,011,315 | 2,011,315 | 3,111 | 1.00e-03 | 15 | 91.75 ± 4.04 | 66.09 ± 1.31 | **63.40 ± 1.64** | 103 |
| 3  MLP, random tying within layer | 77,196 | 2,011,315 | 3,111 | 1.00e-03 | 15 | 89.77 ± 5.13 | 65.07 ± 1.20 | **63.21 ± 1.41** | 112 |
| 4  MLP, random tying across layers | 77,196 | 2,011,315 | 3,111 | 1.00e-03 | 15 | 91.06 ± 2.28 | 66.61 ± 0.62 | **64.55 ± 0.92** | 106 |
| 6  Locally connected | 2,011,128 | 2,011,128 | 10,757 | 3.16e-03 | 15 | 82.16 ± 7.04 | 60.76 ± 1.34 | **59.51 ± 1.50** | 98 |

## LR tuning (mean validation accuracy per LR)

| model | 3.16e-05 | 5.62e-05 | 1.00e-04 | 1.78e-04 | 3.16e-04 | 5.62e-04 | 1.00e-03 | 1.78e-03 | 3.16e-03 | 5.62e-03 | 1.00e-02 | 1.78e-02 | 3.16e-02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2  CNN | 50.57 | 52.00 | 53.48 | 55.17 | 58.78 | 59.92 | 61.31 | 62.41 | **63.50** | 60.40 | 48.57 | 53.50 | 44.68 |
| 1  MLP (= training weights) | 45.04 | 51.62 | 51.84 | 55.67 | 56.60 | 57.19 | 59.01 | 62.66 | **62.91** | 62.13 | 60.19 | 56.86 | 55.32 |
| 1  MLP (= inference weights) | 54.35 | 54.37 | 56.46 | 58.40 | 60.68 | 66.25 | **66.69** | 66.08 | 64.66 | 62.70 | 59.33 | 57.74 | 54.81 |
| 3  MLP, random tying within layer | 45.70 | 52.24 | 54.90 | 57.13 | 60.10 | 63.31 | **65.34** | 65.32 | 62.64 | 29.87 | 29.87 | 38.63 | 29.87 |
| 4  MLP, random tying across layers | 48.75 | 53.10 | 56.35 | 58.38 | 61.37 | 63.42 | **66.98** | 66.81 | 65.59 | 62.68 | 59.18 | 46.75 | 42.45 |
| 5  Random sparse MLP | 29.87 | 29.87 | 34.87 | 46.92 | 51.98 | 54.77 | 56.31 | 58.86 | 59.87 | **60.80** | 59.58 | 57.36 | 53.90 |
| 6  Locally connected | 51.88 | 52.89 | 53.97 | 54.01 | 56.14 | 60.87 | 60.93 | 61.37 | **61.43** | 58.04 | 54.68 | 52.07 | 51.31 |

## Pairwise comparisons of test accuracy (Welch t-test, two-sided)

**Equal training weights**

| A | B | A − B (points) | p-value |
|---|---|---:|---:|
| 3  MLP, random tying within layer | 1  MLP (= training weights) | +3.30 | 1.8e-06 |
| 4  MLP, random tying across layers | 1  MLP (= training weights) | +4.65 | 1.4e-09 |
| 3  MLP, random tying within layer | 5  Random sparse MLP | +5.55 | 3.2e-12 |
| 4  MLP, random tying across layers | 5  Random sparse MLP | +6.90 | 5.8e-17 |
| 5  Random sparse MLP | 1  MLP (= training weights) | -2.24 | 0.00014 |
| 2  CNN | 3  MLP, random tying within layer | -2.07 | 0.0023 |
| 2  CNN | 4  MLP, random tying across layers | -3.42 | 4e-06 |
| 4  MLP, random tying across layers | 3  MLP, random tying within layer | +1.35 | 0.0049 |

**Equal inference weights**

| A | B | A − B (points) | p-value |
|---|---|---:|---:|
| 3  MLP, random tying within layer | 1  MLP (= inference weights) | -0.20 | 0.73 |
| 4  MLP, random tying across layers | 1  MLP (= inference weights) | +1.15 | 0.027 |
| 2  CNN | 6  Locally connected | +1.63 | 0.015 |
| 6  Locally connected | 1  MLP (= inference weights) | -3.90 | 2.4e-07 |
| 2  CNN | 1  MLP (= inference weights) | -2.27 | 0.0017 |


Final runs that reached the epoch cap: 0 / 105. Summed training time of final runs: 0.99 h.
