## Weight counts: gesture

CNN: training weights T = 77,196, inference weights I = 2,011,128 (ratio I/T = 26.05)
MLP widths matched to T: [32, 128, 172, 172, 121, 5];  matched to I: [32, 670, 901, 901, 634, 5]

| model | architecture | training weights | inference weights | biases | norm params | Δtrain vs CNN | Δinfer vs CNN |
|---|---|---:|---:|---:|---:|---:|---:|
| 2  CNN | conv1d k3 ch[84, 84, 84, 84] stride[1, 1, 1, 1] + dense head | 77,196 | 2,011,128 | 10,757 | 0 | +0.00% ✓ | +0.00% ✓ |
| 1  MLP (= training weights) | widths 32-128-172-172-121-5 | 77,113 | 77,113 | 598 | 0 | -0.11% ✓ | -96.17% |
| 1  MLP (= inference weights) | widths 32-670-901-901-634-5 | 2,011,315 | 2,011,315 | 3,111 | 0 | +2505.47% | +0.01% ✓ |
| 3  MLP, random tying within layer | widths 32-670-901-901-634-5 | 77,196 | 2,011,315 | 3,111 | 0 | +0.00% ✓ | +0.01% ✓ |
| 4  MLP, random tying across layers | widths 32-670-901-901-634-5 | 77,196 | 2,011,315 | 3,111 | 0 | +0.00% ✓ | +0.01% ✓ |
| 5  Random sparse MLP | widths 32-670-901-901-634-5 | 77,196 | 77,196 | 3,111 | 0 | +0.00% ✓ | -96.16% |
| 6  Locally connected | local1d k3 ch[84, 84, 84, 84] stride[1, 1, 1, 1] + dense head | 2,011,128 | 2,011,128 | 10,757 | 0 | +2505.22% | +0.00% ✓ |

✓ = matched quantity (must be within 2% of the CNN)

verified: cnn conv layers' dense-equivalent non-zeros == counted inference weights
verified: lcn conv layers' dense-equivalent non-zeros == counted inference weights
2% CHECK: PASSED
