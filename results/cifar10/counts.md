## Weight counts: cifar10

CNN: training weights T = 211,808, inference weights I = 18,454,912 (ratio I/T = 87.13)
MLP widths matched to T: [3072, 65, 65, 65, 65, 10];  matched to I: [3072, 2019, 2019, 2019, 2019, 10]

| model | architecture | training weights | inference weights | biases | norm params | Δtrain vs CNN | Δinfer vs CNN |
|---|---|---:|---:|---:|---:|---:|---:|
| 2  CNN | conv2d k3 ch[32, 64, 64, 128] stride[1, 2, 1, 2] + dense head | 211,808 | 18,454,912 | 73,738 | 0 | +0.00% ✓ | +0.00% ✓ |
| 1  MLP (= training weights) | widths 3072-65-65-65-65-10 | 213,005 | 213,005 | 270 | 0 | +0.57% ✓ | -98.85% |
| 1  MLP (= inference weights) | widths 3072-2019-2019-2019-2019-10 | 18,451,641 | 18,451,641 | 8,086 | 0 | +8611.49% | -0.02% ✓ |
| 3  MLP, random tying within layer | widths 3072-2019-2019-2019-2019-10 | 211,809 | 18,451,641 | 8,086 | 0 | +0.00% ✓ | -0.02% ✓ |
| 4  MLP, random tying across layers | widths 3072-2019-2019-2019-2019-10 | 211,809 | 18,451,641 | 8,086 | 0 | +0.00% ✓ | -0.02% ✓ |
| 5  Random sparse MLP | widths 3072-2019-2019-2019-2019-10 | 211,809 | 211,809 | 8,086 | 0 | +0.00% ✓ | -98.85% |
| 6  Locally connected | local2d k3 ch[32, 64, 64, 128] stride[1, 2, 1, 2] + dense head | 18,454,912 | 18,454,912 | 73,738 | 0 | +8613.04% | +0.00% ✓ |

✓ = matched quantity (must be within 2% of the CNN)

verified: cnn conv layers' dense-equivalent non-zeros == counted inference weights
verified: lcn conv layers' dense-equivalent non-zeros == counted inference weights
2% CHECK: PASSED
