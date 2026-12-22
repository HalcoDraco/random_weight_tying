<div align="center">

# Random Weight Tying in MLPs

**Does tying an MLP's weights at random help, the way a CNN's structured tying does?**

A controlled comparison on tabular data (Gesture Phase) and images (CIFAR-10),
at matched numbers of *training* and *inference* weights.

![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white)
![PyTorch 2.2](https://img.shields.io/badge/pytorch-2.2-ee4c2c?logo=pytorch&logoColor=white)
![Compute](https://img.shields.io/badge/compute-~4%20GPU--hours-555555)

</div>

---

## TL;DR

A CNN can be read as an MLP in which most connections are fixed to zero (locality) and the rest are
**tied**: the same kernel weight is reused at every position. This repository asks whether tying an
MLP's weights **at random**, with no structure behind it, also helps. It compares random tying against a
CNN, a locally connected network, dense MLPs and a random sparse MLP, all at matched weight counts.

| | Gesture Phase (tabular) | CIFAR-10 (images) |
|---|---|---|
| **Random tying vs. dense MLP with the same training weights** | **+3.3 to +4.7 points** (p < 1e-5) | **+2.8 to +3.6 points** (p < 0.05) |
| **Random tying vs. dense MLP with the same inference weights** | equal or better (**+1.15**, p = 0.03), with 26× fewer distinct weights | **−4.8 to −5.6 points** |
| **Random tying vs. random sparse MLP (same widths, no tying)** | **+5.6 to +6.9 points**: the gain comes from tying, not width | **−1.4 to −2.1 points** |
| **CNN (structured tying)** | below the wide dense MLP (−2.3) and both tied MLPs | far ahead of every MLP (**+21 to +29 points**) |

- **On tabular data, random tying is the best model in both comparisons.** It keeps the accuracy of a
  2M-weight MLP while training only 77K distinct weights.
- **On images it is not a substitute for structure.** Random tying beats only the narrow dense MLP. The
  CNN's structured tying is worth about 26 points.

---

## Contents

- [Background](#background)
- [Models](#models)
- [Counting weights and matching models](#counting-weights-and-matching-models)
- [Training protocol](#training-protocol)
- [Results: Gesture Phase](#results-gesture-phase)
- [Results: CIFAR-10](#results-cifar-10)
- [Conclusions](#conclusions)
- [Limitations](#limitations)
- [Reproducing](#reproducing)
- [References](#references)

---

## Background

A convolutional layer is a special fully connected layer. Write it out as a dense matrix from every input
unit (channel × position) to every output unit:

- **Locality:** almost every entry is fixed to zero, because each output unit only sees a small window.
- **Tying:** the remaining entries repeat the same few kernel values. Each kernel weight is *one* trainable
  parameter used at *many* positions.

That structure is chosen to match images, where the same local pattern can appear anywhere. The question
here is whether the **tying alone** is useful even when it ignores the data's structure: what if an MLP's
weight positions are grouped **at random** and each group shares one value?

All tied layers in this repository have the form

$$W^{(l)}_{ij} \;=\; c_l\,\theta_{g_l(i,j)},$$

where $\theta$ is the vector of trainable weights, $g_l$ assigns every position $(i,j)$ of layer $l$ to a
group, and $c_l$ is a fixed per-layer scale.

---

## Models

| # | Model | Description |
|:-:|---|---|
| 1 | **Dense MLP** | A plain MLP, trained at two sizes: *narrow*, with the CNN's number of training weights, and *wide*, with the CNN's number of inference weights. |
| 2 | **CNN** | 1D convolutions over the 32 features (Gesture Phase) or 2D convolutions (CIFAR-10), kernel size 3. |
| 3 | **Random tying, within layer** | The wide MLP. In each layer, the weight positions are shuffled and dealt round-robin into groups, so group sizes differ by at most one. Every position in a group shares one weight. Every layer has the same ratio of inference to training weights. |
| 4 | **Random tying, across layers** | Like model 3, but the positions of *all* layers are shuffled and dealt together, so one weight can appear in several layers. A fixed per-layer factor $c_l$ gives each layer the standard deviation of its usual initialization. |
| 5 | **Random sparse MLP** *(control)* | The wide MLP's widths, but only a fixed random subset of connections exists, with as many per layer as model 3 has groups. No tying. Tests whether a gain comes from tying or just from wider layers. |
| 6 | **Locally connected network** *(control)* | The CNN's exact connections, but every position has its own kernel. Separates the effect of locality from the effect of tying. |

The random groups (models 3 and 4) and connection sets (model 5) are drawn once, before training, and stay
fixed. Every seed draws new ones. Groups are dealt rather than built by tying random pairs one after another,
because chained pairs merge into a few huge groups.

---

## Counting weights and matching models

| Term | Definition |
|---|---|
| **Training weights** | Distinct trainable weights. A tied group counts once. |
| **Inference weights** | Weights used in a forward pass. A tied weight counts once per position it occupies. |
| Not counted | Connections fixed to zero, including CNN kernel taps that fall on padding. |
| Reported separately | Biases (one per unit, never tied) and normalization parameters (none). |

A CNN has few training weights and many inference weights. A dense MLP has the same number of both.

**Matching procedure.** The CNN is designed first and both of its counts are measured. Every other model is
built to match one or both:

```
                     training weights   inference weights
CNN                        T                   I
Random tying (3, 4)        T                   I        ← matches both at once
Dense MLP, narrow          T                   T
Random sparse MLP          T                   T
Dense MLP, wide            I                   I
Locally connected          I                   I
```

The wide MLP scales a width profile until its dense weight count equals I. Models 3–5 reuse those widths.
The narrow MLP scales the same profile to T. All MLPs of a dataset have the CNN's depth.

| | Gesture Phase | CIFAR-10 |
|---|---|---|
| **CNN** | 4 × Conv1d(k=3, 84 channels, same padding) → flatten → linear(5) | Conv 3→32 → 32→64 (stride 2) → 64→64 → 64→128 (stride 2), k=3 → flatten → linear(10) |
| **CNN training / inference weights** | 77,196 / 2,011,128 (ratio 26) | 211,808 / 18,454,912 (ratio 87) |
| **Wide MLP widths** (models 1-wide, 3, 4, 5) | 32-670-901-901-634-5 | 3072-2019-2019-2019-2019-10 |
| **Narrow MLP widths** | 32-128-172-172-121-5 | 3072-65-65-65-65-10 |

Before any training, `run.py counts` prints the full count table for every model and checks four things:
- every matched count is within 2% of the CNN's (the largest gap is 0.6%);
- the tied groups' sizes differ by at most one;
- the parameter totals add up;
- the CNN and locally connected inference counts are correct. It checks these by building each layer's
  dense-equivalent matrix and counting its non-zero entries.

The full tables are in [`results/gesture/counts.md`](results/gesture/counts.md) and
[`results/cifar10/counts.md`](results/cifar10/counts.md).

---

## Training protocol

All models of a dataset share the same data split, preprocessing, augmentation, optimizer, epoch budget
and stopping rule. Only the learning rate is tuned per model, because tying changes the effective size of
an update.

| | Gesture Phase | CIFAR-10 |
|---|---|---|
| **Data** | [OpenML 4538](https://www.openml.org/d/4538): 9,873 rows, 32 features, 5 classes | Official CIFAR-10 |
| **Split** (train / val / test) | 6,318 / 1,580 / 1,975, stratified, fixed seed | 45,000 / 5,000 / 10,000 (val split from the training set) |
| **Preprocessing** | Quantile transform to a normal distribution, fit on train (as in [1]) | Per-channel standardization |
| **Augmentation** | None | Random crop (4-pixel padding) and horizontal flip |
| **Optimizer** | AdamW, constant LR, weight decay 2.6e-6 (on weights only), batch 128 | same |
| **Stopping** | Early stopping on validation accuracy, patience 16, best checkpoint restored, max 200 epochs | same, max 100 epochs |
| **LR tuning** | 13 LRs from 3.2e-5 to 3.2e-2 (quarter-decade steps), 3 seeds each | 7 LRs from 1e-5 to 1e-2 (half-decade steps), 1 seed each |
| **Final runs** | 15 seeds at the selected LR | 3 seeds at the selected LR |

- **LR selection.** The LR with the best mean validation accuracy is selected. The test set is only used by
  the final runs. No selected LR lies at the edge of its grid. (The CIFAR-10 grid first started at 3e-5. The
  wide MLP picked that edge, so 1e-5 was added for *every* model and all LRs were re-selected. None changed.)
- **Seeds.** Each final seed draws a new initialization, a new data order, and new random groups or
  connections.

**Design decisions**, all applied identically across models:

- **No normalization layers.** The reference tuned MLP has none. Per-channel BatchNorm in a CNN would
  also tie its parameters across positions.
- **Untied biases everywhere.** The CNN and the locally connected network have one bias per unit
  (channel × position). The CNN then differs from the locally connected network *only* in weight tying.
- **Strided convolutions instead of pooling.** With these, the CNN is *exactly* a sparse MLP with tied
  weights and ReLUs, and the locally connected network is exactly a sparse MLP.
- **Initialization.** PyTorch defaults, $\mathcal{U}(\pm 1/\sqrt{\text{fan-in}})$.
  - The shared weights of model 4 are scaled by the fixed factor $c_l$, so every layer starts at its usual
    standard deviation.
  - The sparse MLP is initialized from its effective fan-in. With the dense fan-in, the signal would shrink
    with depth.

---

## Results: Gesture Phase

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gesture_dark.png">
    <img src="assets/gesture_light.png" width="800"
         alt="Dot plot of Gesture Phase test accuracy, mean and standard deviation over 15 seeds. At equal training weights: random tying across layers 64.6, within layer 63.2, CNN 61.1, narrow dense MLP 59.9, random sparse MLP 57.7. At equal inference weights: random tying across layers 64.6, wide dense MLP 63.4, random tying within layer 63.2, CNN 61.1, locally connected 59.5.">
  </picture>
</p>

Accuracy in %, mean ± std over **15 seeds**.

**Equal training weights (~77K)**

| Model | Training weights | Inference weights | LR | Train acc | Test acc |
|---|--:|--:|--:|--:|--:|
| Random tying, across layers | 77,196 | 2,011,315 | 1.0e-3 | 91.06 ± 2.28 | **64.55 ± 0.92** |
| Random tying, within layer | 77,196 | 2,011,315 | 1.0e-3 | 89.77 ± 5.13 | 63.21 ± 1.41 |
| CNN | 77,196 | 2,011,128 | 3.2e-3 | 84.54 ± 8.21 | 61.13 ± 1.91 |
| Dense MLP (narrow) | 77,113 | 77,113 | 3.2e-3 | 82.64 ± 6.70 | 59.90 ± 1.59 |
| Random sparse MLP | 77,196 | 77,196 | 5.6e-3 | 71.91 ± 5.32 | 57.66 ± 1.10 |

**Equal inference weights (~2.0M)**

| Model | Training weights | Inference weights | LR | Train acc | Test acc |
|---|--:|--:|--:|--:|--:|
| Random tying, across layers | 77,196 | 2,011,315 | 1.0e-3 | 91.06 ± 2.28 | **64.55 ± 0.92** |
| Dense MLP (wide) | 2,011,315 | 2,011,315 | 1.0e-3 | 91.75 ± 4.04 | 63.40 ± 1.64 |
| Random tying, within layer | 77,196 | 2,011,315 | 1.0e-3 | 89.77 ± 5.13 | 63.21 ± 1.41 |
| CNN | 77,196 | 2,011,128 | 3.2e-3 | 84.54 ± 8.21 | 61.13 ± 1.91 |
| Locally connected | 2,011,128 | 2,011,128 | 3.2e-3 | 82.16 ± 7.04 | 59.51 ± 1.50 |

<details>
<summary><b>Pairwise tests</b> (Welch t-test on test accuracy, two-sided, 15 vs 15 seeds)</summary>

| Comparison | Δ (points) | p |
|---|--:|--:|
| Random tying, across layers vs. dense MLP (narrow) | +4.65 | 1.4e-9 |
| Random tying, within layer vs. dense MLP (narrow) | +3.30 | 1.8e-6 |
| Random tying, across layers vs. random sparse MLP | +6.90 | 5.8e-17 |
| Random tying, within layer vs. random sparse MLP | +5.55 | 3.2e-12 |
| Random sparse MLP vs. dense MLP (narrow) | −2.24 | 1.4e-4 |
| Random tying, across layers vs. dense MLP (wide) | +1.15 | 0.027 |
| Random tying, within layer vs. dense MLP (wide) | −0.20 | 0.73 |
| Random tying, across vs. within layer | +1.35 | 0.005 |
| CNN vs. locally connected | +1.63 | 0.015 |
| Locally connected vs. dense MLP (wide) | −3.90 | 2.4e-7 |
| CNN vs. dense MLP (wide) | −2.27 | 0.002 |

</details>

**Sanity check.** Our wide dense MLP has essentially the published tuned MLP's architecture, and it reaches
**63.40%**, against the reported **63.2%** [1]. Gradient-boosted trees remain ahead of every network here
(CatBoost 68.3%, XGBoost 67.8% [1]).

---

## Results: CIFAR-10

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cifar10_dark.png">
    <img src="assets/cifar10_light.png" width="800"
         alt="Dot plot of CIFAR-10 test accuracy, mean and standard deviation over 3 seeds. At equal training weights: CNN 83.8, random sparse MLP 59.4, random tying across layers 58.0, within layer 57.3, narrow dense MLP 54.4. At equal inference weights: CNN 83.8, locally connected 79.4, wide dense MLP 62.9, random tying across layers 58.0, within layer 57.3.">
  </picture>
</p>

Accuracy in %, mean ± std over **3 seeds**.

**Equal training weights (~212K)**

| Model | Training weights | Inference weights | LR | Train acc | Test acc |
|---|--:|--:|--:|--:|--:|
| CNN | 211,808 | 18,454,912 | 3e-4 | 90.77 ± 0.35 | **83.78 ± 0.42** |
| Random sparse MLP | 211,809 | 211,809 | 1e-3 | 64.72 ± 0.12 | 59.39 ± 0.08 |
| Random tying, across layers | 211,809 | 18,451,641 | 1e-4 | 62.87 ± 0.86 | 58.04 ± 0.51 |
| Random tying, within layer | 211,809 | 18,451,641 | 1e-4 | 62.29 ± 0.50 | 57.25 ± 0.60 |
| Dense MLP (narrow) | 213,005 | 213,005 | 3e-4 | 57.10 ± 1.39 | 54.42 ± 1.03 |

**Equal inference weights (~18.5M)**

| Model | Training weights | Inference weights | LR | Train acc | Test acc |
|---|--:|--:|--:|--:|--:|
| CNN | 211,808 | 18,454,912 | 3e-4 | 90.77 ± 0.35 | **83.78 ± 0.42** |
| Locally connected | 18,454,912 | 18,454,912 | 3e-4 | 89.75 ± 1.60 | 79.35 ± 0.45 |
| Dense MLP (wide) | 18,451,641 | 18,451,641 | 3e-5 | 81.57 ± 1.70 | 62.85 ± 0.39 |
| Random tying, across layers | 211,809 | 18,451,641 | 1e-4 | 62.87 ± 0.86 | 58.04 ± 0.51 |
| Random tying, within layer | 211,809 | 18,451,641 | 1e-4 | 62.29 ± 0.50 | 57.25 ± 0.60 |

<details>
<summary><b>Pairwise tests</b> (Welch t-test on test accuracy, two-sided, 3 vs 3 seeds)</summary>

| Comparison | Δ (points) | p |
|---|--:|--:|
| Random tying, across layers vs. dense MLP (narrow) | +3.62 | 0.013 |
| Random tying, within layer vs. dense MLP (narrow) | +2.82 | 0.023 |
| Random tying, across layers vs. random sparse MLP | −1.35 | 0.042 |
| Random tying, within layer vs. random sparse MLP | −2.14 | 0.024 |
| Random tying, across layers vs. dense MLP (wide) | −4.80 | 3.0e-4 |
| Random tying, within layer vs. dense MLP (wide) | −5.60 | 4.3e-4 |
| Random tying, across vs. within layer | +0.80 | 0.16 |
| CNN vs. random tying, across layers | +25.74 | 4.7e-7 |
| CNN vs. locally connected | +4.43 | 2.4e-4 |
| Locally connected vs. dense MLP (wide) | +16.51 | 1.4e-6 |

</details>

---

## Conclusions

1. **Random tying beats a dense MLP with the same training weights on both datasets** (+2.8 to +4.7 points).
   Reusing each trainable weight at many random positions buys a much wider network for the same number of
   distinct weights.

2. **On tabular data that gain comes from tying itself.** The random sparse MLP has the same wide layers and
   the same number of trainable weights, but no tying, and it is the *worst* model on Gesture Phase.
   Tying 2M weights down to 77K distinct values costs nothing: within-layer tying matches the wide dense
   MLP, and across-layer tying beats it by 1.15 points with half the seed-to-seed variance.

3. **On images, random tying is not a substitute for structure.** On CIFAR-10 it falls behind both the
   sparse control and the wide dense MLP. The CNN beats it by about 26 points at identical counts. The
   CNN's advantage decomposes into **locality** (+16.5 points: locally connected vs. dense MLP) and
   **tying on top of locality** (+4.4 points: CNN vs. locally connected).

4. **Structure that helps one domain can hurt another.** On Gesture Phase, imposing locality on unordered
   features costs 3.9 points (locally connected vs. dense MLP). Tying within that locality still helps
   (CNN vs. locally connected, +1.6), but the CNN ends up below the plain MLP.

5. **Across-layer tying is at least as good as within-layer tying**: significantly better on Gesture Phase
   (+1.35, p = 0.005), and not significantly different on CIFAR-10 (+0.8, p = 0.16). It was also more
   robust to large learning rates. On Gesture Phase, within-layer tying drops to about the majority-class
   rate (30–39% validation accuracy) at LR ≥ 5.6e-3.

**One reading of the two regimes.** It is consistent with the numbers, but these experiments don't test it
directly. On Gesture Phase every model overfits (about 90% train vs. 64% test accuracy). There, random tying
works as a strong regularizer: it keeps a wide network's capacity while cutting its degrees of freedom 26×.
On CIFAR-10 within 100 epochs, the tied MLPs *underfit* (about 63% train accuracy). Constraining the weights
without an inductive bias that matches the data then only costs accuracy, whereas the CNN's tying encodes
a prior that fits images: the same local pattern can appear anywhere.

---

## Limitations

- **CIFAR-10 is evaluated at a fixed budget:** constant LR, at most 100 epochs. 14 of 21 final runs reached
  the cap, including all CNN runs, so longer training or an LR schedule would raise absolute numbers. Without
  BatchNorm or pooling, the CNN is deliberately simple. LR tuning used one seed per LR, and the final results
  use 3 seeds.
- **One architecture per dataset**, hence one tying ratio per dataset (26× and 87×). How the effect depends
  on the ratio, depth or width was not explored.
- **Gesture Phase splits rows at random.** Consecutive frames of the same recording can fall in both train
  and test, which makes absolute numbers optimistic for every model. The split has the published sizes, but
  it is not the published split. The wide MLP still reproduces the published accuracy.
- **p-values are not corrected for multiple comparisons.** With 3 seeds, the CIFAR-10 tests are
  approximate.

---

## Reproducing

### Requirements

A CUDA GPU and Python with `torch` (tested with 2.2.1), `numpy`, `scikit-learn` (1.7), `scipy`, and
`matplotlib` (only for the figures).

### Data

The data root defaults to the original cluster path; point `RWT_DATA` at your own directory:

```bash
export RWT_DATA=/path/to/data
mkdir -p $RWT_DATA/gesture $RWT_DATA/cifar10

# Gesture Phase (OpenML 4538), md5 31a6e4f8cdae2b8141c1f754e0366007
curl -L https://openml.org/data/v1/download/1798765/GesturePhaseSegmentationProcessed.arff \
     -o $RWT_DATA/gesture/gesture.arff

# CIFAR-10, md5 c58f30108f718f92721af3b95e74349a
curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | tar xz -C $RWT_DATA/cifar10
```

### Run

Each step of the pipeline is a subcommand of `run.py`:

```bash
python run.py counts --dataset gesture --verify-dense   # count table, 2% check, connectivity check
python run.py tune   --dataset gesture                  # LR grid on the validation set
python run.py select --dataset gesture                  # best LR per model
python run.py final  --dataset gesture                  # final seeds (only step that uses the test set)
python run.py report --dataset gesture                  # results/gesture/report.md
python scripts/plot_results.py                          # figures in assets/
```

On a SLURM cluster, [`slurm/pipeline.sbatch`](slurm/pipeline.sbatch) runs the whole pipeline in one job,
with several worker processes sharing the GPU:

```bash
sbatch -J rwt-gesture --time=01:30:00 slurm/pipeline.sbatch gesture 6   # dataset, workers
sbatch -J rwt-cifar10 --time=03:00:00 slurm/pipeline.sbatch cifar10 3   # submit 2× to split the work
```

- **Adapting the script:** it targets the cluster these results came from. Edit its `#SBATCH` header
  (account, QoS, partition) and its `cd` line, and set `PY` to your Python interpreter.
- **Restarting:** jobs of the same dataset share one pool of runs through lock files, so a crashed or
  timed-out job can simply be resubmitted. Finished runs are skipped and stale locks are cleaned up.
- **Smoke test:** `RWT_DEBUG=1` runs a tiny end-to-end version into `results_debug/`.
- **Cost:** the full study took about 4 GPU-hours on H100 MIG 2g.24gb slices: 0.6 for Gesture Phase and
  3.4 for CIFAR-10.

### Repository layout

```
rwt/
  models.py        tied, sparse, convolutional and locally connected layers; model builders; weight counts
  data.py          datasets, fixed splits, preprocessing, GPU augmentation
  specs.py         architectures, width matching, training configuration
  train.py         training loop (AdamW, early stopping on validation accuracy)
run.py             pipeline: counts → tune → select → final → report
scripts/
  plot_results.py  README figures
slurm/
  pipeline.sbatch  one SLURM job = the full pipeline for one dataset
results/<dataset>/
  counts.md        weight-count table and matching checks
  report.md        both comparison tables, LR-tuning table, pairwise tests
  best_lr/         selected LR per model
  tune/, final/    one JSON per run (accuracies, per-epoch curves, counts)
assets/            figures
```

---

## References

1. Y. Gorishniy, I. Rubachev, V. Khrulkov, A. Babenko. *Revisiting Deep Learning Models for Tabular Data.*
   NeurIPS 2021. Source of the Gesture Phase split sizes, the tuned-MLP configuration and the reference
   results.
2. W. Chen, J. Wilson, S. Tyree, K. Weinberger, Y. Chen. *Compressing Neural Networks with the Hashing
   Trick* (HashedNets). ICML 2015. The closest prior work: random weight sharing within each layer through a
   hash function. Model 3 is similar in spirit, with exactly balanced groups.
3. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Technical report, 2009 (CIFAR-10).
4. Gesture Phase Segmentation (processed). [OpenML dataset 4538](https://www.openml.org/d/4538),
   originally from the UCI Machine Learning Repository.
