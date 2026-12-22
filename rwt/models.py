"""Models for the random-weight-tying experiment.

Every model is a stack of weight layers with ReLU in between; no dropout, no
normalization layers. Every non-input unit has its own bias (biases are never
tied). Default init everywhere is PyTorch's: U(-1/sqrt(fan_in), +1/sqrt(fan_in))
for weights and biases (std = 1/sqrt(3 fan_in)).

Weight accounting (per layer, see `counts()`):
  train_w : distinct trainable weights (a tied group counts once)
  infer_w : weights used at inference (a tied weight counts once per position)
  bias    : biases (reported separately, never tied)
Connections fixed to zero (sparse MLP, CNN/LCN taps that land on padding) count
as neither.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _u(shape, bound):
    return torch.empty(*shape).uniform_(-bound, bound)


# --------------------------------------------------------------------------- MLP layers
class DenseLinear(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        b = 1 / math.sqrt(n_in)
        self.weight = nn.Parameter(_u((n_out, n_in), b))
        self.bias = nn.Parameter(_u((n_out,), b))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)

    def counts(self):
        n = self.n_in * self.n_out
        return dict(train_w=n, infer_w=n, bias=self.n_out)


class TiedLinear(nn.Module):
    """Dense layer whose weights are read from a table: W.flat[p] = scale * table[index[p]].

    Model 3 gives every layer its own table; model 4 passes the same Parameter
    object to all layers (model.parameters() de-duplicates it, so it is trained
    and counted once).
    """

    def __init__(self, n_in, n_out, table, index, scale=1.0, own_table=True):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.table = table
        self.own_table = own_table
        self.register_buffer("index", index.long())
        self.scale = float(scale)
        b = 1 / math.sqrt(n_in)
        self.bias = nn.Parameter(_u((n_out,), b))

    def weight(self):
        return torch.index_select(self.table, 0, self.index).view(self.n_out, self.n_in) * self.scale

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)

    def counts(self):
        return dict(train_w=self.table.numel() if self.own_table else 0,
                    infer_w=self.n_in * self.n_out, bias=self.n_out)


class SparseLinear(nn.Module):
    """Layer where only a fixed random subset of connections exists (no tying)."""

    def __init__(self, n_in, n_out, kept_pos):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.register_buffer("pos", kept_pos.long())
        # init as a layer whose fan-in is the expected number of kept inputs per unit
        fan_in_eff = max(n_in * len(kept_pos) / (n_in * n_out), 1.0)
        b = 1 / math.sqrt(fan_in_eff)
        self.table = nn.Parameter(_u((len(kept_pos),), b))
        self.bias = nn.Parameter(_u((n_out,), b))

    def weight(self):
        w = self.table.new_zeros(self.n_in * self.n_out).scatter(0, self.pos, self.table)
        return w.view(self.n_out, self.n_in)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)

    def counts(self):
        n = self.table.numel()
        return dict(train_w=n, infer_w=n, bias=self.n_out)


class MLP(nn.Module):
    def __init__(self, layers, shared_table=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.shared_table = shared_table  # model 4 only (same object as in each layer)

    def forward(self, x):
        x = x.flatten(1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def counts(self):
        c = dict(train_w=0, infer_w=0, bias=0)
        for layer in self.layers:
            for k, v in layer.counts().items():
                c[k] += v
        if self.shared_table is not None:
            c["train_w"] += self.shared_table.numel()
        c["norm"] = 0
        return c


# --------------------------------------------------------------------------- conv layers
def _out_size(n, k, stride, pad):
    return (n + 2 * pad - k) // stride + 1


def _real_pairs_1d(n_in, k, stride, pad):
    """Number of (output position, kernel tap) pairs whose tap reads a real input (not padding)."""
    n_out = _out_size(n_in, k, stride, pad)
    return sum(1 for o in range(n_out) for t in range(k) if 0 <= o * stride - pad + t < n_in)


def _unfold(x, dim, k, stride, pad):
    """(B, C, *spatial) -> (B, C*k^dim, P) patches."""
    if dim == 1:
        return F.unfold(x.unsqueeze(-1), (k, 1), padding=(pad, 0), stride=(stride, 1))
    return F.unfold(x, k, padding=pad, stride=stride)


class ConvLayer(nn.Module):
    """Convolution: one kernel slides over all positions (weights tied across positions).
    Biases are per unit (channel x position), i.e. untied."""

    def __init__(self, dim, c_in, c_out, k, stride, in_size):
        super().__init__()
        pad = k // 2
        self.dim, self.c_in, self.c_out, self.k, self.stride, self.pad = dim, c_in, c_out, k, stride, pad
        self.in_size, self.out_size = in_size, _out_size(in_size, k, stride, pad)
        conv = nn.Conv1d if dim == 1 else nn.Conv2d
        self.conv = conv(c_in, c_out, k, stride=stride, padding=pad, bias=False)  # default init U(+-1/sqrt(c_in k^d))
        b = 1 / math.sqrt(c_in * k ** dim)
        self.bias = nn.Parameter(_u((c_out,) + (self.out_size,) * dim, b))
        self.real_pairs = _real_pairs_1d(in_size, k, stride, pad) ** dim

    def forward(self, x):
        return self.conv(x) + self.bias

    def counts(self):
        return dict(train_w=self.c_out * self.c_in * self.k ** self.dim,
                    infer_w=self.c_out * self.c_in * self.real_pairs,
                    bias=self.c_out * self.out_size ** self.dim)


class LocalLayer(nn.Module):
    """Locally connected layer: the CNN's connections, but every position has its own kernel.
    Weights at taps that land on padding are fixed to zero (they are not connections: their
    input is always zero, so they get zero gradient and stay zero under AdamW)."""

    def __init__(self, dim, c_in, c_out, k, stride, in_size):
        super().__init__()
        pad = k // 2
        self.dim, self.c_in, self.c_out, self.k, self.stride, self.pad = dim, c_in, c_out, k, stride, pad
        self.in_size, self.out_size = in_size, _out_size(in_size, k, stride, pad)
        mask = _unfold(torch.ones(1, c_in, *(in_size,) * dim), dim, k, stride, pad)[0].T.contiguous()  # (P, K)
        b = 1 / math.sqrt(c_in * k ** dim)
        self.weight = nn.Parameter(_u((mask.shape[0], mask.shape[1], c_out), b) * mask[:, :, None])
        self.n_real = int(mask.sum().item()) * c_out
        self.bias = nn.Parameter(_u((c_out,) + (self.out_size,) * dim, b))

    def forward(self, x):
        B = x.shape[0]
        xu = _unfold(x, self.dim, self.k, self.stride, self.pad)  # (B, K, P)
        out = torch.bmm(xu.permute(2, 0, 1), self.weight)  # (P, B, c_out)
        out = out.permute(1, 2, 0).reshape(B, self.c_out, *(self.out_size,) * self.dim)
        return out + self.bias

    def counts(self):
        return dict(train_w=self.n_real, infer_w=self.n_real, bias=self.c_out * self.out_size ** self.dim)


class ConvNet(nn.Module):
    """[conv/local -> ReLU] x n  ->  flatten  ->  dense head."""

    def __init__(self, dim, in_ch, in_size, channels, strides, k, n_classes, local=False):
        super().__init__()
        layers, c, s = [], in_ch, in_size
        for ch, st in zip(channels, strides):
            layer = (LocalLayer if local else ConvLayer)(dim, c, ch, k, st, s)
            layers.append(layer)
            c, s = ch, layer.out_size
        self.convs = nn.ModuleList(layers)
        self.head = DenseLinear(c * s ** dim, n_classes)
        self.in_shape = (in_ch,) + (in_size,) * dim

    def forward(self, x):
        x = x.reshape(x.shape[0], *self.in_shape)
        for layer in self.convs:
            x = F.relu(layer(x))
        return self.head(x.flatten(1))

    def counts(self):
        c = dict(train_w=0, infer_w=0, bias=0)
        for layer in list(self.convs) + [self.head]:
            for k, v in layer.counts().items():
                c[k] += v
        c["norm"] = 0
        return c


# --------------------------------------------------------------------------- MLP builders
def layer_shapes(widths):
    return [(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]


def per_layer_groups(widths, n_train_total):
    """Same inference/training ratio in every layer: m_l = round(n_l * T / I)."""
    sizes = [a * b for a, b in layer_shapes(widths)]
    total = sum(sizes)
    return [max(1, round(n * n_train_total / total)) for n in sizes]


def _deal(n_positions, n_groups, rng):
    """Shuffle positions and deal them round-robin into n_groups (sizes differ by <= 1)."""
    perm = rng.permutation(n_positions)
    idx = np.empty(n_positions, dtype=np.int64)
    idx[perm] = np.arange(n_positions, dtype=np.int64) % n_groups
    return idx


def build_dense_mlp(widths):
    return MLP([DenseLinear(a, b) for a, b in layer_shapes(widths)])


def build_tied_within(widths, n_train_total, rng):
    layers = []
    for (a, b), m in zip(layer_shapes(widths), per_layer_groups(widths, n_train_total)):
        idx = _deal(a * b, m, rng)
        table = nn.Parameter(_u((m,), 1 / math.sqrt(a)))  # usual init of this layer
        layers.append(TiedLinear(a, b, table, torch.from_numpy(idx)))
    return MLP(layers)


def build_tied_across(widths, n_train_total, rng):
    shapes = layer_shapes(widths)
    sizes = [a * b for a, b in shapes]
    M = sum(per_layer_groups(widths, n_train_total))  # same total as model 3
    idx = _deal(sum(sizes), M, rng)
    # usual-init std of each layer, and a reference std for the shared table (position-weighted RMS)
    sig = np.array([1 / math.sqrt(3 * a) for a, _ in shapes])
    sig_s = math.sqrt(float(np.sum(np.array(sizes) * sig ** 2) / sum(sizes)))
    table = nn.Parameter(_u((M,), math.sqrt(3) * sig_s))
    layers, off = [], 0
    for (a, b), n, s in zip(shapes, sizes, sig):
        layers.append(TiedLinear(a, b, table, torch.from_numpy(idx[off:off + n]), scale=s / sig_s, own_table=False))
        off += n
    return MLP(layers, shared_table=table)


def build_sparse(widths, n_train_total, rng):
    layers = []
    for (a, b), m in zip(layer_shapes(widths), per_layer_groups(widths, n_train_total)):
        kept = np.sort(rng.permutation(a * b)[:m])
        layers.append(SparseLinear(a, b, torch.from_numpy(kept)))
    return MLP(layers)


def dense_weights(widths):
    return sum(a * b for a, b in layer_shapes(widths))


def solve_widths(profile, n_in, n_out, target):
    """Scale a hidden-width profile so the dense MLP has ~target weights."""
    def total(s):
        return dense_weights([n_in] + [max(1, round(s * p)) for p in profile] + [n_out])
    lo, hi = 1e-4, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if total(mid) < target else (lo, mid)
    best = min((lo, hi), key=lambda s: abs(total(s) - target))
    return [n_in] + [max(1, round(best * p)) for p in profile] + [n_out]
