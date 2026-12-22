"""Experiment specification: architectures (CNN first, everything else matched to it) and training setup."""
import numpy as np
import torch

from . import models as M

MODELS = ["cnn", "mlp_t", "mlp_i", "tied_within", "tied_across", "sparse", "lcn"]
LABELS = {
    "cnn": "2  CNN",
    "mlp_t": "1  MLP (= training weights)",
    "mlp_i": "1  MLP (= inference weights)",
    "tied_within": "3  MLP, random tying within layer",
    "tied_across": "4  MLP, random tying across layers",
    "sparse": "5  Random sparse MLP",
    "lcn": "6  Locally connected",
}
MATCH_TRAIN = ["cnn", "mlp_t", "tied_within", "tied_across", "sparse"]
MATCH_INFER = ["cnn", "mlp_i", "tied_within", "tied_across", "lcn"]

DATASETS = {
    "gesture": dict(
        n_in=32, n_classes=5,
        # 1D CNN over the 32 features, kernel 3, 'same' padding, 4 conv layers (same depth as the MLPs)
        cnn=dict(dim=1, in_ch=1, in_size=32, channels=[84, 84, 84, 84], strides=[1, 1, 1, 1], k=3),
        # hidden-width profile of the tuned MLP (672, 904, 904, 636), scaled to match the CNN
        profile=[672, 904, 904, 636],
        train=dict(batch_size=128, max_epochs=200, patience=16, weight_decay=2.6e-6, augment=False,
                   lr_grid=[float(f"{10 ** e:.3g}") for e in np.arange(-4.5, -1.49, 0.25)],  # 13 LRs, 3.2e-5 .. 3.2e-2
                   tune_seeds=[100, 101, 102], final_seeds=list(range(15))),
    ),
    "cifar10": dict(
        n_in=3072, n_classes=10,
        # all-convolutional CNN (strided convs instead of pooling, so it is exactly a tied sparse MLP)
        cnn=dict(dim=2, in_ch=3, in_size=32, channels=[32, 64, 64, 128], strides=[1, 2, 1, 2], k=3),
        profile=[1, 1, 1, 1],
        train=dict(batch_size=128, max_epochs=100, patience=16, weight_decay=2.6e-6, augment=True,
                   lr_grid=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],  # 1e-5 added after mlp_i picked 3e-5 (grid edge)
                   tune_seeds=[100], final_seeds=[0, 1, 2]),
    ),
}


def cnn_counts(ds):
    s = DATASETS[ds]
    return M.ConvNet(**s["cnn"], n_classes=s["n_classes"]).counts()


def widths(ds):
    s = DATASETS[ds]
    c = cnn_counts(ds)
    return dict(
        T=c["train_w"], I=c["infer_w"],
        w_t=M.solve_widths(s["profile"], s["n_in"], s["n_classes"], c["train_w"]),
        w_i=M.solve_widths(s["profile"], s["n_in"], s["n_classes"], c["infer_w"]),
    )


def build(ds, name, seed):
    """Build a model. `seed` drives the init (torch) and the random structure (tying / sparsity)."""
    s = DATASETS[ds]
    w = widths(ds)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 12345)
    if name == "cnn":
        return M.ConvNet(**s["cnn"], n_classes=s["n_classes"])
    if name == "lcn":
        return M.ConvNet(**s["cnn"], n_classes=s["n_classes"], local=True)
    if name == "mlp_t":
        return M.build_dense_mlp(w["w_t"])
    if name == "mlp_i":
        return M.build_dense_mlp(w["w_i"])
    if name == "tied_within":
        return M.build_tied_within(w["w_i"], w["T"], rng)
    if name == "tied_across":
        return M.build_tied_across(w["w_i"], w["T"], rng)
    if name == "sparse":
        return M.build_sparse(w["w_i"], w["T"], rng)
    raise ValueError(name)


def describe(ds, name):
    s = DATASETS[ds]
    w = widths(ds)
    if name in ("cnn", "lcn"):
        c = s["cnn"]
        return f"{'conv' if name == 'cnn' else 'local'}{c['dim']}d k{c['k']} ch{c['channels']} stride{c['strides']} + dense head"
    wd = w["w_t"] if name == "mlp_t" else w["w_i"]
    return "widths " + "-".join(map(str, wd))
