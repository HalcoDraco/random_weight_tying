"""Datasets. Splits and preprocessing are fixed (seed 0) and shared by every model and run."""
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

DATA_ROOT = os.environ.get("RWT_DATA", "/scratch/pgonzale/rwt_data")
SPLIT_SEED = 0


def _load_gesture_arff(path):
    rows, in_data = [], False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if in_data:
                rows.append(line.split(","))
    X = np.array([[float(v) for v in r[:-1]] for r in rows], dtype=np.float64)
    labels = [r[-1].strip("'\"") for r in rows]
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels], dtype=np.int64)
    return X, y, classes


def load_gesture(device):
    """Gesture Phase (OpenML 4538): 9873 rows, 32 features, 5 classes; split 6318/1580/1975.

    Quantile transform as in Gorishniy et al. (2021): normal output, n_quantiles =
    max(min(n_train // 30, 1000), 10), fitted on train + 1e-3 relative noise."""
    X, y, classes = _load_gesture_arff(os.path.join(DATA_ROOT, "gesture", "gesture.arff"))
    assert X.shape == (9873, 32) and len(classes) == 5, (X.shape, classes)
    idx = np.arange(len(y))
    tr_val, te = train_test_split(idx, test_size=1975, stratify=y, random_state=SPLIT_SEED)
    tr, va = train_test_split(tr_val, test_size=1580, stratify=y[tr_val], random_state=SPLIT_SEED)
    assert (len(tr), len(va), len(te)) == (6318, 1580, 1975)
    Xtr = X[tr]
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=max(min(len(tr) // 30, 1000), 10),
                             subsample=10 ** 9, random_state=SPLIT_SEED)
    stds = np.std(Xtr, axis=0, keepdims=True)
    noise_std = 1e-3 / np.maximum(stds, 1e-3)
    qt.fit(Xtr + noise_std * np.random.default_rng(SPLIT_SEED).standard_normal(Xtr.shape))
    out = {}
    for name, ii in (("train", tr), ("val", va), ("test", te)):
        out[name] = (torch.tensor(qt.transform(X[ii]), dtype=torch.float32, device=device),
                     torch.tensor(y[ii], device=device))
    return out


def load_cifar10(device):
    """CIFAR-10: 45000/5000 stratified train/val split of the official train set, official test set.
    Per-channel standardization with train-split statistics."""
    root = os.path.join(DATA_ROOT, "cifar10", "cifar-10-batches-py")

    def read(name):
        with open(os.path.join(root, name), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"], dtype=np.int64)

    parts = [read(f"data_batch_{i}") for i in range(1, 6)]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    Xte, yte = read("test_batch")
    tr, va = train_test_split(np.arange(len(y)), test_size=5000, stratify=y, random_state=SPLIT_SEED)
    Xtr = X[tr].astype(np.float32) / 255.0
    mean = Xtr.mean(axis=(0, 2, 3), keepdims=True)
    std = Xtr.std(axis=(0, 2, 3), keepdims=True)
    out = {}
    for name, (Xs, ys) in (("train", (X[tr], y[tr])), ("val", (X[va], y[va])), ("test", (Xte, yte))):
        Xn = (Xs.astype(np.float32) / 255.0 - mean) / std
        out[name] = (torch.tensor(Xn, device=device), torch.tensor(ys, device=device))
    return out


def augment_cifar(x, gen):
    """Random crop (4-pixel zero padding) + random horizontal flip, on GPU."""
    B = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=x.device, generator=gen)
    j = torch.randint(0, 9, (B,), device=x.device, generator=gen)
    ar = torch.arange(32, device=x.device)
    rows = (i[:, None] + ar[None, :])[:, None, :, None]
    cols = (j[:, None] + ar[None, :])[:, None, None, :]
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = torch.arange(3, device=x.device)[None, :, None, None]
    out = xp[b, c, rows, cols]
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def load(dataset, device):
    return {"gesture": load_gesture, "cifar10": load_cifar10}[dataset](device)
