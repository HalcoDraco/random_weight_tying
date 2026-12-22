"""One training run: AdamW, constant LR, early stopping on validation accuracy, best checkpoint restored."""
import math
import time

import torch
import torch.nn.functional as F

from .data import augment_cifar


@torch.no_grad()
def accuracy(model, X, y, bs=2048):
    model.eval()
    correct = 0
    for i in range(0, len(y), bs):
        correct += (model(X[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(y)


def param_groups(model, weight_decay):
    """Weight decay on weights only (not on biases)."""
    decay, no_decay, seen = [], [], set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        (no_decay if name.endswith("bias") else decay).append(p)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=no_decay, weight_decay=0.0)]


def train_run(model, data, lr, seed, batch_size, max_epochs, patience, weight_decay, augment, eval_test, log_every=0):
    """eval_test=False for tuning runs: the test set is only touched by the final runs."""
    dev = data["train"][0].device
    model = model.to(dev)
    opt = torch.optim.AdamW(param_groups(model, weight_decay), lr=lr)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    n = len(ytr)
    best_val, best_epoch, best_state, bad = -1.0, -1, None, 0
    hist = dict(train_loss=[], val_acc=[])
    diverged = False
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n, device=dev, generator=gen)
        loss_sum = torch.zeros((), device=dev)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            if augment:
                xb = augment_cifar(xb, gen)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
        train_loss = loss_sum.item() / n
        if not math.isfinite(train_loss):
            diverged = True
            break
        val = accuracy(model, Xva, yva)
        hist["train_loss"].append(round(train_loss, 5))
        hist["val_acc"].append(round(val, 5))
        if log_every and epoch % log_every == 0:
            print(f"  ep {epoch:3d} loss {train_loss:.4f} val {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val > best_val:
            best_val, best_epoch, bad = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    epochs_run = len(hist["val_acc"])
    if best_state is not None:
        model.load_state_dict(best_state)
    res = dict(lr=lr, seed=seed, best_epoch=best_epoch, epochs_run=epochs_run, diverged=diverged,
               hit_max_epochs=epochs_run == max_epochs, time_s=round(time.time() - t0, 1), hist=hist)
    if best_state is None:  # diverged in the first epoch
        res.update(train_acc=float("nan"), val_acc=-1.0, test_acc=float("nan") if eval_test else None)
    else:
        res.update(train_acc=accuracy(model, *data["train"]), val_acc=accuracy(model, Xva, yva),
                   test_acc=accuracy(model, *data["test"]) if eval_test else None)
    return res
