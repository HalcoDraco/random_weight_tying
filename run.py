"""Driver: python run.py {counts,tune,select,final,report} --dataset {gesture,cifar10} [--models ...]

Runs are claimed through lock files, so several workers (processes / jobs) can share
the work, and finished runs are skipped on restart.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import time

import numpy as np
import torch

from rwt import specs
from rwt.data import load
from rwt.train import train_run

ROOT = os.path.dirname(os.path.abspath(__file__))


DEBUG = os.environ.get("RWT_DEBUG") == "1"


def rdir(ds, *p):
    return os.path.join(ROOT, "results_debug" if DEBUG else "results", ds, *p)


def train_cfg(ds):
    cfg = dict(specs.DATASETS[ds]["train"])
    if DEBUG:  # tiny end-to-end test of the pipeline
        cfg.update(lr_grid=cfg["lr_grid"][2:4], tune_seeds=cfg["tune_seeds"][:1], final_seeds=[0, 1], max_epochs=2)
    return cfg


def atomic_write(path, text):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def fmt_lr(lr):
    return f"{lr:.2e}"


# --------------------------------------------------------------------------- counts
@torch.no_grad()
def dense_equiv_nonzeros(layer, in_shape, device, chunk=2048):
    """Count structurally non-zero entries of the dense matrix equivalent to a conv/local layer
    (feed basis vectors; bias removed). Verifies the 'CNN = sparse tied MLP' accounting."""
    import copy
    layer = copy.deepcopy(layer).to(device)
    w = layer.conv.weight if hasattr(layer, "conv") else layer.weight
    w.copy_((w != 0).float() if not hasattr(layer, "conv") else torch.ones_like(w))  # real weights -> 1
    if hasattr(layer, "n_real"):  # local layer: real taps from the structural mask, not from values
        mask = _unfold_mask(layer)
        w.copy_(mask[:, :, None].expand_as(w))
    n_in = int(np.prod(in_shape))
    nnz = 0
    for s in range(0, n_in, chunk):
        e = min(n_in, s + chunk)
        basis = torch.zeros(e - s, n_in, device=device)
        basis[torch.arange(e - s), torch.arange(s, e)] = 1.0
        out = layer(basis.view(e - s, *in_shape)) - layer.bias
        nnz += int((out != 0).sum().item())
    return nnz


def _unfold_mask(l):
    from rwt.models import _unfold
    return _unfold(torch.ones(1, l.c_in, *(l.in_size,) * l.dim, device=l.weight.device), l.dim, l.k, l.stride, l.pad)[0].T


def cmd_counts(args):
    ds = args.dataset
    w = specs.widths(ds)
    rows, out = [], []
    ref = None
    for name in specs.MODELS:
        m = specs.build(ds, name, seed=0)
        c = m.counts()
        n_params = sum(p.numel() for p in m.parameters())  # de-duplicated (model 4's shared table once)
        dead = sum(l.weight.numel() - l.n_real for l in getattr(m, "convs", []) if hasattr(l, "n_real"))  # padding taps
        assert n_params - dead == c["train_w"] + c["bias"] + c["norm"], (name, n_params, dead, c)
        if name == "cnn":
            ref = c
        rows.append((name, c))
        # structure checks
        if name in ("tied_within", "tied_across"):
            idx = [l.index.numpy() for l in m.layers]
            if name == "tied_within":
                for l, ix in zip(m.layers, idx):
                    sz = np.bincount(ix, minlength=l.table.numel())
                    assert sz.max() - sz.min() <= 1, (name, sz.min(), sz.max())
            else:
                sz = np.bincount(np.concatenate(idx), minlength=m.shared_table.numel())
                assert sz.max() - sz.min() <= 1, (name, sz.min(), sz.max())
                for l in m.layers:  # every layer starts at its usual-init std
                    W = l.weight()
                    target = 1 / math.sqrt(3 * l.n_in)
                    assert abs(W.std().item() / target - 1) < 0.1 or W.numel() < 5000, (W.std().item(), target)
        if name in ("cnn", "lcn") and args.verify_dense:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            shape = m.in_shape
            for i, l in enumerate(m.convs):
                nnz = dense_equiv_nonzeros(l, shape, dev)
                assert nnz == l.counts()["infer_w"], (name, i, nnz, l.counts())
                shape = (l.c_out,) + (l.out_size,) * l.dim
            out.append(f"verified: {name} conv layers' dense-equivalent non-zeros == counted inference weights")
    ok = True
    lines = [f"## Weight counts: {ds}", "",
             f"CNN: training weights T = {ref['train_w']:,}, inference weights I = {ref['infer_w']:,}"
             f" (ratio I/T = {ref['infer_w'] / ref['train_w']:.2f})",
             f"MLP widths matched to T: {w['w_t']};  matched to I: {w['w_i']}", "",
             "| model | architecture | training weights | inference weights | biases | norm params | Δtrain vs CNN | Δinfer vs CNN |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, c in rows:
        dt = c["train_w"] / ref["train_w"] - 1
        di = c["infer_w"] / ref["infer_w"] - 1
        mt = name in specs.MATCH_TRAIN
        mi = name in specs.MATCH_INFER
        if (mt and abs(dt) > 0.02) or (mi and abs(di) > 0.02):
            ok = False
        lines.append(f"| {specs.LABELS[name]} | {specs.describe(ds, name)} | {c['train_w']:,} | {c['infer_w']:,} | "
                     f"{c['bias']:,} | {c['norm']} | {dt:+.2%}{' ✓' if mt else ''} | {di:+.2%}{' ✓' if mi else ''} |")
    lines += ["", "✓ = matched quantity (must be within 2% of the CNN)", ""] + out
    lines.append("2% CHECK: " + ("PASSED" if ok else "FAILED"))
    text = "\n".join(lines)
    print(text)
    os.makedirs(rdir(ds), exist_ok=True)
    atomic_write(rdir(ds, "counts.md"), text + "\n")
    if not ok:
        raise SystemExit("matched counts differ by more than 2%")


# --------------------------------------------------------------------------- runs
def claim(path):
    try:
        fd = os.open(path + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'none')} {os.getpid()}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def lock_is_stale(path):
    try:
        with open(path) as f:
            jid, pid = f.read().split()
    except (ValueError, FileNotFoundError):
        return False  # being written / already gone
    if jid == os.environ.get("SLURM_JOB_ID", "none"):
        try:
            os.kill(int(pid), 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
    out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], capture_output=True, text=True)
    return out.stdout.strip() == ""  # owning job is gone


def cleanup_stale_locks(ds, phase):
    for lk in glob.glob(rdir(ds, phase, "*", "*.lock")):
        if lock_is_stale(lk):
            try:
                os.remove(lk)
                print(f"removed stale lock {lk}", flush=True)
            except FileNotFoundError:
                pass


def result_path(ds, phase, name, lr, seed):
    return rdir(ds, phase, name, f"lr{fmt_lr(lr)}_s{seed}.json")


def run_jobs(args, phase, jobs, data):
    ds = args.dataset
    cfg = train_cfg(ds)
    for name, lr, seed in jobs:
        path = result_path(ds, phase, name, lr, seed)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) or not claim(path):
            continue
        if os.path.exists(path):  # finished between the check and the claim
            os.remove(path + ".lock")
            continue
        model = specs.build(ds, name, seed)
        res = train_run(model, data, lr, seed, cfg["batch_size"], cfg["max_epochs"], cfg["patience"],
                        cfg["weight_decay"], cfg["augment"], eval_test=(phase == "final"))
        res.update(model=name, phase=phase, dataset=ds, counts=model.counts(), gpu=torch.cuda.get_device_name(),
                   slurm_job=os.environ.get("SLURM_JOB_ID"))
        atomic_write(path, json.dumps(res))
        os.remove(path + ".lock")
        test = "" if res["test_acc"] is None else f" test {res['test_acc']:.4f}"
        print(f"[{phase}] {name:12s} lr {fmt_lr(lr)} seed {seed:3d}: val {res['val_acc']:.4f} train {res['train_acc']:.4f}"
              f"{test} ep {res['epochs_run']} ({res['time_s']}s)", flush=True)
        del model
        torch.cuda.empty_cache()


def run_phase(args, phase, jobs):
    """Claim and run jobs; with --until-complete, keep going (and wait for other workers) until all exist."""
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    data = load(args.dataset, dev)
    t0 = time.time()
    while True:
        cleanup_stale_locks(args.dataset, phase)
        run_jobs(args, phase, jobs, data)
        missing = [j for j in jobs if not os.path.exists(result_path(args.dataset, phase, *j))]
        if not missing or not args.until_complete:
            break
        if time.time() - t0 > args.max_wait_h * 3600:
            raise SystemExit(f"{phase}: gave up waiting, {len(missing)} runs missing")
        time.sleep(30)


def cost_order(jobs):
    # most expensive first for better load balancing (small lr -> long runs)
    order = {"lcn": 0, "tied_across": 1, "tied_within": 2, "sparse": 3, "mlp_i": 4, "cnn": 5, "mlp_t": 6}
    return sorted(jobs, key=lambda j: (j[1], order[j[0]]))


def cmd_tune(args):
    cfg = train_cfg(args.dataset)
    jobs = [(m, lr, s) for m in args.models for lr in cfg["lr_grid"] for s in cfg["tune_seeds"]]
    run_phase(args, "tune", cost_order(jobs))


def load_runs(ds, phase, name):
    out = []
    for p in sorted(glob.glob(rdir(ds, phase, name, "*.json"))):
        with open(p) as f:
            out.append(json.load(f))
    return out


def cmd_select(args):
    ds = args.dataset
    cfg = train_cfg(ds)
    os.makedirs(rdir(ds, "best_lr"), exist_ok=True)
    for name in args.models:
        runs = load_runs(ds, "tune", name)
        need = len(cfg["lr_grid"]) * len(cfg["tune_seeds"])
        assert len(runs) == need, f"{name}: {len(runs)}/{need} tuning runs done"
        by_lr = {}
        for r in runs:
            by_lr.setdefault(r["lr"], []).append(r["val_acc"])
        means = {lr: float(np.mean(v)) for lr, v in by_lr.items()}
        best = max(means, key=means.get)
        grid = sorted(means)
        info = dict(model=name, best_lr=best, mean_val_by_lr={fmt_lr(k): round(v, 5) for k, v in sorted(means.items())},
                    at_grid_edge=best in (grid[0], grid[-1]))
        atomic_write(rdir(ds, "best_lr", f"{name}.json"), json.dumps(info, indent=1))
        print(f"{name:12s} best lr {fmt_lr(best)}  (val {means[best]:.4f}){'  [AT GRID EDGE]' if info['at_grid_edge'] else ''}")


def cmd_final(args):
    ds = args.dataset
    cfg = train_cfg(ds)
    jobs = []
    for name in args.models:
        with open(rdir(ds, "best_lr", f"{name}.json")) as f:
            lr = json.load(f)["best_lr"]
        jobs += [(name, lr, s) for s in cfg["final_seeds"]]
    run_phase(args, "final", cost_order(jobs))


# --------------------------------------------------------------------------- report
def ms(x, pct=True):
    x = np.array(x, dtype=float)
    f = 100 if pct else 1
    return f"{f * x.mean():.2f} ± {f * x.std(ddof=1):.2f}" if len(x) > 1 else f"{f * x.mean():.2f}"


PAIRS = [
    ("Equal training weights", [("tied_within", "mlp_t"), ("tied_across", "mlp_t"), ("tied_within", "sparse"),
                                ("tied_across", "sparse"), ("sparse", "mlp_t"), ("cnn", "tied_within"),
                                ("cnn", "tied_across"), ("tied_across", "tied_within")]),
    ("Equal inference weights", [("tied_within", "mlp_i"), ("tied_across", "mlp_i"), ("cnn", "lcn"),
                                 ("lcn", "mlp_i"), ("cnn", "mlp_i")]),
]


def comparisons(summ):
    from scipy.stats import ttest_ind
    lines = ["", "## Pairwise comparisons of test accuracy (Welch t-test, two-sided)", ""]
    for title, pairs in PAIRS:
        lines += [f"**{title}**", "", "| A | B | A − B (points) | p-value |", "|---|---|---:|---:|"]
        for a, b in pairs:
            if a not in summ or b not in summ:
                continue
            xa = np.array([r["test_acc"] for r in summ[a]["runs"]])
            xb = np.array([r["test_acc"] for r in summ[b]["runs"]])
            p = ttest_ind(xa, xb, equal_var=False).pvalue if min(len(xa), len(xb)) > 1 else float("nan")
            lines.append(f"| {specs.LABELS[a]} | {specs.LABELS[b]} | {100 * (xa.mean() - xb.mean()):+.2f} | {p:.2g} |")
        lines.append("")
    return lines


def cmd_report(args):
    ds = args.dataset
    cfg = train_cfg(ds)
    summ = {}
    for name in specs.MODELS:
        bl_path = rdir(ds, "best_lr", f"{name}.json")
        if not os.path.exists(bl_path):
            continue
        with open(bl_path) as f:
            bl = json.load(f)
        # only the final runs at the selected LR (older runs at a superseded LR are ignored)
        runs = [r for r in load_runs(ds, "final", name) if fmt_lr(r["lr"]) == fmt_lr(bl["best_lr"])]
        if not runs:
            continue
        summ[name] = dict(runs=runs, best=bl, c=runs[0]["counts"])
    lines = [f"# Results: {ds}", "",
             f"Accuracy in %, mean ± std over seeds (each seed: new init, data order, and new random tying / sparsity).",
             f"Protocol: AdamW (wd {cfg['weight_decay']}), batch {cfg['batch_size']}, constant LR tuned per model "
             f"({len(cfg['lr_grid'])} LRs × {len(cfg['tune_seeds'])} seed(s) on validation), max {cfg['max_epochs']} epochs, "
             f"early stopping patience {cfg['patience']} on val accuracy (best checkpoint restored)"
             f"{', crop+flip augmentation' if cfg['augment'] else ''}.", ""]
    for title, group, key in (("Equal training weights", specs.MATCH_TRAIN, "train_w"),
                              ("Equal inference weights", specs.MATCH_INFER, "infer_w")):
        lines += [f"## {title}", "",
                  "| model | training weights | inference weights | biases | LR | seeds | train acc | val acc | test acc | epochs |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in group:
            if name not in summ:
                lines.append(f"| {specs.LABELS[name]} | (missing) |||||||||")
                continue
            s = summ[name]
            r, c = s["runs"], s["c"]
            edge = " (edge)" if s["best"]["at_grid_edge"] else ""
            lines.append(f"| {specs.LABELS[name]} | {c['train_w']:,} | {c['infer_w']:,} | {c['bias']:,} | "
                         f"{fmt_lr(s['best']['best_lr'])}{edge} | {len(r)} | {ms([x['train_acc'] for x in r])} | "
                         f"{ms([x['val_acc'] for x in r])} | **{ms([x['test_acc'] for x in r])}** | "
                         f"{np.mean([x['epochs_run'] for x in r]):.0f} |")
        lines.append("")
    lines += ["## LR tuning (mean validation accuracy per LR)", "",
              "| model | " + " | ".join(fmt_lr(l) for l in cfg["lr_grid"]) + " |",
              "|---|" + "---:|" * len(cfg["lr_grid"])]
    for name in specs.MODELS:
        if name in summ:
            mv = summ[name]["best"]["mean_val_by_lr"]
            best = fmt_lr(summ[name]["best"]["best_lr"])
            lines.append(f"| {specs.LABELS[name]} | " + " | ".join(
                ("–" if fmt_lr(l) not in mv else
                 f"**{100 * mv[fmt_lr(l)]:.2f}**" if fmt_lr(l) == best else f"{100 * mv[fmt_lr(l)]:.2f}")
                for l in cfg["lr_grid"]) + " |")
    try:
        lines += comparisons(summ)
    except Exception as e:  # never lose the report because of the extra analysis
        lines += ["", f"(comparisons failed: {e!r})"]
    hit = sum(x["hit_max_epochs"] for s in summ.values() for x in s["runs"])
    gpu_s = sum(x["time_s"] for s in summ.values() for x in s["runs"])
    lines += ["", f"Final runs that reached the epoch cap: {hit} / {sum(len(s['runs']) for s in summ.values())}. "
              f"Summed training time of final runs: {gpu_s / 3600:.2f} h."]
    text = "\n".join(lines)
    print(text)
    atomic_write(rdir(ds, "report.md"), text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["counts", "tune", "select", "final", "report"])
    ap.add_argument("--dataset", required=True, choices=list(specs.DATASETS))
    ap.add_argument("--models", nargs="+", default=specs.MODELS)
    ap.add_argument("--verify-dense", action="store_true")
    ap.add_argument("--until-complete", action="store_true")
    ap.add_argument("--max-wait-h", type=float, default=3.0)
    args = ap.parse_args()
    t0 = time.time()
    {"counts": cmd_counts, "tune": cmd_tune, "select": cmd_select, "final": cmd_final, "report": cmd_report}[args.cmd](args)
    print(f"[{args.cmd} done in {time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
