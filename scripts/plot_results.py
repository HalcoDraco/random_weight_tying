"""Results figures for the README.

For each dataset: test accuracy of every model, mean ± std over seeds (dot and line), with one thin tick
per seed. Two facets mirror the two comparisons: models with the CNN's number of training weights, and
models with the CNN's number of inference weights. A light and a dark version are written to assets/.

    python scripts/plot_results.py
"""
import glob
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rwt import specs  # noqa: E402

# Palette validated with the dataviz validator (CVD + contrast) on both surfaces.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  random="#257de0", structured="#f47230", untied="#8f8f8f"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262b33", axis="#474747",
                 random="#338ced", structured="#e76624", untied="#7a7a7a"),
}
NAME = {"cnn": "CNN", "mlp_t": "Dense MLP (narrow)", "mlp_i": "Dense MLP (wide)", "tied_within": "Random tying, within layer",
        "tied_across": "Random tying, across layers", "sparse": "Random sparse MLP", "lcn": "Locally connected"}
KIND = {"cnn": "structured", "tied_within": "random", "tied_across": "random"}
DATASETS = {
    "gesture": dict(title="Gesture Phase: test accuracy by model", ticks=np.arange(54, 69, 2), note=None),
    "cifar10": dict(title="CIFAR-10: test accuracy by model", ticks=np.arange(50, 91, 5),
                    note="Fixed 100-epoch budget: 14 of 21 final runs reached the cap"),
}


def load_final(ds, name):
    with open(os.path.join(ROOT, "results", ds, "best_lr", f"{name}.json")) as f:
        lr = json.load(f)["best_lr"]
    runs = [json.load(open(p)) for p in glob.glob(os.path.join(ROOT, "results", ds, "final", name, "*.json"))]
    runs = [r for r in runs if f"{r['lr']:.2e}" == f"{lr:.2e}"]
    c = runs[0]["counts"]
    return 100 * np.array([r["test_acc"] for r in runs]), c


def fmt_count(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def plot(ds, theme):
    t, cfg = THEMES[theme], DATASETS[ds]
    data = {m: load_final(ds, m) for m in specs.MODELS}
    n_seeds = len(next(iter(data.values()))[0])
    cnn_c = data["cnn"][1]
    facets = [(f"Same training weights as the CNN ({fmt_count(cnn_c['train_w'])})", specs.MATCH_TRAIN),
              (f"Same inference weights as the CNN ({fmt_count(cnn_c['infer_w'])})", specs.MATCH_INFER)]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    fig = plt.figure(figsize=(7.6, 5.4), facecolor=t["surface"])
    gs = fig.add_gridspec(2, 1, hspace=0.40, left=0.29, right=0.97, top=0.755, bottom=0.115 if cfg["note"] else 0.095)
    axes = [fig.add_subplot(gs[i]) for i in range(2)]
    lo, hi = cfg["ticks"][0], cfg["ticks"][-1]
    for ax, (ftitle, models) in zip(axes, facets):
        models = sorted(models, key=lambda m: -data[m][0].mean())
        ax.set_facecolor(t["surface"])
        for y, m in enumerate(models):
            acc = data[m][0]
            col = t[KIND.get(m, "untied")]
            mu, sd = acc.mean(), acc.std(ddof=1)
            # seeds: a thin rug just below the row's mean ± std line
            ax.plot(acc, [y + 0.37] * len(acc), linestyle="none", marker="|", markersize=4.5,
                    markeredgewidth=1.1, color=col, alpha=0.55, zorder=2)
            ax.plot([mu - sd, mu + sd], [y, y], color=col, linewidth=1.5, solid_capstyle="round", zorder=3)
            ax.plot([mu], [y], marker="o", markersize=7.5, color=col, markeredgecolor=t["surface"],
                    markeredgewidth=1.5, zorder=4)
        ax.set_yticks(range(len(models)), [NAME[m] for m in models], color=t["ink"])
        ax.set_ylim(len(models) - 0.45, -0.55)  # best on top
        ax.set_xlim(lo, hi)
        ax.set_xticks(cfg["ticks"])
        ax.grid(axis="x", color=t["grid"], linewidth=0.75, zorder=0)
        ax.tick_params(axis="both", length=0, colors=t["ink2"], pad=6)
        ax.tick_params(axis="y", colors=t["ink"])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ftitle, loc="left", color=t["ink"], fontsize=9.5, fontweight="bold", pad=8, x=-0.397)
    axes[0].tick_params(axis="x", labelbottom=False)
    axes[1].spines["bottom"].set_visible(True)
    axes[1].spines["bottom"].set_color(t["axis"])
    axes[1].set_xlabel("Test accuracy (%)", color=t["ink2"], labelpad=6)

    fig.text(0.02, 0.96, cfg["title"], color=t["ink"], fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.02, 0.914, f"Mean ± std over {n_seeds} seeds; the thin ticks below each line are the individual seeds",
             color=t["ink2"], fontsize=9.5, va="top")
    keys = [("Random tying", "random"), ("Structured tying (CNN)", "structured"), ("No tying", "untied")]
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=7.5, color=t[k],
                      markeredgecolor=t["surface"], markeredgewidth=1.5) for _, k in keys]
    leg = fig.legend(handles, [k for k, _ in keys], loc="upper left", bbox_to_anchor=(0.008, 0.888), ncol=3,
                     frameon=False, handletextpad=0.3, columnspacing=1.4, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    if cfg["note"]:
        fig.text(0.02, 0.02, cfg["note"], color=t["ink2"], fontsize=8.5, va="bottom")
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    out = os.path.join(ROOT, "assets", f"{ds}_{theme}.png")
    fig.savefig(out, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return out


if __name__ == "__main__":
    for ds in DATASETS:
        for theme in THEMES:
            print(plot(ds, theme))
