"""Plot the beta (similarity-feedback strength) sensitivity sweep.

Reads ``working/iemocap_beta_sweep.csv`` produced by ``run_beta_sweep.py``,
averages the three seeds within each fold, and draws UW-ACC and Macro-F1 against
beta with fold-level std error bars. The flat curve makes the "beta has no
effect" result visually obvious.

Usage (from scripts/):
    python plot_beta_sweep.py --csv working/iemocap_beta_sweep.csv \
        --output working/beta_sweep.png
"""

import argparse
import csv
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    """Return {beta: {fold: [uw_acc, macro_f1 per seed]}}."""
    data = defaultdict(lambda: defaultdict(lambda: {"uw": [], "f1": []}))
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            b = float(r["beta"])
            fold = r["unit"].split("_seed")[0]
            try:
                data[b][fold]["uw"].append(float(r["uw_acc"]))
                data[b][fold]["f1"].append(float(r["macro_f1"]))
            except (ValueError, TypeError):
                continue
    return data


def fold_stats(data):
    """Return betas (sorted), mean/std over folds for UW-ACC and Macro-F1."""
    betas = sorted(data)
    uw_mean, uw_std, f1_mean, f1_std = [], [], [], []
    for b in betas:
        fold_uw = [float(np.mean(v["uw"])) for v in data[b].values()]
        fold_f1 = [float(np.mean(v["f1"])) for v in data[b].values()]
        uw_mean.append(float(np.mean(fold_uw)))
        uw_std.append(float(np.std(fold_uw, ddof=1)) if len(fold_uw) > 1 else 0.0)
        f1_mean.append(float(np.mean(fold_f1)))
        f1_std.append(float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0)
    return betas, (uw_mean, uw_std, f1_mean, f1_std)


def main(args):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Liberation Serif"]
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8

    data = load(args.csv)
    betas, (uw_mean, uw_std, f1_mean, f1_std) = fold_stats(data)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(betas, uw_mean, yerr=uw_std, fmt="-o", capsize=4, lw=2,
                color="#2E75B6", label="UW-ACC", zorder=3)
    ax.errorbar(betas, f1_mean, yerr=f1_std, fmt="--s", capsize=4, lw=2,
                color="#E8930C", label="Macro-F1", zorder=3)

    ax.set_xlabel(r"Feedback strength $\beta$", fontsize=14, fontweight="bold")
    ax.set_ylabel("UW-ACC / Macro-F1 (\%)", fontsize=14, fontweight="bold")
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xticks(betas)
    ax.grid(axis="y", alpha=0.25, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Tight y-range so the flatness is visible (spread is ~0.6 pp).
    lo = min(min(uw_mean), min(f1_mean)) - 2
    hi = max(max(uw_mean), max(f1_mean)) + 2
    ax.set_ylim(lo, hi)
    ax.legend(fontsize=12, frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved beta sweep figure to {args.output}")
    print("beta -> UW-ACC:", dict(zip(betas, [round(v, 2) for v in uw_mean])))
    print("beta -> Macro-F1:", dict(zip(betas, [round(v, 2) for v in f1_mean])))


def arg_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="working/iemocap_beta_sweep.csv")
    p.add_argument("--output", default="working/beta_sweep.png")
    return p.parse_args()


if __name__ == "__main__":
    main(arg_parser())
