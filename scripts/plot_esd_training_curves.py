"""Plot ESD training curves: CF-GCA w/o CL vs w/ masked CL.

Parses the ``multi_seed.log`` files of the two ESD ablation runs and plots
per-epoch curves averaged over the five random seeds:

  (a) validation accuracy,
  (b) training classification loss,
  (c) contrastive loss (w/ CL run only; the w/o CL run has none).

Usage (from scripts/):
    python plot_esd_training_curves.py
    python plot_esd_training_curves.py --output ../fig_loss_curves.png
"""

import argparse
import logging
import os
import re

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCH_LOSS_RE = re.compile(
    r"Epoch (\d+) - classification_loss: ([0-9.eE+-]+)"
)
EPOCH_CONTR_RE = re.compile(
    r"Epoch (\d+) - contrastive_loss: ([0-9.eE+-]+)"
)
VAL_ACC_RE = re.compile(r"Validation:.* acc: ([0-9.]+)")
SEED_RE = re.compile(r"Starting run with seed=(\d+)")


def parse_log(path):
    """Return {seed: {epoch: {cl_loss, cl_contrast, val_acc}}}."""
    runs = {}
    seed = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = SEED_RE.search(line)
        if m:
            seed = int(m.group(1))
            runs.setdefault(seed, {})
            continue
        if seed is None:
            continue
        epoch_data = runs[seed]
        m = EPOCH_LOSS_RE.search(line)
        if m:
            ep = int(m.group(1))
            epoch_data.setdefault(ep, {})["cl_loss"] = float(m.group(2))
            continue
        m = EPOCH_CONTR_RE.search(line)
        if m:
            ep = int(m.group(1))
            epoch_data.setdefault(ep, {})["cl_contrast"] = float(m.group(2))
            continue
        m = VAL_ACC_RE.search(line)
        if m:
            # Validation happens right after the training step of this epoch,
            # so reuse the last seen epoch number.
            if epoch_data:
                ep = max(epoch_data.keys())
                epoch_data[ep]["val_acc"] = float(m.group(1))
    return runs


def aggregate(runs, key):
    """Return (epochs, mean, std) over seeds for one metric."""
    epochs = sorted({ep for r in runs.values() for ep in r if key in r[ep]})
    means, stds = [], []
    for ep in epochs:
        vals = [r[ep][key] for r in runs.values() if ep in r and key in r[ep]]
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))
    return np.asarray(epochs), np.asarray(means), np.asarray(stds)


def plot_curves(runs_wocl, runs_cl, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # (a) Validation accuracy
    ax = axes[0]
    for runs, label, color in (
        (runs_wocl, "CF-GCA (w/o CL)", "#1f77b4"),
        (runs_cl, "CF-GCA (w/ masked CL)", "#d62728"),
    ):
        ep, mean, std = aggregate(runs, "val_acc")
        ax.plot(ep, mean * 100, color=color, label=label, linewidth=2)
        ax.fill_between(ep, (mean - std) * 100, (mean + std) * 100,
                        color=color, alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.legend()
    ax.grid(alpha=0.3)

    # (b) Training classification loss
    ax = axes[1]
    for runs, label, color in (
        (runs_wocl, "CF-GCA (w/o CL)", "#1f77b4"),
        (runs_cl, "CF-GCA (w/ masked CL)", "#d62728"),
    ):
        ep, mean, std = aggregate(runs, "cl_loss")
        ax.plot(ep, mean, color=color, label=label, linewidth=2)
        ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Classification loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # (c) Contrastive loss (only the w/ CL run has a contrastive branch)
    ax = axes[2]
    ep, mean, std = aggregate(runs_cl, "cl_contrast")
    ax.plot(ep, mean, color="#d62728", linewidth=2,
            label="CF-GCA (w/ masked CL)")
    ax.fill_between(ep, mean - std, mean + std, color="#d62728", alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Contrastive loss")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logging.info(f"Saved training-curve figure to {output_path}")


def main(args):
    runs_wocl = parse_log(args.wocl_log)
    runs_cl = parse_log(args.cl_log)
    logging.info(f"w/o CL seeds parsed: {sorted(runs_wocl)}")
    logging.info(f"w/ CL seeds parsed : {sorted(runs_cl)}")
    plot_curves(runs_wocl, runs_cl, args.output)


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wocl_log",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA/20260807-144458_multiseed/multi_seed.log",
        help="multi_seed.log of CF-GCA without CL.",
    )
    parser.add_argument(
        "--cl_log",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA_CL/20260807-170000_multiseed/multi_seed.log",
        help="multi_seed.log of CF-GCA with masked CL.",
    )
    parser.add_argument("--output", default="working/esd_training_curves.png")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
