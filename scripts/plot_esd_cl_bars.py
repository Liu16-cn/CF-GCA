"""Paired bar charts for the ESD CL ablation: w/o CL vs w/ masked CL.

Two panels, both built directly from the existing per-seed CSVs and summaries
(no model inference needed):

  (a) test accuracy per random seed (paired bars), and
  (b) per-class F1 with mean +/- std (grouped bars).

This is often far more readable than t-SNE / loss curves for a small effect:
4 of 5 seeds improve and the per-class gains (e.g., Surprise +2.32) are
immediately visible.

Usage (from scripts/):
    python plot_esd_cl_bars.py
    python plot_esd_cl_bars.py --output ../fig_cl_bars.png
"""

import argparse
import csv
import logging
import os
import re

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Chinese F1 keys in the summaries -> English labels (ESD order).
F1_KEY_TO_LABEL = {
    "愤怒": "Angry",
    "愉悦": "Happy",
    "悲伤": "Sad",
    "中性": "Neutral",
    "惊讶": "Surprise",
}
ORDER = ["Angry", "Happy", "Sad", "Neutral", "Surprise"]

MODEL_COLORS = {"w/o CL": "#1f77b4", "w/ masked CL": "#d62728"}


def read_test_acc(csv_path):
    """Return {seed: test accuracy} from results_per_seed.csv."""
    acc = {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            acc[int(row["seed"])] = float(row["test.pkl/ACC"])
    return acc


def read_per_class_f1(summary_path):
    """Return {English label: (mean, std)} from the overall summary section."""
    out = {}
    pat = re.compile(r"F1_(\S+)\s*:\s*([\d.]+)\s*±\s*([\d.]+)")
    with open(summary_path, encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if m and m.group(1) in F1_KEY_TO_LABEL:
                out[F1_KEY_TO_LABEL[m.group(1)]] = (
                    float(m.group(2)), float(m.group(3)),
                )
    return out


def plot_bars(acc_wocl, acc_cl, f1_wocl, f1_cl, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) Per-seed test accuracy, paired bars.
    ax = axes[0]
    seeds = sorted(acc_wocl)
    x = np.arange(len(seeds))
    width = 0.38
    for offset, (model, acc) in zip(
        (-width / 2, width / 2),
        (("w/o CL", acc_wocl), ("w/ masked CL", acc_cl)),
    ):
        vals = [acc[s] for s in seeds]
        bars = ax.bar(x + offset, vals, width,
                      color=MODEL_COLORS[model], label=model)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed{s}" for s in seeds])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(min(min(acc_wocl.values()), min(acc_cl.values())) - 3, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("(a) Test accuracy per seed", fontsize=12)

    # (b) Per-class F1, grouped bars with error bars.
    ax = axes[1]
    x = np.arange(len(ORDER))
    width = 0.38
    for offset, (model, f1) in zip(
        (-width / 2, width / 2),
        (("w/o CL", f1_wocl), ("w/ masked CL", f1_cl)),
    ):
        means = [f1[c][0] for c in ORDER]
        stds = [f1[c][1] for c in ORDER]
        ax.bar(x + offset, means, width, yerr=stds, capsize=3,
               color=MODEL_COLORS[model], label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER)
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(75, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("(b) Per-class F1 (mean ± std)", fontsize=12)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logging.info(f"Saved paired bar-chart figure to {output_path}")


def main(args):
    acc_wocl = read_test_acc(args.wocl_csv)
    acc_cl = read_test_acc(args.cl_csv)
    f1_wocl = read_per_class_f1(args.wocl_summary)
    f1_cl = read_per_class_f1(args.cl_summary)
    logging.info(f"w/o CL per-seed test acc: {acc_wocl}")
    logging.info(f"w/ CL per-seed test acc : {acc_cl}")
    if sorted(acc_wocl) != sorted(acc_cl):
        logging.warning("Seed sets differ between the two runs!")
    plot_bars(acc_wocl, acc_cl, f1_wocl, f1_cl, args.output)


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wocl_csv",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA/20260807-144458_multiseed/results_per_seed.csv",
    )
    parser.add_argument(
        "--cl_csv",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA_CL/20260807-170000_multiseed/results_per_seed.csv",
    )
    parser.add_argument(
        "--wocl_summary",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA/20260807-144458_multiseed/summary.txt",
    )
    parser.add_argument(
        "--cl_summary",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA_CL/20260807-170000_multiseed/summary.txt",
    )
    parser.add_argument("--output", default="working/esd_cl_bars.png")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
