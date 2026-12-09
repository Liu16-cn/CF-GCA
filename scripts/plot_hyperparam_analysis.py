"""Plot the IEMOCAP hyperparameter analysis: (a) heads, (b) lambda.

Reads the sweep CSV produced by run_hyperparam_sweep.py if it exists;
otherwise falls back to the editable data blocks below (HEADS_DATA /
LAMBDA_DATA), where you can paste your own mean +/- std numbers.

Outputs two single-panel figures matching the manuscript layout:
    working/param_heads.png   (replaces fig5.png)
    working/param_lambda.png  (replaces fig6.png)

Usage (from scripts/):
    python plot_hyperparam_analysis.py
    python plot_hyperparam_analysis.py --csv working/iemocap_hyperparam_sweep.csv
"""

import argparse
import csv
import logging
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# EDIT ME: fill in your own results (mean UW-ACC, std UW-ACC, mean Macro-F1,
# std Macro-F1) when you are not using the CSV from run_hyperparam_sweep.py.
# =====================================================================
HEADS_DATA = {
    # heads: (uw_acc_mean, uw_acc_std, macro_f1_mean, macro_f1_std)
    2: (None, None, None, None),
    4: (None, None, None, None),
    6: (78.88, 1.52, 78.27, 2.02),  # existing final 5-seed run
    8: (None, None, None, None),
}

LAMBDA_DATA = {
    # lambda: (uw_acc_mean, uw_acc_std, macro_f1_mean, macro_f1_std)
    0.2: (78.88, 1.52, 78.27, 2.02),  # existing final 5-seed run
    0.4: (None, None, None, None),
}
# =====================================================================


def read_csv(csv_path):
    """Return ({heads: [(mean,std)x2]}, {lambda: [(mean,std)x2]})."""
    heads, lambdas = {}, {}
    if not os.path.exists(csv_path):
        logging.warning(f"Sweep CSV not found: {csv_path}; using hard-coded data.")
        return heads, lambdas

    def _agg(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return (float(np.mean(vals)), float(np.std(vals)))

    with open(csv_path, encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))
    for p, store in (("heads", heads), ("lambda", lambdas)):
        for val in sorted({float(r["value"]) for r in raw if r["param"] == p}):
            rows = [r for r in raw if r["param"] == p and float(r["value"]) == val]
            uw_mean, uw_std = _agg(rows, "uw_acc")
            f1_mean, f1_std = _agg(rows, "macro_f1")
            store[val] = (uw_mean, uw_std, f1_mean, f1_std)
    return heads, lambdas


def _series(data):
    xs = sorted(x for x in data if data[x][0] is not None)
    return (
        xs,
        [data[x][0] for x in xs], [data[x][1] for x in xs],
        [data[x][2] for x in xs], [data[x][3] for x in xs],
    )


def _plot_panel(ax, xs, uw, uw_std, f1, f1_std, xlabel, title):
    ax.errorbar(xs, uw, yerr=uw_std, fmt="-o", capsize=4, color="#1f77b4",
                label="UW-ACC", linewidth=2)
    ax.errorbar(xs, f1, yerr=f1_std, fmt="--s", capsize=4, color="#d62728",
                label="Macro-F1", linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy / F1 (%)")
    ax.set_title(title, fontsize=12)
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)
    ax.legend()


def main(args):
    heads_csv, lambdas_csv = read_csv(args.csv)
    heads = heads_csv or HEADS_DATA
    lambdas = lambdas_csv or LAMBDA_DATA

    fig, ax = plt.subplots(figsize=(6.5, 5))
    _plot_panel(ax, *_series(heads), xlabel="Number of attention heads",
                title="(a) Attention heads")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_heads)), exist_ok=True)
    fig.savefig(args.output_heads, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved heads figure to {args.output_heads}")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    _plot_panel(ax, *_series(lambdas), xlabel=r"Balancing factor $\lambda$",
                title="(b) Lambda")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_lambda)), exist_ok=True)
    fig.savefig(args.output_lambda, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved lambda figure to {args.output_lambda}")

    logging.info("Heads: " + str(heads))
    logging.info("Lambda: " + str(lambdas))


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="working/iemocap_hyperparam_sweep.csv",
                        help="CSV from run_hyperparam_sweep.py (optional).")
    parser.add_argument("--output_heads", default="working/param_heads.png")
    parser.add_argument("--output_lambda", default="working/param_lambda.png")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
