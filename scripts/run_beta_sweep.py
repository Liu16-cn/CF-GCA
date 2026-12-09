"""Beta (similarity-feedback strength) sensitivity sweep.

The gate receives ``beta * similarity``; ``beta`` (``sim_scale``) is a learned
scalar by default. The reviewers asked for a sensitivity analysis of this
parameter, so this script *freezes* it at a grid of constants (keeping every
other component identical) and trains each setting over several seeds.

Two protocols are supported through ``--cfg``:

* default ``configs/iemocap_cv.py`` -- fast, utterance-level random split
  (``cv_folds=1``): 6 betas x 5 seeds = 30 runs. Use this to locate the useful
  range.
* ``configs/iemocap_cv_sd.py`` -- session-disjoint 5-fold: 6 betas x (5 folds x
  seeds), i.e. the protocol-matched version of the same curve (5x more
  expensive). The summary then averages over folds, not over runs.

Output: one CSV row per (beta, seed/fold) plus a printed mean ± std per beta.

Usage (from ``scripts/``)::

    python run_beta_sweep.py --seeds 0,1,2,3,4
    python run_beta_sweep.py --cfg ../src/configs/iemocap_cv_sd.py --seeds 0,1,2,3,4
    python run_beta_sweep.py --betas 0,0.25,0.5,1,2,4 --out working/iemocap_beta_sweep.csv
"""

import argparse
import csv
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import numpy as np

from train import reset_training_logger, run_cv, run_multi_seed
from utils.configs import get_options


def _run_setting(cfg_path, beta, seeds, fold_seed=0, val_ratio=0.1):
    """Train one beta value; return ``[(unit, test_metrics_dict), ...]``."""
    cfg = get_options(cfg_path)
    cfg.sim_scale_init = float(beta)
    # Freeze beta so the sweep measures the strength itself, not its adaptation.
    cfg.trainable_sim_scale = False
    cfg.name = "{}_beta{:g}".format(cfg.name, float(beta))

    logging.info("=" * 70)
    logging.info("beta=%g -> %s", beta, cfg.name)
    logging.info("=" * 70)
    reset_training_logger()

    if getattr(cfg, "cv_folds", 1) >= 2:
        # Fixed directory + skip_existing => resumable at the fold x seed level.
        cv_dir = os.path.join("working", "checkpoints", "IEMOCAP", "beta_sweep", cfg.name)
        _, units, per_unit = run_cv(
            cfg, cfg.cv_folds, fold_seed=fold_seed, val_ratio=val_ratio,
            seeds=tuple(seeds), cv_dir=cv_dir, skip_existing=True,
        )
        return [(u, r.get("test.pkl", {})) for u, r in zip(units, per_unit)]

    _, per_seed = run_multi_seed(cfg, seeds, ["test.pkl"])
    return [("seed{}".format(s), r.get("test.pkl", {})) for s, r in zip(seeds, per_seed)]


def _summarise(rows):
    """Mean ± std per beta, with the unit being the fold (CV) or the seed."""
    per_beta = {}
    for r in rows:
        if r["uw_acc"] is None:
            continue
        unit = r["unit"].split("_seed")[0]
        per_beta.setdefault(r["beta"], {}).setdefault(unit, []).append(r["uw_acc"])
    summary = []
    for beta, units in per_beta.items():
        unit_means = [float(np.mean(v)) for v in units.values()]
        std = float(np.std(unit_means, ddof=1)) if len(unit_means) > 1 else 0.0
        summary.append((beta, float(np.mean(unit_means)), std, len(unit_means)))
    return sorted(summary, key=lambda x: x[0])


def main(args):
    betas = [float(b.strip()) for b in args.betas.split(",") if b.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows = []

    for beta in betas:
        for unit, metrics in _run_setting(
            args.cfg, beta, seeds, fold_seed=args.fold_seed, val_ratio=args.val_ratio
        ):
            rows.append(
                {
                    "beta": beta,
                    "unit": unit,
                    "uw_acc": metrics.get("UW_ACC"),
                    "acc": metrics.get("ACC"),
                    "macro_f1": metrics.get("MACRO_F1"),
                }
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["beta", "unit", "uw_acc", "acc", "macro_f1"]
        )
        writer.writeheader()
        writer.writerows(rows)

    logging.info("=" * 70)
    logging.info("Beta sweep summary (UW_ACC, mean ± std over units)")
    logging.info("=" * 70)
    for beta, mean, std, n in _summarise(rows):
        logging.info("  beta=%-6g %.2f ± %.2f (n=%d units)", beta, mean, std, n)
    logging.info("Saved beta sweep to %s", args.out)


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", default="../src/configs/iemocap_cv.py")
    parser.add_argument(
        "--betas",
        default="0,0.25,0.5,1,2,4",
        help="Comma-separated beta values; 0 disables the feedback (≈ w/o CF).",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--fold_seed", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--out", default="working/iemocap_beta_sweep.csv")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main(arg_parser())
