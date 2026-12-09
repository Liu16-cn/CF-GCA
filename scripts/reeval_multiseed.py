"""Re-evaluate already-trained multi-seed checkpoints and recompute mean ± std.

This script is the re-evaluation counterpart of ``train.run_multi_seed``: it
skips training and only re-runs ``eval.eval`` on the best checkpoint of each
``seed{i}`` subdirectory, then aggregates the metrics with the same CSV /
summary writers used during training. Use it when the evaluation code (metric
definitions, label mapping, data split, ...) has been fixed *after* a multiseed
run and you want fresh numbers without retraining.

Example
-------
    cd scripts
    python reeval_multiseed.py \
        --multiseed_dir working/checkpoints/ESD/CF-GCA_ESD/20260806-222007_multiseed \
        --eval_sets test.pkl

Outputs are written next to the original ones with a ``_reeval`` suffix so the
raw training-time artifacts are never clobbered:
    results_per_seed_reeval.csv
    summary_reeval.txt
"""

import logging
import os
import re
import sys

# eval.py / train.py resolve the ``src`` package by replacing "scripts" with
# "src" in the cwd, so this script must be launched from the scripts/ directory.
lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

import argparse
import glob

import numpy as np

from configs.base import Config
# Reuse the exact metric / aggregation pipeline from train.py so the numbers
# are directly comparable to a fresh multi-seed training run.
from train import (
    _find_best_checkpoint,
    _write_results_csv,
    _write_summary,
    evaluate_best,
    reset_training_logger,
)


def _discover_seed_dirs(multiseed_dir: str):
    """Return ``(seeds, seed_dirs)`` sorted by seed index.

    Matches subdirectories named ``seed<int>`` (e.g. seed0, seed1, ...).
    """
    seed_dirs = glob.glob(os.path.join(multiseed_dir, "seed*"))
    pairs = []
    for d in seed_dirs:
        m = re.match(r"^seed(\d+)$", os.path.basename(d))
        if m and os.path.isdir(d):
            pairs.append((int(m.group(1)), d))
    pairs.sort(key=lambda x: x[0])
    if not pairs:
        raise FileNotFoundError(
            f"No seed<i> subdirectories found under {multiseed_dir}"
        )
    seeds = [p[0] for p in pairs]
    dirs = [p[1] for p in pairs]
    return seeds, dirs


def main(args):
    multiseed_dir = os.path.abspath(args.multiseed_dir)
    if not os.path.isdir(multiseed_dir):
        raise FileNotFoundError(f"Multiseed directory not found: {multiseed_dir}")

    # Top-level cfg.log is identical to each seed's cfg.log (only checkpoint_dir
    # differs); load it once and reuse for every seed.
    cfg_path = os.path.join(multiseed_dir, "cfg.log")
    if not os.path.exists(cfg_path):
        # Fall back to seed0's cfg.log if the top-level snapshot is missing.
        fallback = os.path.join(multiseed_dir, "seed0", "cfg.log")
        if not os.path.exists(fallback):
            raise FileNotFoundError(
                f"Neither {cfg_path} nor {fallback} exist; cannot load config."
            )
        cfg_path = fallback

    cfg = Config()
    cfg.load(cfg_path)
    # Pin checkpoint_dir to the multiseed root so any downstream cfg.save()
    # writes land here rather than wherever the original run pointed.
    cfg.checkpoint_dir = multiseed_dir

    eval_sets = [s.strip() for s in args.eval_sets.split(",") if s.strip()]
    if not eval_sets:
        raise ValueError("--eval_sets must contain at least one pkl filename.")

    seeds, seed_dirs = _discover_seed_dirs(multiseed_dir)
    logging.info(f"Multiseed dir: {multiseed_dir}")
    logging.info(f"Seeds found: {seeds}")
    logging.info(f"Eval sets: {eval_sets}")
    logging.info(f"data_name={cfg.data_name}, data_root={cfg.data_root}, "
                 f"num_classes={cfg.num_classes}")

    per_seed_results = []
    for seed, seed_dir in zip(seeds, seed_dirs):
        logging.info("=" * 70)
        logging.info(f"Re-evaluating seed={seed} from {seed_dir}")
        logging.info("=" * 70)
        reset_training_logger()

        ckpt_path, all_state_dict = _find_best_checkpoint(seed_dir)
        if ckpt_path is None:
            logging.error(
                f"No checkpoint found under {seed_dir}/weights, skipping seed={seed}."
            )
            per_seed_results.append({set_name: {} for set_name in eval_sets})
            continue
        logging.info(f"Using checkpoint: {ckpt_path} (all_state_dict={all_state_dict})")

        metrics = evaluate_best(cfg, seed_dir, eval_sets)
        per_seed_results.append(metrics)

        # Incremental write so partial progress is preserved on crash.
        csv_path = os.path.join(multiseed_dir, "results_per_seed_reeval.csv")
        _write_results_csv(csv_path, seeds[: len(per_seed_results)],
                           per_seed_results, eval_sets)

    # Final aggregation.
    csv_path = os.path.join(multiseed_dir, "results_per_seed_reeval.csv")
    _write_results_csv(csv_path, seeds, per_seed_results, eval_sets)
    summary_path = os.path.join(multiseed_dir, "summary_reeval.txt")
    summary_text = _write_summary(summary_path, seeds, per_seed_results, eval_sets)

    logging.info("=" * 70)
    logging.info("Re-evaluation finished. Summary (mean ± std):")
    logging.info("\n" + summary_text)
    logging.info(f"Results CSV : {csv_path}")
    logging.info(f"Summary file: {summary_path}")


def arg_parser():
    parser = argparse.ArgumentParser(
        description="Re-evaluate trained multi-seed checkpoints and recompute mean ± std."
    )
    parser.add_argument(
        "--multiseed_dir",
        type=str,
        required=True,
        help="Path to a *_multiseed directory containing seed<i>/ subdirectories.",
    )
    parser.add_argument(
        "--eval_sets",
        type=str,
        default="test.pkl",
        help="Comma-separated datasets for evaluation (default 'test.pkl').",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = arg_parser()
    main(args)
