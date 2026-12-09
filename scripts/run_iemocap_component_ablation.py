"""Run the full IEMOCAP component ablation under the session-disjoint protocol.

Trains (or reuses) every variant of
``configs/iemocap_cv_sd.py`` and writes a single CSV with one row per
(variant, fold), plus a printed mean ± std over folds and a paired comparison
against the full model.

Variants: full, w/o CF (similarity feedback), w/o Gating, w/o Cross-Attn,
single-stream. All of them inherit the same 5-fold leave-one-session-out split
and the same validation policy, so the numbers are comparable by construction.

Usage (from ``scripts/``)::

    python run_iemocap_component_ablation.py --seeds 0,1,2,3,4
    python run_iemocap_component_ablation.py --seeds 0 --no_reuse
    python run_iemocap_component_ablation.py --only "w/o CF,single-stream"
"""

import argparse
import csv
import glob
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import numpy as np

from train import run_cv
from utils.configs import get_options
from utils import stats as stat_utils

VARIANTS = [
    ("full", "../src/configs/iemocap_cv_sd.py"),
    ("w/o CF", "../src/configs/iemocap_cfgca_abl_wocf.py"),
    ("w/o Gating", "../src/configs/iemocap_cfgca_abl_wogate.py"),
    ("w/o Cross-Attn", "../src/configs/iemocap_cfgca_abl_wocross.py"),
    ("single-stream", "../src/configs/iemocap_cfgca_single_stream.py"),
]

FIELDS = ["variant", "run_dir", "unit", "uw_acc", "acc", "macro_f1"]


def _fixed_cv_dir(cfg_path):
    """Deterministic CV directory per variant (makes the run resumable)."""
    cfg = get_options(cfg_path)
    return os.path.join("working", "checkpoints", "IEMOCAP", "ablation", cfg.name)


def _existing_run(cfg_path, n_expected):
    """Return the variant's CV dir only if it is *complete* (all fold x seeds)."""
    cv_dir = _fixed_cv_dir(cfg_path)
    path = os.path.join(cv_dir, "results_per_fold.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", newline="") as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    return cv_dir if n_rows >= n_expected else None


def _collect_from_dir(run_dir):
    """Read ``results_per_fold.csv`` of an existing run into rows."""
    path = os.path.join(run_dir, "results_per_fold.csv")
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "unit": r.get("run", r.get("fold", "")),
                    "uw_acc": r.get("test.pkl/UW_ACC", ""),
                    "acc": r.get("test.pkl/ACC", ""),
                    "macro_f1": r.get("test.pkl/MACRO_F1", ""),
                }
            )
    return rows


def _run_variant(cfg_path, seeds, fold_seed, val_ratio):
    cfg = get_options(cfg_path)
    n_folds = getattr(cfg, "cv_folds", 5)
    cv_dir = _fixed_cv_dir(cfg_path)
    logging.info("Training %s (%d folds, seeds=%s) -> %s", cfg.name, n_folds, list(seeds), cv_dir)
    # Fixed directory + skip_existing => the run is resumable at the fold x seed
    # level (completed units listed in results_per_fold.csv are not retrained).
    cv_dir, units, per_unit = run_cv(
        cfg, n_folds, fold_seed=fold_seed, val_ratio=val_ratio, seeds=tuple(seeds),
        cv_dir=cv_dir, skip_existing=True,
    )
    rows = []
    for unit, res in zip(units, per_unit):
        m = res.get("test.pkl", {})
        rows.append(
            {
                "unit": unit,
                "uw_acc": m.get("UW_ACC", ""),
                "acc": m.get("ACC", ""),
                "macro_f1": m.get("MACRO_F1", ""),
            }
        )
    return cv_dir, rows


def _fold_means(rows):
    """Mean UW-ACC per fold (averaging over training seeds), as a dict."""
    per_fold = {}
    for r in rows:
        if r["uw_acc"] in ("", None):
            continue
        fold = r["unit"].split("_seed")[0]
        per_fold.setdefault(fold, []).append(float(r["uw_acc"]))
    return {fold: float(np.mean(v)) for fold, v in per_fold.items()}


def main(args):
    wanted = None
    if args.only:
        wanted = {v.strip() for v in args.only.split(",") if v.strip()}
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_rows = []
    fold_means = {}
    n_folds = 5  # all ablation variants are session-disjoint 5-fold
    for name, cfg_path in VARIANTS:
        if wanted is not None and name not in wanted:
            continue
        reuse = None if args.no_reuse else _existing_run(cfg_path, len(seeds) * n_folds)
        if reuse:
            logging.info("%s: reusing (complete) %s", name, reuse)
            run_dir, rows = reuse, _collect_from_dir(reuse)
        else:
            run_dir, rows = _run_variant(cfg_path, seeds, args.fold_seed, args.val_ratio)
        for r in rows:
            r["variant"] = name
            r["run_dir"] = run_dir
        all_rows.extend(rows)
        fold_means[name] = _fold_means(rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r.get(k, "") for k in FIELDS})
    logging.info("Saved %d rows to %s", len(all_rows), args.output)

    logging.info("=" * 70)
    logging.info("Session-disjoint ablation (UW-ACC, mean ± std over folds)")
    for name, means in fold_means.items():
        vals = np.array(list(means.values()), dtype=float)
        if vals.size == 0:
            continue
        logging.info(
            "  %-14s %.2f ± %.2f  (folds: %s)",
            name, vals.mean(),
            vals.std(ddof=1) if vals.size > 1 else 0.0,
            ", ".join("{}={:.2f}".format(k, v) for k, v in sorted(means.items())),
        )

    base = fold_means.get("full")
    if base:
        logging.info("=" * 70)
        logging.info("Paired comparison against the full model (fold-level):")
        for name, means in fold_means.items():
            if name == "full":
                continue
            common = sorted(set(base) & set(means))
            if len(common) < 2:
                continue
            a = [means[k] for k in common]
            b = [base[k] for k in common]
            test = stat_utils.paired_t_test(a, b)
            logging.info(
                "  %-14s Δ = %+.2f  95%% CI [%+.2f, %+.2f]  t=%.2f  p=%.3f  dz=%.2f",
                name, test["mean_diff"],
                test["mean_diff"] - 1.96 * test["std_diff"] / np.sqrt(test["n"]),
                test["mean_diff"] + 1.96 * test["std_diff"] / np.sqrt(test["n"]),
                test["t"], test["p"], test["dz"],
            )


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--fold_seed", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--only", default=None,
                        help="Comma-separated variant names to run.")
    parser.add_argument("--no_reuse", action="store_true",
                        help="Retrain even if a completed run directory exists.")
    parser.add_argument("--output", default="working/iemocap_component_ablation.csv")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main(arg_parser())
