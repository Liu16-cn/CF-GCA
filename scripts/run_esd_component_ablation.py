"""Run the complete ESD component ablation for CF-GCA.

All variants share the final ESD recipe (configs/esd_cfgca_abl_a_cl.py) and
differ only in one disabled component:

  Full           : all components enabled (existing 5-seed run reused)
  w/o CL         : contrastive loss disabled (existing 5-seed run reused)
  w/o CF         : soft-aligned similarity feedback removed from the gate
  w/o Gating     : gating unit bypassed (attention output added directly)
  w/o Cross-Attn : cross-modal attention removed (per-stream residual FFN only)

Each variant is trained over ``--seeds`` seeds (1 by default to keep the
ablation cheap; the already-completed Full / w/o CL / w/o CF 5-seed runs are
reused regardless). The best validation accuracy is extracted from the
training log and the test metrics from the result CSV, then written to
working/esd_component_ablation.csv with columns: variant, seed, val_best_acc,
uw_acc, acc, macro_f1.

Usage (from scripts/):
    python run_esd_component_ablation.py
    python run_esd_component_ablation.py --seeds 0,1,2,3,4 --no_reuse
"""

import argparse
import csv
import glob
import logging
import os
import re
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import numpy as np

from train import run_multi_seed
from utils.configs import get_options

REUSE_DIRS = {
    "Full": (
        "working/checkpoints/ESD/CF-GCA_ESD_ablA_CL/"
        "20260807-170000_multiseed"
    ),
    "w/o CL": (
        "working/checkpoints/ESD/CF-GCA_ESD_ablA/"
        "20260807-144458_multiseed"
    ),
}

# (variant, config path or None for reused runs)
VARIANTS = [
    ("Full", None),
    ("w/o CL", None),
    ("w/o CF", "../src/configs/esd_cfgca_abl_wocf.py"),
    ("w/o Gating", "../src/configs/esd_cfgca_abl_wogate.py"),
    ("w/o Cross-Attn", "../src/configs/esd_cfgca_abl_wocross.py"),
]

SEED_RE = re.compile(r"Starting run with seed=(\d+)")
VAL_ACC_RE = re.compile(r"Validation:.* acc: ([0-9.]+)")


def _best_val_acc_per_seed(log_path):
    """Return {seed: best validation accuracy} from a multi_seed.log."""
    best = {}
    seed = None
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = SEED_RE.search(line)
            if m:
                seed = int(m.group(1))
                continue
            m = VAL_ACC_RE.search(line)
            if m and seed is not None:
                v = float(m.group(1))
                if seed not in best or v > best[seed]:
                    best[seed] = v
    return best


def _test_metrics_per_seed(multiseed_dir):
    """Return {seed: (uw_acc, acc, macro_f1)} from results_per_seed.csv."""
    out = {}
    csv_path = os.path.join(multiseed_dir, "results_per_seed.csv")
    with open(csv_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["seed"])] = (
                float(r["test.pkl/UW_ACC"]),
                float(r["test.pkl/ACC"]),
                float(r["test.pkl/MACRO_F1"]),
            )
    return out


def _collect(multiseed_dir):
    val = _best_val_acc_per_seed(os.path.join(multiseed_dir, "multi_seed.log"))
    test = _test_metrics_per_seed(multiseed_dir)
    seeds = sorted(set(val) | set(test))
    return [
        (s, val.get(s), test.get(s, (None, None, None))[0],
         test.get(s, (None, None, None))[1],
         test.get(s, (None, None, None))[2])
        for s in seeds
    ]


def _run_new_variant(cfg_path, seeds):
    cfg = get_options(cfg_path)
    # Capture the base directory BEFORE run_multi_seed, which mutates
    # cfg.checkpoint_dir to the per-seed directories.
    base = os.path.join(os.path.abspath(cfg.checkpoint_dir), cfg.name)
    logging.info(f"Training variant from {cfg_path} (name={cfg.name}) ...")
    run_multi_seed(cfg, seeds, ["test.pkl"])
    matches = glob.glob(os.path.join(base, "*_multiseed"))
    if not matches:
        raise FileNotFoundError(f"No multiseed dir found under {base}")
    return max(matches, key=os.path.getmtime)


def _find_existing(cfg_path):
    """Return the newest completed multiseed dir for a config, if any."""
    cfg = get_options(cfg_path)
    base = os.path.join(os.path.abspath(cfg.checkpoint_dir), cfg.name)
    matches = glob.glob(os.path.join(base, "*_multiseed"))
    return max(matches, key=os.path.getmtime) if matches else None


def main(args):
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows_out = []
    for variant, cfg_path in VARIANTS:
        reuse = REUSE_DIRS.get(variant)
        if reuse and not args.no_reuse and os.path.isdir(reuse):
            multiseed_dir = reuse
            logging.info(f"{variant}: reusing existing run {multiseed_dir}")
        elif not args.no_reuse and cfg_path:
            existing = _find_existing(cfg_path)
            if existing:
                multiseed_dir = existing
                logging.info(f"{variant}: reusing existing run {multiseed_dir}")
            else:
                multiseed_dir = _run_new_variant(cfg_path, seeds)
                logging.info(f"{variant}: new run at {multiseed_dir}")
        else:
            multiseed_dir = _run_new_variant(cfg_path, seeds)
            logging.info(f"{variant}: new run at {multiseed_dir}")
        for seed, val, uw, acc, f1 in _collect(multiseed_dir):
            rows_out.append({
                "variant": variant, "seed": seed,
                "val_best_acc": val, "uw_acc": uw, "acc": acc, "macro_f1": f1,
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["variant", "seed", "val_best_acc",
                           "uw_acc", "acc", "macro_f1"]
        )
        writer.writeheader()
        writer.writerows(rows_out)
    logging.info(f"Saved component-ablation results to {args.output}")

    # Quick mean +/- std summary per variant.
    logging.info("=" * 70)
    for variant in [v for v, _ in VARIANTS]:
        rows = [r for r in rows_out if r["variant"] == variant]
        if not rows:
            continue
        for key, label in (("val_best_acc", "Val"), ("uw_acc", "Test UW-ACC")):
            vals = [r[key] for r in rows if r[key] is not None]
            if vals:
                logging.info(
                    f"{variant:<14} {label:<12}: "
                    f"{np.mean(vals):.2f} +/- {np.std(vals):.2f}"
                )


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0",
                        help="Comma-separated seeds per new variant "
                             "(default 1 seed; completed runs are reused).")
    parser.add_argument("--no_reuse", action="store_true",
                        help="Retrain Full / w/o CL instead of reusing runs.")
    parser.add_argument("--output", default="working/esd_component_ablation.csv")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
