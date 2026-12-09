"""Run the IEMOCAP hyperparameter sweep (attention heads / contrastive lambda).

Varies ``num_attention_head`` in ``--heads`` and ``contrastive_loss_weight`` in
``--lambdas`` on top of the final IEMOCAP config (configs/iemocap_cv.py), runs
multi-seed training for each setting, and collects the test-set metrics into a
CSV that plot_hyperparam_analysis.py can turn into the paper's two figures.

The default settings (heads=6, lambda=0.2) already have a finished 5-seed run,
so by default they are reused from the existing results_per_seed.csv instead of
being retrained (override with --no_default_reuse to force a fresh run).

Usage (from scripts/):
    python run_hyperparam_sweep.py                       # 1 seed per setting
    python run_hyperparam_sweep.py --seeds 0,1,2,3,4     # 5 seeds per setting
    python run_hyperparam_sweep.py --heads 2,4,6,8 --lambdas 0.0,0.1,0.2,0.3
"""

import argparse
import csv
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

from configs.iemocap_cv import Config
from train import reset_training_logger, train_one_run

DEFAULT_CSV = (
    "working/checkpoints/IEMOCAP/CF-GCA_IEMOCAP/"
    "20260807-230644_multiseed/results_per_seed.csv"
)


def _load_default(default_csv):
    """Return [(seed, uw_acc, acc, macro_f1)] from the existing final run."""
    rows = []
    if not os.path.exists(default_csv):
        return rows
    with open(default_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((
                int(r["seed"]),
                float(r["test.pkl/UW_ACC"]),
                float(r["test.pkl/ACC"]),
                float(r["test.pkl/MACRO_F1"]),
            ))
    return rows


def _collect(cfg, seeds, tag):
    """Train one setting and return [(seed, uw_acc, acc, macro_f1)]."""
    per_seed = []
    for seed in seeds:
        reset_training_logger()
        metrics = train_one_run(
            cfg, seed, base_dir=os.path.join("working", "hyperparam", tag),
            eval_sets=["test.pkl"],
        )
        m = metrics.get("test.pkl", {})
        per_seed.append((
            seed,
            m.get("UW_ACC"),
            m.get("ACC"),
            m.get("MACRO_F1"),
        ))
    return per_seed


def main(args):
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows_out = []

    for h in args.heads:
        if not args.no_default_reuse and h == args.default_head:
            rows = _load_default(args.default_csv)
            if rows:
                logging.info(f"heads={h}: reusing default run results "
                             f"({len(rows)} seeds)")
            else:
                cfg = Config(num_attention_head=h,
                             name=f"CF-GCA_IEMOCAP_head{h}")
                rows = _collect(cfg, seeds, f"head{h}")
        else:
            cfg = Config(num_attention_head=h, name=f"CF-GCA_IEMOCAP_head{h}")
            rows = _collect(cfg, seeds, f"head{h}")
        for seed, uw, acc, f1 in rows:
            rows_out.append({
                "param": "heads", "value": h, "seed": seed,
                "uw_acc": uw, "acc": acc, "macro_f1": f1,
            })

    for lam in args.lambdas:
        if not args.no_default_reuse and abs(lam - args.default_lambda) < 1e-9:
            rows = _load_default(args.default_csv)
            if rows:
                logging.info(f"lambda={lam}: reusing default run results "
                             f"({len(rows)} seeds)")
            else:
                cfg = Config(
                    contrastive_loss_weight=lam,
                    use_contrastive_loss=lam > 0,
                    name=f"CF-GCA_IEMOCAP_lambda{lam}",
                )
                rows = _collect(cfg, seeds, f"lambda{lam}")
        else:
            cfg = Config(
                contrastive_loss_weight=lam,
                use_contrastive_loss=lam > 0,
                name=f"CF-GCA_IEMOCAP_lambda{lam}",
            )
            rows = _collect(cfg, seeds, f"lambda{lam}")
        for seed, uw, acc, f1 in rows:
            rows_out.append({
                "param": "lambda", "value": lam, "seed": seed,
                "uw_acc": uw, "acc": acc, "macro_f1": f1,
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["param", "value", "seed", "uw_acc", "acc", "macro_f1"]
        )
        writer.writeheader()
        writer.writerows(rows_out)
    logging.info(f"Saved sweep results to {args.output} "
                 f"({len(rows_out)} rows)")


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=str, default="2,4,6,8",
                        help="Comma-separated attention head counts.")
    parser.add_argument("--lambdas", type=str, default="0.0,0.1,0.2,0.3",
                        help="Comma-separated contrastive loss weights.")
    parser.add_argument("--seeds", type=str, default="0",
                        help="Comma-separated seeds per setting.")
    parser.add_argument("--default_head", type=int, default=6)
    parser.add_argument("--default_lambda", type=float, default=0.2)
    parser.add_argument("--default_csv", type=str, default=DEFAULT_CSV)
    parser.add_argument("--no_default_reuse", action="store_true",
                        help="Retrain the default heads=6 / lambda=0.2 settings "
                             "instead of reusing the existing run.")
    parser.add_argument("--output", default="working/iemocap_hyperparam_sweep.csv")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    args.heads = [int(x.strip()) for x in args.heads.split(",") if x.strip()]
    args.lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    main(args)
