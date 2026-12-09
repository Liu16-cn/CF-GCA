"""Plot the session-disjoint (leave-one-session-out) IEMOCAP confusion matrix.

The existing ``plot_confusion_matrices.py`` evaluates the global random-split
``test.pkl``; this script instead evaluates each CV fold on its own held-out
session and aggregates the predictions, matching the session-disjoint protocol
used in the revised paper.

Usage (from scripts/):
    python plot_confusion_sd.py \
        --run_dir working/checkpoints/IEMOCAP/SD_emotion2vec/CF-GCA \
        --cv_folds 5 --seeds 0 \
        --output working/confusion_iemocap_sd.png
"""

import argparse
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from eval_robustness import load_network, resolve_checkpoint, resolve_cfg
from data.dataloader import build_cv_fold_datasets

LABELS = ["Angry", "Happy", "Sad", "Neutral"]  # ang=0, hap+exc=1, sad=2, neu=3


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = resolve_cfg(args.run_dir, seed=args.seeds[0], fold=0)

    y_true, y_pred = [], []
    for fold in range(args.cv_folds):
        for seed in args.seeds:
            ckpt = resolve_checkpoint(args.run_dir, seed, fold=fold)
            network = load_network(cfg, ckpt, device=device)
            _, _, test_loader = build_cv_fold_datasets(
                cfg, fold, args.cv_folds, fold_seed=args.fold_seed,
                val_ratio=args.val_ratio,
            )
            with torch.no_grad():
                for input_ids, audio, label in tqdm(
                    test_loader, desc=f"fold{fold}_seed{seed}", leave=False
                ):
                    input_ids = input_ids.to(device)
                    audio = audio.to(device)
                    out = network(input_ids, audio, return_contrastive_loss=False)[0]
                    y_true.extend(label.cpu().numpy().tolist())
                    y_pred.extend(out.argmax(dim=1).cpu().numpy().tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        cmn, cmap="YlOrBr", annot=True, square=True, linecolor="black",
        linewidths=0.75, ax=ax, fmt=".2f", annot_kws={"size": 14},
        xticklabels=LABELS, yticklabels=LABELS,
        cbar_kws={"label": "Percentage (%)"},
    )
    ax.set_xlabel("Predicted", fontsize=16, fontweight="bold")
    ax.set_ylabel("Ground Truth", fontsize=16, fontweight="bold")
    ax.set_xticklabels(LABELS, fontsize=13)
    ax.set_yticklabels(LABELS, fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    acc = accuracy_score(y_true, y_pred) * 100
    macro_f1 = f1_score(y_true, y_pred, average="macro") * 100
    logging.info(f"Saved session-disjoint confusion matrix to {args.output}")
    logging.info(f"Acc = {acc:.2f}%, Macro-F1 = {macro_f1:.2f}% "
                 f"(n={len(y_true)} samples)")


def arg_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", required=True, help="CV run dir with fold{i}_seed{s}/.")
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--fold_seed", type=int, default=0)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--output", default="working/confusion_iemocap_sd.png")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    args = arg_parser()
    args.seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    main(args)
