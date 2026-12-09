"""Redraw the paper's confusion-matrix figures from the final checkpoints.

Evaluates the best checkpoint of the final CF-GCA model on the IEMOCAP and ESD
test sets and saves normalized confusion matrices (percentage) in the style
used in the manuscript (YlOrBr heatmap with annotations, ``Predicted`` /
``Ground Truth`` axes, serif font).

When a multiseed directory is given, the representative seed is chosen
automatically as the one whose test accuracy is closest to the 5-seed mean, so
the figure reflects a typical run rather than an arbitrary seed.

Usage (from scripts/):
    python plot_confusion_matrices.py
    python plot_confusion_matrices.py --seed_index 0
    python plot_confusion_matrices.py \
        --output_iemocap ../fig7.png --output_esd ../fig8.png
"""

import argparse
import csv
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import numpy as np
import torch
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from configs.base import Config
from data.dataloader import build_train_test_dataset
from models import networks
from train import _find_best_checkpoint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Liberation Serif"]

IEMOCAP_LABELS = ["Angry", "Happy", "Sad", "Neutral"]  # ang=0, hap+exc=1, sad=2, neu=3
ESD_LABELS = ["Angry", "Happy", "Sad", "Neutral", "Surprise"]  # ang=0..sur=4


def _pick_representative_seed(multiseed_dir: str):
    """Return (seed, mean_acc) of the run closest to the 5-seed mean accuracy."""
    csv_path = os.path.join(multiseed_dir, "results_per_seed.csv")
    if not os.path.exists(csv_path):
        return None, None
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pairs = [(int(r["seed"]), float(r["test.pkl/ACC"])) for r in rows]
    mean = float(np.mean([v for _, v in pairs]))
    seed = min(pairs, key=lambda x: abs(x[1] - mean))[0]
    return seed, mean


def _resolve_seed_dir(path: str, seed_index: int):
    """Return (seed_dir, chosen_seed)."""
    if os.path.exists(os.path.join(path, "weights")):
        return path, None
    rep_seed, _ = _pick_representative_seed(path)
    seed = rep_seed if rep_seed is not None else seed_index
    child = os.path.join(path, f"seed{seed}")
    if os.path.isdir(child):
        return child, seed
    return path, None


def evaluate(cfg: Config, checkpoint_dir: str):
    """Run the best checkpoint over the test set; return (y_true, y_pred)."""
    ckpt_path, all_state_dict = _find_best_checkpoint(checkpoint_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found under {checkpoint_dir}/weights")
    logging.info(f"Using checkpoint: {ckpt_path} (all_state_dict={all_state_dict})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = getattr(networks, cfg.model_type)(cfg)
    weight = torch.load(ckpt_path, map_location=torch.device(device))
    if all_state_dict:
        weight = weight["state_dict_network"]
    network.load_state_dict(weight)
    network.eval()
    network.to(device)

    _, test_loader = build_train_test_dataset(cfg)
    y_true, y_pred = [], []
    with torch.no_grad():
        for input_ids, audio, label in tqdm(test_loader, desc="Evaluating"):
            input_ids = input_ids.to(device)
            audio = audio.to(device)
            out = network(input_ids, audio, return_contrastive_loss=False)[0]
            y_true.extend(label.cpu().numpy().tolist())
            y_pred.extend(out.argmax(dim=1).cpu().numpy().tolist())
    return y_true, y_pred


def plot_cm(y_true, y_pred, labels, save_path: str, title: str = None):
    """Normalized confusion matrix in the manuscript style (percentage)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        cmn, cmap="YlOrBr", annot=True, square=True, linecolor="black",
        linewidths=0.75, ax=ax, fmt=".2f", annot_kws={"size": 14},
        xticklabels=labels, yticklabels=labels,
        cbar_kws={"label": "Percentage (%)"},
    )
    ax.set_xlabel("Predicted", fontsize=16, fontweight="bold")
    ax.set_ylabel("Ground Truth", fontsize=16, fontweight="bold")
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_yticklabels(labels, fontsize=13)
    if title:
        ax.set_title(title, fontsize=14)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logging.info(f"Saved confusion matrix to {save_path}")

    acc = accuracy_score(y_true, y_pred) * 100
    macro_f1 = f1_score(y_true, y_pred, average="macro") * 100
    logging.info(f"  Acc = {acc:.2f}%, Macro-F1 = {macro_f1:.2f}%")
    return acc, macro_f1


def _load_cfg(seed_dir: str, test_set: str) -> Config:
    cfg = Config()
    cfg.load(os.path.join(seed_dir, "cfg.log"))
    cfg.data_valid = test_set
    return cfg


def main(args):
    for name, path, labels, out in (
        ("IEMOCAP", args.iemocap_dir, IEMOCAP_LABELS, args.output_iemocap),
        ("ESD", args.esd_dir, ESD_LABELS, args.output_esd),
    ):
        seed_dir, chosen_seed = _resolve_seed_dir(path, args.seed_index)
        logging.info(
            f"[{name}] checkpoint dir: {seed_dir} "
            f"(representative seed: {chosen_seed})"
        )
        y_true, y_pred = evaluate(_load_cfg(seed_dir, args.test_set), seed_dir)
        plot_cm(y_true, y_pred, labels, out, title=f"CF-GCA on {name}")


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--iemocap_dir",
        default="working/checkpoints/IEMOCAP/CF-GCA_IEMOCAP/20260807-230644_multiseed",
        help="Final IEMOCAP run dir (seed dir or multiseed dir).",
    )
    parser.add_argument(
        "--esd_dir",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA_CL/20260807-170000_multiseed",
        help="Final ESD run dir (seed dir or multiseed dir).",
    )
    parser.add_argument("--seed_index", type=int, default=0,
                        help="Fallback seed when no representative seed can be picked.")
    parser.add_argument("--test_set", type=str, default="test.pkl")
    parser.add_argument("--output_iemocap", default="working/confusion_iemocap.png")
    parser.add_argument("--output_esd", default="working/confusion_esd.png")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
