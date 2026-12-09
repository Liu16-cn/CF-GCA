"""t-SNE / confusion-matrix / feature-metric analysis of the ESD CL ablation.

Extracts the fused pre-classifier features (and predictions) of two trained
CF-GCA checkpoints on the official ESD test split:

  (a) CF-GCA trained without the contrastive loss (ablA), and
  (b) CF-GCA trained with the masked contrastive loss (ablA_CL, final model).

The script can produce, depending on the options:
  * a side-by-side t-SNE figure, colored either by emotion or by whether the
    prediction is correct (misclassified points in red -- usually shows the
    CL benefit more clearly than emotion coloring);
  * a side-by-side normalized confusion matrix figure;
  * printed feature-quality metrics (silhouette, intra/inter-class distance
    ratio) on the raw features.

The same random seed / perplexity is used for both t-SNE embeddings so the two
panels are directly comparable.

Usage (from scripts/):
    python tsne_esd_cl_ablation.py --color_by correct
    python tsne_esd_cl_ablation.py --feature hidden --perplexity 50 --n_iter 1500
    python tsne_esd_cl_ablation.py --save_confusion working/esd_cl_confusion.png
"""

import argparse
import itertools
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import numpy as np
import torch
from tqdm.auto import tqdm
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, silhouette_score

from configs.base import Config
from data.dataloader import build_train_test_dataset
from models import networks
from train import _find_best_checkpoint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ESD label order (preprocess.py): ang=0, hap=1, sad=2, neu=3, sur=4.
ESD_LABELS = ["Angry", "Happy", "Sad", "Neutral", "Surprise"]
EMOTION_COLORS = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd"]
CORRECT_COLOR = "#2ca02c"
WRONG_COLOR = "#d62728"


def _resolve_seed_dir(path: str, seed_index: int) -> str:
    """If ``path`` is a multiseed dir, point at its ``seed{seed_index}`` child."""
    if os.path.exists(os.path.join(path, "weights")):
        return path
    child = os.path.join(path, f"seed{seed_index}")
    if os.path.isdir(child):
        return child
    return path


def extract_features(cfg: Config, checkpoint_dir: str, feature_type: str):
    """Run one checkpoint over the test set; return (features, labels, preds)."""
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
    feats, labels, preds = [], [], []
    with torch.no_grad():
        for input_ids, audio, label in tqdm(test_loader, desc="Extracting features"):
            input_ids = input_ids.to(device)
            audio = audio.to(device)
            # CFGCA.forward returns (out, cls_token, text_feat, audio_feat) when
            # the contrastive branch is disabled.
            outputs = network(input_ids, audio, return_contrastive_loss=False)
            out, cls_token = outputs[0], outputs[1]
            if feature_type == "hidden":
                feat = torch.nn.functional.leaky_relu(network.linear_0(cls_token))
            else:
                feat = cls_token
            feats.append(feat.float().cpu().numpy())
            labels.append(label.cpu().numpy())
            preds.append(out.argmax(dim=1).cpu().numpy())

    return (np.concatenate(feats, axis=0),
            np.concatenate(labels, axis=0),
            np.concatenate(preds, axis=0))


def _subsample(feats, labels, preds, max_per_class: int, seed: int):
    """Balanced subsampling; a smaller, balanced set often makes clusters clearer."""
    if max_per_class <= 0:
        return feats, labels, preds
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(labels):
        cls_idx = np.where(labels == c)[0]
        if len(cls_idx) > max_per_class:
            cls_idx = rng.choice(cls_idx, size=max_per_class, replace=False)
        idx.append(cls_idx)
    idx = np.concatenate(idx)
    return feats[idx], labels[idx], preds[idx]


def cluster_metrics(feats, labels):
    """Return (intra-class distance, inter-class distance, ratio inter/intra)."""
    classes = np.unique(labels)
    centroids = {c: feats[labels == c].mean(axis=0) for c in classes}
    intra = np.mean([
        np.mean(np.linalg.norm(feats[labels == c] - centroids[c], axis=1))
        for c in classes
    ])
    inter = np.mean([
        np.linalg.norm(centroids[a] - centroids[b])
        for a, b in itertools.combinations(classes, 2)
    ])
    return float(intra), float(inter), float(inter / max(intra, 1e-9))


def run_tsne(feats: np.ndarray, seed: int, perplexity: int, n_iter: int) -> np.ndarray:
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        init="pca",
        random_state=seed,
    )
    return tsne.fit_transform(feats)


def plot_comparison(
    emb_wocl, emb_cl, labels_wocl, labels_cl, preds_wocl, preds_cl,
    sil_wocl, sil_cl, output_path: str, point_size: float, color_by: str,
):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = [
        (axes[0], emb_wocl, labels_wocl, preds_wocl, "CF-GCA (w/o CL)", sil_wocl),
        (axes[1], emb_cl, labels_cl, preds_cl, "CF-GCA (w/ masked CL)", sil_cl),
    ]
    for ax, emb, labels, preds, title, sil in panels:
        if color_by == "correct":
            correct = preds == labels
            acc = 100.0 * correct.mean()
            ax.scatter(emb[~correct, 0], emb[~correct, 1],
                       c=WRONG_COLOR, label="Misclassified", s=point_size,
                       alpha=0.85, edgecolors="none")
            ax.scatter(emb[correct, 0], emb[correct, 1],
                       c=CORRECT_COLOR, label="Correct", s=point_size,
                       alpha=0.55, edgecolors="none")
            ax.set_title(f"{title}\nAcc = {acc:.1f}%", fontsize=12)
        else:
            for c, label_name in enumerate(ESD_LABELS):
                mask = labels == c
                ax.scatter(emb[mask, 0], emb[mask, 1],
                           c=EMOTION_COLORS[c], label=label_name,
                           s=point_size, alpha=0.8, edgecolors="none")
                cx, cy = emb[mask, 0].mean(), emb[mask, 1].mean()
                ax.scatter(cx, cy, marker="*", s=180, c=EMOTION_COLORS[c],
                           edgecolors="black", linewidths=0.6, zorder=5)
            ax.set_title(f"{title}\nSilhouette = {sil:.3f}", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=9, markerscale=2, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logging.info(f"Saved t-SNE figure to {output_path}")


def save_confusion(labels_wocl, preds_wocl, labels_cl, preds_cl, output_path):
    """Side-by-side normalized confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, y, p, title in (
        (axes[0], labels_wocl, preds_wocl, "CF-GCA (w/o CL)"),
        (axes[1], labels_cl, preds_cl, "CF-GCA (w/ masked CL)"),
    ):
        cm = confusion_matrix(y, p, labels=list(range(5)))
        cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(ESD_LABELS, rotation=45, ha="right")
        ax.set_yticklabels(ESD_LABELS)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}",
                        ha="center", va="center", fontsize=8)
        ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=axes, fraction=0.03)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logging.info(f"Saved confusion-matrix figure to {output_path}")


def _load_cfg(seed_dir: str, test_set: str) -> Config:
    cfg = Config()
    cfg.load(os.path.join(seed_dir, "cfg.log"))
    cfg.data_valid = test_set
    return cfg


def main(args):
    wocl_dir = _resolve_seed_dir(args.wocl, args.seed_index)
    cl_dir = _resolve_seed_dir(args.cl, args.seed_index)
    logging.info(f"w/o CL checkpoint dir: {wocl_dir}")
    logging.info(f"w/ CL checkpoint dir : {cl_dir}")

    feats_wocl, labels_wocl, preds_wocl = extract_features(
        _load_cfg(wocl_dir, args.test_set), wocl_dir, args.feature
    )
    feats_cl, labels_cl, preds_cl = extract_features(
        _load_cfg(cl_dir, args.test_set), cl_dir, args.feature
    )

    sil_wocl = silhouette_score(feats_wocl, labels_wocl)
    sil_cl = silhouette_score(feats_cl, labels_cl)
    intra_wocl, inter_wocl, ratio_wocl = cluster_metrics(feats_wocl, labels_wocl)
    intra_cl, inter_cl, ratio_cl = cluster_metrics(feats_cl, labels_cl)
    logging.info(
        f"Silhouette: w/o CL = {sil_wocl:.3f}, w/ CL = {sil_cl:.3f}"
    )
    logging.info(
        f"Intra/inter-class distance ratio: w/o CL = {ratio_wocl:.3f} "
        f"(intra {intra_wocl:.2f}, inter {inter_wocl:.2f}); "
        f"w/ CL = {ratio_cl:.3f} (intra {intra_cl:.2f}, inter {inter_cl:.2f})"
    )

    # t-SNE on a balanced subsample (keeps the figure clean and fast).
    feats_wocl_s, labels_wocl_s, preds_wocl_s = _subsample(
        feats_wocl, labels_wocl, preds_wocl, args.max_per_class, args.seed
    )
    feats_cl_s, labels_cl_s, preds_cl_s = _subsample(
        feats_cl, labels_cl, preds_cl, args.max_per_class, args.seed
    )
    emb_wocl = run_tsne(feats_wocl_s, args.seed, args.perplexity, args.n_iter)
    emb_cl = run_tsne(feats_cl_s, args.seed, args.perplexity, args.n_iter)
    plot_comparison(
        emb_wocl, emb_cl,
        labels_wocl_s, labels_cl_s, preds_wocl_s, preds_cl_s,
        sil_wocl, sil_cl, args.output, args.point_size, args.color_by,
    )

    if args.save_confusion:
        save_confusion(
            labels_wocl, preds_wocl, labels_cl, preds_cl, args.save_confusion
        )


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wocl",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA/20260807-144458_multiseed/seed0",
        help="Checkpoint dir of CF-GCA without CL (seed dir or multiseed dir).",
    )
    parser.add_argument(
        "--cl",
        default="working/checkpoints/ESD/CF-GCA_ESD_ablA_CL/20260807-170000_multiseed/seed0",
        help="Checkpoint dir of CF-GCA with masked CL (seed dir or multiseed dir).",
    )
    parser.add_argument("--seed_index", type=int, default=0,
                        help="Seed subdirectory to use when a multiseed dir is given.")
    parser.add_argument("--test_set", type=str, default="test.pkl")
    parser.add_argument("--feature", choices=["fused", "hidden"], default="hidden",
                        help="'fused' = pooled fused cls_token (768-d); "
                             "'hidden' = 128-d feature after the first linear+leaky ReLU "
                             "(default; usually shows much clearer emotion clusters).")
    parser.add_argument("--perplexity", type=int, default=30)
    parser.add_argument("--n_iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="t-SNE random seed.")
    parser.add_argument("--max_per_class", type=int, default=0,
                        help="Balanced subsample size per class (0 = use all samples).")
    parser.add_argument("--point_size", type=float, default=14)
    parser.add_argument("--color_by", choices=["emotion", "correct"], default="emotion",
                        help="Color t-SNE points by emotion or by prediction correctness.")
    parser.add_argument("--save_confusion", type=str, default=None,
                        help="Optional path to also save side-by-side confusion matrices.")
    parser.add_argument("--output", default="working/tsne_esd_cl_ablation.png")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
