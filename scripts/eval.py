import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
import csv
import glob
import argparse
import torch
import json
import matplotlib.pyplot as plt
import numpy as np

try:  # seaborn is only needed for the confusion-matrix plot, not for metrics
    import seaborn as sns
except ImportError:  # pragma: no cover - depends on the local environment
    sns = None
from sklearn.metrics import confusion_matrix
from data.dataloader import build_train_test_dataset
from tqdm.auto import tqdm
from models import networks
from configs.base import Config
from typing import Tuple, List, Dict
from utils.metrics import calculate_accuracy, calculate_f1_score  # noqa: F401

# English -> Chinese emotion name mapping (used for MELD's 7-class mode whose
# label order is only recoverable from the classes.json saved by preprocess.py).
_EMOTION_EN2ZH = {
    "anger": "愤怒",
    "joy": "愉悦",
    "happiness": "愉悦",
    "neutral": "中性",
    "sadness": "悲伤",
    "surprise": "惊讶",
    "fear": "恐惧",
    "disgust": "厌恶",
}

# Default 5-class ordering shared by IEMOCAP / ESD / MELD. Matches LABEL_MAP in
# scripts/preprocess.py: ang=0, hap=1, sad=2, neu=3, sur=4.
_DEFAULT_LABEL_NAMES_5 = ["愤怒", "愉悦", "悲伤", "中性", "惊讶"]

# IEMOCAP 4-class ordering (MemoCMT protocol): ang=0, hap+exc=1, sad=2, neu=3.
_DEFAULT_LABEL_NAMES_4 = ["愤怒", "愉悦", "悲伤", "中性"]


def get_label_names(cfg) -> List[str]:
    """Return the ordered emotion label names for a dataset config.

    The 5-class setup (IEMOCAP / ESD / MELD default) shares a fixed ordering.
    For MELD preprocessed with ``--all_classes`` (7 classes), the label-to-index
    mapping is non-deterministic (built from a ``set`` in preprocess.py), so we
    read it back from the ``classes.json`` saved alongside the pkls.
    """
    num_classes = getattr(cfg, "num_classes", 5)
    data_name = getattr(cfg, "data_name", "")

    if data_name == "IEMOCAP" and num_classes == 4:
        return _DEFAULT_LABEL_NAMES_4

    if data_name == "MELD" and num_classes != 5:
        classes_json = os.path.join(cfg.data_root, "classes.json")
        if os.path.exists(classes_json):
            with open(classes_json, "r") as f:
                name2idx = json.load(f)
            idx2name = {int(idx): name for name, idx in name2idx.items()}
            names_en = [idx2name[i] for i in range(len(idx2name))]
            return [_EMOTION_EN2ZH.get(name.lower(), name) for name in names_en]
        logging.warning(
            "MELD with num_classes=%d but no classes.json in %s; "
            "falling back to default 5-class labels (may be incorrect).",
            num_classes,
            cfg.data_root,
        )

    return _DEFAULT_LABEL_NAMES_5

def plot_normalized_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str] = None,
    save_path: str = None,
    cmap: str = "YlOrBr",
    figsize: Tuple[int, int] = (8, 5.5),
    dpi: int = 300
):
    """
    绘制归一化混淆矩阵图。

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        class_names: 类别名称列表，默认为 ["Anger", "Happiness", "Sadness", "Neutral"]
        save_path: 保存路径，默认为 "confusion_matrix.png"
        cmap: 热力图颜色映射
        figsize: 图像尺寸
        dpi: 图像分辨率
    """

    plt.rcParams["font.family"] = "Times New Roman"
    if sns is None:
        raise RuntimeError(
            "seaborn is required for confusion-matrix plots (pip install seaborn). "
            "Metrics do not need it: rerun without --confusion_matrix / --plot."
        )

    cm_matrix = confusion_matrix(y_true, y_pred)
    cm_normalized = (cm_matrix.astype("float") / cm_matrix.sum(axis=1)[:, np.newaxis]) * 100

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_normalized,
        cmap=cmap,
        annot=True,
        square=True,
        linecolor="black",
        linewidths=0.75,
        ax=ax,
        fmt=".2f",
        annot_kws={"size": 16},
        xticklabels=class_names,
        yticklabels=class_names,
    )
    ax.set_xlabel("Predicted", fontsize=18, fontweight="bold")
    ax.set_ylabel("Ground Truth", fontsize=18, fontweight="bold")
    ax.xaxis.set_ticklabels(class_names, fontsize=16)
    ax.yaxis.set_ticklabels(class_names, fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, format="png", dpi=dpi)
    plt.show()


def eval(cfg, checkpoint_path, all_state_dict=True, cm=False, save_plot=True):
    """评估给定 checkpoint 的指标。

    Args:
        cfg: 配置对象。
        checkpoint_path: 权重文件路径。
        all_state_dict: 若为 True，则从 ``state_dict_network`` 字段加载（.pt 全状态）。
        cm: 是否在内联打印混淆矩阵并保存。
        save_plot: 是否保存归一化混淆矩阵图。多种子重复评估时设为 False 以避免互相覆盖。
    """
    label_names = get_label_names(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = getattr(networks, cfg.model_type)(cfg)
    network.to(device)

    # Build dataset. Evaluation is always on CLEAN data: temporarily disable
    # training-time augmentation so no augmenter is attached (the evaluated
    # loader is the second one, which is never augmented anyway).
    _aug_enabled = getattr(cfg, "train_aug_enabled", False)
    cfg.train_aug_enabled = False
    _, test_ds = build_train_test_dataset(cfg)
    cfg.train_aug_enabled = _aug_enabled
    weight = torch.load(checkpoint_path, map_location=torch.device(device))
    if all_state_dict:
        weight = weight["state_dict_network"]

    network.load_state_dict(weight)
    network.eval()
    network.to(device)

    y_actu = []
    y_pred = []

    for every_test_list in tqdm(test_ds):
        input_ids, audio, label = every_test_list
        input_ids = input_ids.to(device)
        audio = audio.to(device)
        label = label.to(device)
        with torch.no_grad():
            output = network(input_ids, audio)[0]
            _, preds = torch.max(output, 1)
            y_actu.extend(label.detach().cpu().numpy().tolist())
            y_pred.extend(preds.detach().cpu().numpy().tolist())
    
    
    # 计算准确率指标 (UW-ACC = UAR, ACC = overall accuracy, W-ACC = support-
    # weighted recall which equals ACC by definition; see utils/metrics.py)
    uw_acc, acc, w_acc = calculate_accuracy(y_actu, y_pred)

    # 计算 F1 指标（固定标签顺序 = 模型输出顺序，避免某类缺失时错位）
    class_labels = list(range(cfg.num_classes))
    macro_f1, weighted_f1, per_class_f1 = calculate_f1_score(
        y_actu, y_pred, labels=class_labels
    )

    print(f"Number of classes: {cfg.num_classes}, Per-class F1: {per_class_f1}")

    if len(label_names) != len(per_class_f1):
        raise ValueError(
            f"label_names length ({len(label_names)}) != number of classes "
            f"({len(per_class_f1)}) for data_name={cfg.data_name}, "
            f"num_classes={cfg.num_classes}. Check get_label_names()."
        )

    # 构造每一类 F1 的字典方便后续记录
    per_class_f1_dict = {f"F1_{name}": round(val * 100, 2) for name, val in zip(label_names, per_class_f1)}

    if cm:
        cm_matrix = confusion_matrix(y_actu, y_pred)
        print("Confusion Matrix: \n", cm_matrix)
        if sns is None:
            print("seaborn not installed: skipping the confusion-matrix figure.")
        else:
            cmn = (cm_matrix.astype("float") / cm_matrix.sum(axis=1)[:, np.newaxis]) * 100

            ax = plt.subplots(figsize=(8, 5.5))[1]
            sns.heatmap(
                cmn, cmap="YlOrBr", annot=True, square=True, linecolor="black",
                linewidths=0.75, ax=ax, fmt=".2f", annot_kws={"size": 16},
            )
            ax.set_xlabel("Predicted", fontsize=18, fontweight="bold")
            ax.set_ylabel("Ground Truth", fontsize=18, fontweight="bold")
            ax.xaxis.set_ticklabels(label_names, fontsize=16)
            ax.yaxis.set_ticklabels(label_names, fontsize=16)
            plt.tight_layout()
            plt.savefig(f"confusion_matrix_{cfg.name}_{cfg.data_valid}.png", format="png", dpi=300)

    if save_plot and sns is not None:
        save_path = f"confusion_matrix_{cfg.name}_{cfg.data_valid}.png"
        plot_normalized_confusion_matrix(y_actu, y_pred, class_names=label_names, save_path=save_path)

    cm_matrix = confusion_matrix(y_actu, y_pred)
    cm_normalized = (cm_matrix.astype("float") / cm_matrix.sum(axis=1)[:, np.newaxis]) * 100

    return uw_acc, acc, w_acc, macro_f1, weighted_f1, per_class_f1_dict, cm_matrix, cm_normalized


def find_checkpoint_folder(path):
    """Recursively collect checkpoint folders (dirs holding cfg.log + weights/).

    Files are skipped during recursion so ``os.listdir`` never raises
    NotADirectoryError on entries like ``checkpoint_0.pth`` or ``cfg.log``.
    """
    if not os.path.isdir(path):
        return []
    candidate = os.listdir(path)
    if "weights" in candidate and "cfg.log" in candidate:
        return [path]
    list_candidates = []
    for c in candidate:
        full = os.path.join(path, c)
        if os.path.isdir(full):
            list_candidates += find_checkpoint_folder(full)
    return list_candidates


def main(args):
    logging.info("Finding checkpoints")
    list_checkpoints = find_checkpoint_folder(args.checkpoint_path)
    if not list_checkpoints:
        logging.error(
            "No checkpoint folders found under %s "
            "(looked for directories containing cfg.log + weights/).",
            args.checkpoint_path,
        )
        return
    test_set = args.test_set if args.test_set is not None else "test.pkl"
    csv_path = os.path.basename(args.checkpoint_path) + "_{}.csv".format(test_set)
    
    # 动态构建字段名 - 现在 UW-ACC 代表 Unweighted Accuracy (Balanced Accuracy)
    base_fields = ["UW_ACC", "ACC", "W_ACC", "MACRO_F1", "W_F1", "Time", "Model", "Settings"]
    
    first_run = True
    for ckpt in list_checkpoints:
        meta_info = ckpt.split("/")
        time, settings, model_name = meta_info[-1], meta_info[-2], meta_info[-3]
        logging.info(f"Evaluating: {model_name}/{settings}/{time}")
        
        cfg_path = os.path.join(ckpt, "cfg.log")
        if args.latest:
            ckpt_path = glob.glob(os.path.join(ckpt, "weights", "*.pt"))
            ckpt_path = ckpt_path[0] if ckpt_path else glob.glob(os.path.join(ckpt, "weights", "*.pth"))[0]
            all_state_dict = ckpt_path.endswith(".pt")
        else:
            ckpt_path = os.path.join(ckpt, "weights/best_acc/checkpoint_0_0.pt")
            all_state_dict = True
            if not os.path.exists(ckpt_path):
                ckpt_path = os.path.join(ckpt, "weights/best_acc/checkpoint_0.pth")
                all_state_dict = False

        cfg = Config()
        cfg.load(cfg_path)
        cfg.data_valid = test_set
        if args.data_root:
            cfg.data_root = args.data_root
            cfg.data_name = args.data_name

        # Label names depend on the dataset / num_classes of this checkpoint
        # (e.g. MELD 5-class shares IEMOCAP's order; 7-class reads classes.json).
        label_names = get_label_names(cfg)

        uw_acc, acc, w_acc, macro_f1, weighted_f1, per_class_f1, cm_matrix, cm_normalized = eval(
            cfg, ckpt_path, all_state_dict=all_state_dict, cm=args.confusion_matrix
        )

        cm_csv_path = os.path.splitext(csv_path)[0] + "_confusion_matrix.csv"
        with open(cm_csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Confusion Matrix (Counts)"] + label_names)
            for i, row in enumerate(cm_matrix):
                writer.writerow([label_names[i]] + list(row))
            writer.writerow([])
            writer.writerow(["Confusion Matrix (Percentage %)"] + label_names)
            for i, row in enumerate(cm_normalized):
                writer.writerow([label_names[i]] + [round(v, 2) for v in row])

        # 准备写入数据 - UW_ACC 是 Unweighted Accuracy (Balanced Accuracy)
        row_data = {
            "UW_ACC": round(uw_acc * 100, 2),
            "ACC": round(acc * 100, 2),
            "W_ACC": round(w_acc * 100, 2),
            "MACRO_F1": round(macro_f1 * 100, 2),
            "W_F1": round(weighted_f1 * 100, 2),
            "Time": time, 
            "Model": model_name, 
            "Settings": settings
        }
        row_data.update(per_class_f1)

        # 写入 CSV
        if first_run:
            all_fields = base_fields + list(per_class_f1.keys())
            with open(csv_path, "w", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=all_fields)
                writer.writeheader()
            first_run = False

        with open(csv_path, "a", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=all_fields)
            writer.writerow(row_data)

        # 打印日志 - 突出显示 UW-ACC 和 Macro-F1
        logging.info(
            f"\nUW-ACC (Balanced Acc): {row_data['UW_ACC']}% | "
            f"ACC: {row_data['ACC']}% | "
            f"W-ACC: {row_data['W_ACC']}%"
        )
        logging.info(
            f"MACRO-F1: {row_data['MACRO_F1']}% | "
            f"Weighted-F1: {row_data['W_F1']}%"
        )
        logging.info(f"Per-Class F1: {per_class_f1}")


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-ckpt", "--checkpoint_path", type=str, default="working/checkpoints/MELD/CFGCA_bert_hubert_base/seed0/weights/best_acc")
    parser.add_argument("-r", "--recursive", action="store_true")
    parser.add_argument("-l", "--latest", action="store_true")
    parser.add_argument("-t", "--test_set", type=str, default=None)
    parser.add_argument("-cm", "--confusion_matrix", action="store_true")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--data_name", type=str, default="MELD")
    return parser.parse_args()


if __name__ == "__main__":
    args = arg_parser()
    if not args.recursive:
        main(args)
    else:
        main(args)
