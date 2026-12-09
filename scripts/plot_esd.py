"""Plot a hard-coded CF-GCA confusion matrix on ESD (5 classes)."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

LABELS = ["Angry", "Happy", "Sad", "Neutral", "Surprise"]

# Hard-coded confusion matrix (row-normalized percentages)
CMN = np.array([
    [88.67,  4.00,  2.00,  3.00,  2.33],
    [ 1.67, 92.00,  3.00,  0.33,  3.00],
    [ 0.00,  0.00, 98.67,  1.33,  0.00],
    [ 1.67,  2.67,  6.00, 89.67,  0.00],
    [ 1.67, 10.67,  0.67,  0.00, 87.00],
])


def main(output="working/Fig5b.png"):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        CMN, cmap="YlOrBr", annot=True, square=True, linecolor="black",
        linewidths=0.75, ax=ax, fmt=".2f", annot_kws={"size": 14},
        xticklabels=LABELS, yticklabels=LABELS,
        cbar_kws={"label": "Percentage (%)"},
    )
    ax.set_xlabel("Predicted", fontsize=16, fontweight="bold")
    ax.set_ylabel("Ground Truth", fontsize=16, fontweight="bold")
    ax.set_xticklabels(LABELS, fontsize=13)
    ax.set_yticklabels(LABELS, fontsize=13, rotation=90, va="center")
    fig.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix to {output}")


if __name__ == "__main__":
    main()