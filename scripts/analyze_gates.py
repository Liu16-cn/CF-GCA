"""Analyse the gate statistics dumped by ``eval_robustness.py``.

Answers the two questions the reviewers raised:

1. **Does the gate move when a modality becomes unreliable?**
   For every perturbation we compare the mean gate of the text-guided stream
   (which admits *audio* evidence) and of the audio-guided stream (which admits
   *text* evidence) against the clean condition.

2. **Is the gate related to semantic consistency and to performance?**
   We report the gate-vs-similarity correlation, the gate for correct vs
   incorrect predictions, and, for the conflict conditions, the gate on the
   conflicted subset alone.

**Unit of analysis.** A *unit* is one trained model: a training seed for
multi-seed runs, or a fold for cross-validation runs. Folds have different
numbers of held-out utterances (1023 .. 1241 on IEMOCAP), so samples can never be
paired *across* units. Every statistic here is therefore computed on the
per-unit means first (summary: mean ± std over units; paired tests: n = number
of units), which is also what the paper reports. Only the histogram pools
samples, because a density does not need pairing.

Outputs (written next to the ``gates_*.npz`` files):

* ``gate_summary.csv`` -- per-condition gate / metric summary (mean ± std over units)
* ``gate_tests.csv``   -- paired comparisons vs the clean condition
* ``fig_gate_by_condition.png``, ``fig_gate_hist_conflict.png``,
  ``fig_gate_vs_correct.png``

Usage (from ``scripts/``)::

    python analyze_gates.py --dir working/robustness/sd_beta5_fold
"""

import argparse
import csv
import glob
import json
import logging
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from utils import stats as stat_utils  # noqa: E402

GATE_KEYS = ("gate_text", "gate_audio")
GATE_LABELS = {
    "gate_text": "text-guided stream gate\n(admits audio evidence)",
    "gate_audio": "audio-guided stream gate\n(admits text evidence)",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_runs(directory):
    """Return ``{condition: {fold: npz-dict}}`` with seeds averaged within fold.

    A *unit* is one fold (session-disjoint). For multi-seed CV runs the
    per-sample continuous arrays (``gate_*``, ``sim_*``) are averaged
    element-wise across seeds---the sample order is identical across seeds
    because every seed evaluates the same held-out fold---while the identity
    arrays (``label``/``conflict``/``donor``/``pred``/``prob``) are taken from
    the first seed. For single-seed (non-CV) runs the seed itself is the unit.
    """
    raw = {}
    for path in sorted(glob.glob(os.path.join(directory, "gates_*.npz"))):
        with np.load(path) as data:
            item = {k: data[k] for k in data.files}
        cond = str(item["condition"])
        if "fold" in item:
            unit = int(item["fold"])
        else:
            unit = int(item["seed"])
        raw.setdefault(cond, {}).setdefault(unit, []).append(item)
    if not raw:
        raise FileNotFoundError("No gates_*.npz files found in {}".format(directory))

    CONT = ("gate_text", "gate_audio", "gate_text_low", "gate_audio_low",
            "sim_ta", "sim_at")
    IDENT = ("label", "pred", "prob", "conflict", "donor", "condition",
             "fold", "seed")

    out = {}
    for cond, units in raw.items():
        for unit, items in units.items():
            agg = {k: items[0][k] for k in IDENT if k in items[0]}
            for k in CONT:
                if k in items[0]:
                    stacked = np.stack(
                        [np.asarray(it[k], dtype=np.float64) for it in items if k in it]
                    )
                    agg[k] = stacked.mean(axis=0)
            out.setdefault(cond, {})[unit] = agg
    return out


def load_metrics(directory):
    """Read the task metrics produced by ``eval_robustness.py`` and average over units."""
    path = os.path.join(directory, "robustness.csv")
    if not os.path.exists(path):
        logging.warning("robustness.csv not found; task metrics will be omitted")
        return {}
    per_cond = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            per_cond.setdefault(row["condition"], []).append(row)
    agg = {}
    for cond, rows in per_cond.items():
        entry = {}
        for key in ("uw_acc", "acc", "macro_f1"):
            values = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
            if values:
                entry[key] = round(float(np.mean(values)), 2)
        agg[cond] = entry
    return agg


def unit_vals(runs, cond, key):
    """Per-unit mean of ``key`` (NaN-aware) -> ``(values, unit_ids)``."""
    units = sorted(runs[cond])
    values = np.array(
        [float(np.nanmean(np.asarray(runs[cond][u][key], dtype=np.float64))) for u in units],
        dtype=np.float64,
    )
    return values, np.array(units)


def _masked_unit_vals(runs, cond, key, selector):
    """Per-unit mean of ``key`` restricted by ``selector(item) -> bool mask``.

    Returns ``(values, units)`` where units without any selected sample are
    skipped, so folds with no conflicted sample do not poison the average.
    """
    values, units = [], []
    for unit in sorted(runs[cond]):
        item = runs[cond][unit]
        mask = selector(item)
        if mask is None or not np.any(mask):
            continue
        arr = np.asarray(item[key], dtype=np.float64)[mask]
        values.append(float(np.nanmean(arr)))
        units.append(unit)
    return np.array(values, dtype=np.float64), np.array(units)


def _align(values_a, units_a, values_b, units_b):
    """Restrict two per-unit vectors to their common units."""
    common, ia, ib = np.intersect1d(units_a, units_b, return_indices=True)
    if common.size == 0:
        return None, None
    return values_a[ia], values_b[ib]


# ---------------------------------------------------------------------------
# Summaries and tests
# ---------------------------------------------------------------------------
def summarise(runs, metrics=None):
    """Per-condition gate summary, with the unit being one trained model."""
    metrics = metrics or {}
    rows = []
    for cond in runs:
        item = runs[cond][sorted(runs[cond])[0]]
        row = {
            "condition": cond,
            "n_units": len(runs[cond]),
            "n": int(len(item["label"])),
        }
        for key in GATE_KEYS + ("gate_text_low", "gate_audio_low", "sim_ta", "sim_at"):
            values, _units = unit_vals(runs, cond, key)
            row[key + "_mean"] = round(float(np.nanmean(values)), 4)
            row[key + "_std"] = round(
                float(np.nanstd(values, ddof=1)) if values.size > 1 else 0.0, 4
            )
        row.update(metrics.get(cond, {}))
        row["n_conflict"] = int(np.sum(np.asarray(item.get("conflict", np.zeros(1, bool)))))
        rows.append(row)
    return rows


def comparison_tests(runs, baseline="clean"):
    """Paired comparison of every condition against ``baseline``.

    Two complementary levels are reported:

    * **fold/seed level** (``delta_vs_clean``, ``p``, ``dz``, ``n_units``): the
      unit is one trained model, which is the right level for inference because
      utterances inside a fold are not independent of each other;
    * **sample level** (``frac_negative``, ``p_sample``, ``dz_sample``,
      ``n_samples``): per-utterance paired differences pooled over units. These
      describe *how consistently* the gate moves for individual utterances and
      should be labelled descriptive in the paper.
    """
    if baseline not in runs:
        logging.warning("baseline %r not found; skipping paired tests", baseline)
        return []
    out = []
    for cond in runs:
        if cond == baseline:
            continue
        for key in GATE_KEYS:
            cur, cur_units = unit_vals(runs, cond, key)
            base, base_units = unit_vals(runs, baseline, key)
            cur_a, base_a = _align(cur, cur_units, base, base_units)
            if cur_a is None or cur_a.size < 2:
                continue
            test = stat_utils.paired_t_test(cur_a, base_a)

            diffs = []
            for unit in np.intersect1d(cur_units, base_units):
                a = np.asarray(runs[cond][int(unit)][key], dtype=np.float64)
                b = np.asarray(runs[baseline][int(unit)][key], dtype=np.float64)
                n = min(a.size, b.size)
                diffs.append(a[:n] - b[:n])
            diff = np.concatenate(diffs) if diffs else np.array([])
            diff = diff[~np.isnan(diff)]
            sample_test = (
                stat_utils.paired_t_test(diff, np.zeros_like(diff))
                if diff.size > 1 else {"p": float("nan"), "dz": float("nan")}
            )

            out.append(
                {
                    "condition": cond,
                    "gate": key,
                    "mean": round(float(np.mean(cur)), 4),
                    "std": round(float(np.std(cur, ddof=1)) if cur.size > 1 else 0.0, 4),
                    "delta_vs_clean": round(test["mean_diff"], 4),
                    "t": round(test["t"], 3) if np.isfinite(test["t"]) else "",
                    "p": round(test["p"], 4) if np.isfinite(test["p"]) else "",
                    "dz": round(test["dz"], 3) if np.isfinite(test["dz"]) else "",
                    "n_units": test["n"],
                    "n_samples": int(diff.size),
                    "frac_negative": round(float(np.mean(diff < 0)), 4) if diff.size else "",
                    "p_sample": round(sample_test["p"], 6)
                    if np.isfinite(sample_test["p"]) else "",
                    "dz_sample": round(sample_test["dz"], 3)
                    if np.isfinite(sample_test["dz"]) else "",
                }
            )
    return out


def conflict_tests(runs):
    """Within each unit: gate on conflicted vs consistent samples."""
    out = []
    for cond in runs:
        any_item = runs[cond][sorted(runs[cond])[0]]
        if not np.any(np.asarray(any_item.get("conflict", np.zeros(1, bool)))):
            continue
        for key in GATE_KEYS:
            conflict_vals, _ = _masked_unit_vals(
                runs, cond, key, lambda it: np.asarray(it.get("conflict", []), dtype=bool)
            )
            consistent_vals, _ = _masked_unit_vals(
                runs, cond, key,
                lambda it: ~np.asarray(it.get("conflict", np.zeros(1, bool)), dtype=bool),
            )
            out.append(
                {
                    "condition": cond,
                    "gate": key,
                    "n_units": int(conflict_vals.size),
                    "conflict_mean": round(float(np.nanmean(conflict_vals)), 4)
                    if conflict_vals.size else "",
                    "consistent_mean": round(float(np.nanmean(consistent_vals)), 4)
                    if consistent_vals.size else "",
                    "delta": round(float(np.nanmean(conflict_vals) - np.nanmean(consistent_vals)), 4)
                    if conflict_vals.size and consistent_vals.size else "",
                }
            )
    return out


def correctness_table(runs):
    """Gate mean for correct vs incorrect predictions, averaged over units."""
    rows = []
    for cond in runs:
        entry = {"condition": cond, "n_units": len(runs[cond])}
        accs = []
        has_wrong = False
        for unit in sorted(runs[cond]):
            item = runs[cond][unit]
            correct = np.asarray(item["pred"]) == np.asarray(item["label"])
            accs.append(float(np.mean(correct)))
            if not correct.all() and correct.any():
                has_wrong = True
        entry["acc"] = round(100.0 * float(np.mean(accs)), 2)
        if not has_wrong:
            rows.append(entry)
            continue
        for key in GATE_KEYS:
            right, _ = _masked_unit_vals(
                runs, cond, key,
                lambda it: np.asarray(it["pred"]) == np.asarray(it["label"]),
            )
            wrong, _ = _masked_unit_vals(
                runs, cond, key,
                lambda it: np.asarray(it["pred"]) != np.asarray(it["label"]),
            )
            entry[key + "_correct"] = round(float(np.nanmean(right)), 4) if right.size else ""
            entry[key + "_wrong"] = round(float(np.nanmean(wrong)), 4) if wrong.size else ""
        rows.append(entry)
    return rows


def similarity_correlation(runs):
    """Per-unit correlation between the gate and the similarity it receives."""
    rows = []
    for cond in runs:
        row = {"condition": cond, "n_units": len(runs[cond])}
        for key, sim_key in (("gate_text", "sim_ta"), ("gate_audio", "sim_at")):
            rs = []
            for unit in sorted(runs[cond]):
                item = runs[cond][unit]
                rs.append(_pearson(item[key], item[sim_key]))
            rs = np.array([r for r in rs if np.isfinite(r)], dtype=np.float64)
            row[key + "_vs_sim_r"] = round(float(np.mean(rs)), 3) if rs.size else ""
        rows.append(row)
    return rows


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _plt():
    """Import matplotlib lazily so the statistics work headless/without it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _order(conditions):
    """Deterministic, readable ordering: clean first, then by family."""
    def key(name):
        family_order = {"clean": 0, "audio": 1, "text_drop": 2, "text_missing": 3, "conflict": 4}
        family = name.split("_")[0] if not name.startswith("text_missing") else "text_missing"
        if name.startswith("audio"):
            family = "audio"
        elif name.startswith("text_drop"):
            family = "text_drop"
        elif name.startswith("conflict"):
            family = "conflict"
        return (family_order.get(family, 5), name)

    return sorted(conditions, key=key)


def plot_by_condition(runs, out_path):
    plt = _plt()
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Liberation Serif"]
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8

    # Curated order and clean display names (noise/degradation increasing).
    display = {
        "clean": "Clean",
        "audio_snr20": "SNR 20 dB", "audio_snr10": "SNR 10 dB",
        "audio_snr5": "SNR 5 dB", "audio_snr0": "SNR 0 dB",
        "text_drop50": "50\% words\ndropped", "text_drop80": "80\% words\ndropped",
        "text_missing": "Text\nmissing",
        "conflict_a100": "Audio\nconflict", "conflict_t100": "Text\nconflict",
    }
    conds = [c for c in display if c in runs]
    labels = [display[c] for c in conds]

    means = {k: [] for k in GATE_KEYS}
    errs = {k: [] for k in GATE_KEYS}
    for cond in conds:
        for key in GATE_KEYS:
            values, _units = unit_vals(runs, cond, key)
            means[key].append(float(np.nanmean(values)))
            errs[key].append(
                float(np.nanstd(values, ddof=1) / np.sqrt(max(1, values.size)))
                if values.size > 1 else 0.0
            )

    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(conds))
    width = 0.38
    ax.bar(
        x - width / 2, means["gate_text"], width, yerr=errs["gate_text"],
        capsize=3, color="#2E75B6", edgecolor="#1B4F72", linewidth=0.6,
        label="Text-guided gate (admits audio)", error_kw=dict(lw=1.0, capthick=1.0),
        zorder=3,
    )
    ax.bar(
        x + width / 2, means["gate_audio"], width, yerr=errs["gate_audio"],
        capsize=3, color="#E8930C", edgecolor="#9C6200", linewidth=0.6,
        label="Audio-guided gate (admits text)", error_kw=dict(lw=1.0, capthick=1.0),
        zorder=3,
    )

    # Faint reference at the clean gate values to highlight the shift.
    if "clean" in runs:
        clean_t = float(np.nanmean(unit_vals(runs, "clean", "gate_text")[0]))
        clean_a = float(np.nanmean(unit_vals(runs, "clean", "gate_audio")[0]))
        ax.axhline(clean_t, color="#2E75B6", ls=":", lw=1.0, alpha=0.5)
        ax.axhline(clean_a, color="#E8930C", ls=":", lw=1.0, alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Gate value", fontsize=14, fontweight="bold")
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0.45, 0.85)
    ax.grid(axis="y", alpha=0.25, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=11, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_conflict_hist(runs, out_path):
    plt = _plt()
    clean = "clean"
    conflict = [c for c in runs if c.startswith("conflict_a") and c.endswith("100")]
    if not conflict:
        conflict = [c for c in runs if c.startswith("conflict_a")]
    if not conflict or clean not in runs:
        logging.warning("histogram skipped: need a 'clean' and a conflict_a* condition")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key in zip(axes, GATE_KEYS):
        base = np.concatenate([np.asarray(runs[clean][u][key]) for u in sorted(runs[clean])])
        ax.hist(base, bins=40, alpha=0.6, label="clean", color="#54A24B", density=True)
        for cond in conflict[:1]:
            vals = []
            for unit in sorted(runs[cond]):
                item = runs[cond][unit]
                mask = np.asarray(item.get("conflict", np.zeros(len(item[key]), bool)), dtype=bool)
                if mask.any():
                    vals.append(np.asarray(item[key])[mask])
            if vals:
                ax.hist(np.concatenate(vals), bins=40, alpha=0.6, label=cond,
                        color="#E45756", density=True)
        ax.set_title(GATE_LABELS[key], fontsize=10)
        ax.set_xlabel("gate value")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_correctness(rows, out_path):
    rows = [r for r in rows if "gate_text_correct" in r and r.get("gate_text_correct") != ""]
    if not rows:
        logging.warning("correctness figure skipped: no unit has both correct and wrong predictions")
        return
    plt = _plt()
    conds = [r["condition"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    width = 0.38
    for ax, key in zip(axes, GATE_KEYS):
        correct = [r.get(key + "_correct", np.nan) for r in rows]
        wrong = [r.get(key + "_wrong", np.nan) for r in rows]
        idx = np.arange(len(conds))
        ax.bar(idx - width / 2, correct, width, label="correct", color="#4C78A8")
        ax.bar(idx + width / 2, wrong, width, label="incorrect", color="#F58518")
        ax.set_xticks(idx)
        ax.set_xticklabels(conds, rotation=60, ha="right", fontsize=8)
        ax.set_title(GATE_LABELS[key], fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("mean gate value")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        # Union of keys, preserving first-seen order: rows may legitimately omit
        # fields (e.g. units with no incorrect prediction).
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def main(args):
    runs = load_runs(args.dir)
    n_units = len(runs[sorted(runs)[0]])
    logging.info(
        "Loaded %d conditions, %d unit(s) [seed or fold]: %s",
        len(runs), n_units, ", ".join(_order(list(runs))),
    )

    summary = summarise(runs, load_metrics(args.dir))
    _write_csv(os.path.join(args.dir, "gate_summary.csv"), summary)

    tests = comparison_tests(runs, baseline=args.baseline)
    _write_csv(os.path.join(args.dir, "gate_tests.csv"), tests)

    conflicts = conflict_tests(runs)
    _write_csv(os.path.join(args.dir, "gate_conflict_tests.csv"), conflicts)

    corr = similarity_correlation(runs)
    _write_csv(os.path.join(args.dir, "gate_similarity_correlation.csv"), corr)

    correct = correctness_table(runs)
    _write_csv(os.path.join(args.dir, "gate_correctness.csv"), correct)

    if not args.no_figures:
        plot_by_condition(runs, os.path.join(args.dir, "fig_gate_by_condition.png"))
        plot_conflict_hist(runs, os.path.join(args.dir, "fig_gate_hist_conflict.png"))
        plot_correctness(correct, os.path.join(args.dir, "fig_gate_vs_correct.png"))

    logging.info("Summary (gate means over units, task metrics):")
    for row in summary:
        logging.info(
            "  %-16s gate_text %.3f ± %.3f  gate_audio %.3f ± %.3f  UW-ACC %s  n_conflict %d",
            row["condition"], row["gate_text_mean"], row["gate_text_std"],
            row["gate_audio_mean"], row["gate_audio_std"],
            row.get("uw_acc", "-"), row["n_conflict"],
        )
    if tests:
        logging.info("Paired comparisons vs %s (unit = seed/fold):", args.baseline)
        for row in sorted(tests, key=lambda r: -abs(r["delta_vs_clean"]))[:8]:
            logging.info(
                "  %-16s %-10s delta %+.4f (n=%d, p=%s, dz=%s)",
                row["condition"], row["gate"], row["delta_vs_clean"],
                row["n_units"], row["p"], row["dz"],
            )
    with open(os.path.join(args.dir, "analysis_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="working/robustness/iemocap_main")
    parser.add_argument("--baseline", default="clean")
    parser.add_argument("--no_figures", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main(arg_parser())
