"""Paired separability diagnostic for the soft-aligned similarity feedback.

Go / no-go question (REVISION_HANDOVER.md P1): can the soft-aligned similarity
signal distinguish a matched text-audio pair from a mismatched one (audio or
text replaced by a different-emotion utterance)?

    AUROC ~= 0.5  -> the signal itself is not separable; no injection redesign
                     can rescue the "conflict suppression" claim.
    AUROC >= 0.7  -> the signal is separable; the bottleneck is the injection
                     (scalar logit bias + sigmoid saturation), worth redesigning.

Reads the per-sample exports ``gates_<unit>_<condition>.npz`` produced by
``eval_robustness.py`` (fields: sim_ta, sim_at, gate_text, gate_audio, label,
conflict). Pure NumPy -- no torch / GPU / checkpoint needed, so it runs anywhere
the exports exist.

For every unit (seed or fold) and every perturbation condition it reports, per
signal:

    mean_clean, mean_cond, delta   paired mean shift
    dz                             Cohen's dz = mean(diff) / std(diff)
    auroc                          P(clean > condition), Mann-Whitney with
                                   tie correction (0.5 = chance)

Conflict conditions are restricted to the actually-conflicted subset
(``conflict`` flag), so conflict_a030 uses only its ~30 % replaced samples.

Usage (from ``scripts/``)::

    python check_similarity.py --dir working/robustness/iemocap_seed0
    python check_similarity.py --dir working/robustness/sd_beta5_fold
    python check_similarity.py --dir working/robustness/sd_cfgca_fold --plots

Outputs ``similarity_separability.csv`` (+ optional PNG histograms) in --out
(default: the input directory).
"""

import argparse
import csv
import os
import re
import sys

import numpy as np

SIGNALS = ["sim_ta", "sim_at", "gate_text", "gate_audio"]

# Conditions compared against clean, in report order.
CONDITIONS = [
    "conflict_a100", "conflict_a030",
    "conflict_t100", "conflict_t030",
    "audio_snr0", "audio_snr5", "audio_snr10", "audio_snr20",
    "text_missing", "text_drop80", "text_drop50", "text_drop20",
]

FILENAME_RE = re.compile(r"^gates_(?P<unit>.+)_(?P<cond>[a-z0-9_]+)\.npz$")


def auroc_mannwhitney(pos, neg):
    """P(pos > neg) + 0.5 * P(pos == neg), via tie-corrected rank sum."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    n1, n2 = len(pos), len(neg)
    if n1 == 0 or n2 == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    ranks = np.empty(len(allv), dtype=np.float64)
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(u1 / (n1 * n2))


def cohens_dz(clean, cond):
    diff = np.asarray(clean, dtype=np.float64) - np.asarray(cond, dtype=np.float64)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else float("nan")


def discover_units(directory):
    """Map unit tag -> {condition: npz path} from gates_*.npz filenames."""
    units = {}
    for fname in sorted(os.listdir(directory)):
        m = FILENAME_RE.match(fname)
        if not m:
            continue
        # unit is greedy-safe: condition names are known vocabulary
        unit, cond = m.group("unit"), m.group("cond")
        if cond not in CONDITIONS and cond != "clean":
            # unknown condition suffix -> try splitting from the right on known names
            for known in CONDITIONS + ["clean"]:
                if fname.endswith("_" + known + ".npz"):
                    unit = fname[len("gates_"):-len("_" + known + ".npz")]
                    cond = known
                    break
            else:
                continue
        units.setdefault(unit, {})[cond] = os.path.join(directory, fname)
    return units


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compare_unit(clean, cond_data, cond_name):
    """Rows of paired statistics for one (unit, condition)."""
    n = len(clean["label"])
    if len(cond_data["label"]) != n or not np.array_equal(
        clean["label"], cond_data["label"]
    ):
        raise ValueError(
            "sample order/labels differ between clean and {} "
            "(re-run eval_robustness with the same split)".format(cond_name)
        )
    keep = np.ones(n, dtype=bool)
    if cond_name.startswith("conflict") and "conflict" in cond_data:
        keep = cond_data["conflict"].astype(bool)
    rows = []
    for sig in SIGNALS:
        a = clean.get(sig)
        b = cond_data.get(sig)
        if a is None or b is None:
            continue
        a = np.asarray(a, dtype=np.float64)[keep]
        b = np.asarray(b, dtype=np.float64)[keep]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if len(a) < 2:
            continue
        rows.append({
            "condition": cond_name,
            "signal": sig,
            "n": int(len(a)),
            "mean_clean": round(float(a.mean()), 5),
            "mean_cond": round(float(b.mean()), 5),
            "delta": round(float(b.mean() - a.mean()), 5),
            "dz": round(cohens_dz(a, b), 4),
            "auroc": round(auroc_mannwhitney(a, b), 4),
        })
    return rows, keep


def main(args):
    directory = args.dir
    out_dir = args.out or directory
    os.makedirs(out_dir, exist_ok=True)

    units = discover_units(directory)
    if not units:
        sys.exit("No gates_*.npz found in {}".format(directory))
    print("Found {} unit(s): {}".format(len(units), ", ".join(sorted(units))))

    all_rows = []
    paired_store = {}  # (condition, signal) -> list of (clean, cond) arrays
    for unit in sorted(units):
        conds = units[unit]
        if "clean" not in conds:
            print("  [skip] {}: no clean export".format(unit))
            continue
        clean = load_npz(conds["clean"])
        for cond_name in CONDITIONS:
            if cond_name not in conds:
                continue
            cond_data = load_npz(conds[cond_name])
            rows, keep = compare_unit(clean, cond_data, cond_name)
            for r in rows:
                r["unit"] = unit
                all_rows.append(r)
                key = (cond_name, r["signal"])
                a = np.asarray(clean[r["signal"]], dtype=np.float64)[keep]
                b = np.asarray(cond_data[r["signal"]], dtype=np.float64)[keep]
                ok = np.isfinite(a) & np.isfinite(b)
                paired_store.setdefault(key, []).append((a[ok], b[ok]))
            print("  {} / {}: {}".format(
                unit, cond_name,
                ", ".join("{} AUROC={:.3f} dz={:.2f}".format(
                    r["signal"], r["auroc"], r["dz"]) for r in rows)
            ))

    # Pooled rows across units (pairs are within-unit; pooling concatenates them).
    summary_rows = []
    for (cond_name, sig), pairs in sorted(paired_store.items()):
        a = np.concatenate([p[0] for p in pairs])
        b = np.concatenate([p[1] for p in pairs])
        summary_rows.append({
            "unit": "POOLED",
            "condition": cond_name,
            "signal": sig,
            "n": int(len(a)),
            "mean_clean": round(float(a.mean()), 5),
            "mean_cond": round(float(b.mean()), 5),
            "delta": round(float(b.mean() - a.mean()), 5),
            "dz": round(cohens_dz(a, b), 4),
            "auroc": round(auroc_mannwhitney(a, b), 4),
        })

    csv_path = os.path.join(out_dir, "similarity_separability.csv")
    fields = ["unit", "condition", "signal", "n", "mean_clean", "mean_cond",
              "delta", "dz", "auroc"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows + summary_rows:
            w.writerow(r)
    print("\nSaved {}".format(csv_path))

    # Console verdict table (pooled).
    print("\n=== POOLED separability (AUROC: 0.5 = chance, >= 0.7 = separable) ===")
    print("{:<16} {:<10} {:>8} {:>8} {:>8}".format(
        "condition", "signal", "AUROC", "dz", "delta"))
    for r in summary_rows:
        print("{:<16} {:<10} {:>8.3f} {:>8.2f} {:>8.4f}".format(
            r["condition"], r["signal"], r["auroc"], r["dz"], r["delta"]))

    conflict_a = [r for r in summary_rows
                  if r["condition"] == "conflict_a100" and r["signal"] == "sim_ta"]
    if conflict_a:
        v = conflict_a[0]["auroc"]
        print("\nGO/NO-GO (conflict_a100, sim_ta): AUROC = {:.3f}".format(v))
        if v >= 0.7:
            print("  -> signal IS separable: bottleneck is the injection; "
                  "a mechanism redesign is justified.")
        elif v <= 0.55:
            print("  -> signal NOT separable: no injection redesign can rescue "
                  "the conflict-suppression claim; finalize the honest route.")
        else:
            print("  -> borderline: inspect distributions before deciding.")

    if args.plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("\n[warn] matplotlib not available; skipping plots")
            return
        for (cond_name, sig), pairs in sorted(paired_store.items()):
            a = np.concatenate([p[0] for p in pairs])
            b = np.concatenate([p[1] for p in pairs])
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 50)
            axes[0].hist(a, bins=bins, alpha=0.55, label="clean (matched)")
            axes[0].hist(b, bins=bins, alpha=0.55, label=cond_name)
            axes[0].set_title("{} / {} distributions".format(cond_name, sig))
            axes[0].legend()
            axes[1].hist(a - b, bins=50, color="gray")
            axes[1].axvline(0, color="r", ls="--")
            axes[1].set_title("paired difference (clean - cond)")
            fig.tight_layout()
            fig.savefig(os.path.join(
                out_dir, "sep_{}_{}.png".format(cond_name, sig)), dpi=200)
            plt.close(fig)
        print("Saved distribution plots to {}".format(out_dir))


def arg_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True,
                   help="Directory with gates_*.npz from eval_robustness.py")
    p.add_argument("--out", default=None, help="Output dir (default: --dir)")
    p.add_argument("--plots", action="store_true",
                   help="Also save histogram PNGs (needs matplotlib)")
    return p.parse_args()


if __name__ == "__main__":
    main(arg_parser())
