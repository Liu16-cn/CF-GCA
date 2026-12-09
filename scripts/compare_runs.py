"""Paired comparison of two runs (two configs, two seeds sets, ...).

Reads the per-run result CSVs written by ``train.py`` (``results_per_fold.csv``
for K-fold runs, ``results_per_seed.csv`` for multi-seed runs), aligns the two
runs on their common units (fold / seed ids) and reports:

* mean ± std and a bootstrap CI of the mean for each run,
* the paired difference with a two-sided paired t-test, Wilcoxon signed-rank
  test and Cohen's ``dz``.

This is the "appropriate statistical comparison" the editor asked for: the unit
of analysis is the fold (session-disjoint protocol) or the training seed,
never the individual utterance, so the test reflects run-to-run variability.

Usage (from ``scripts/``)::

    python compare_runs.py \
        --a working/checkpoints/IEMOCAP/CF-GCA_IEMOCAP_SD5/<runA> \
        --b working/checkpoints/IEMOCAP/CF-GCA_IEMOCAP_SD5_noCF/<runB> \
        --metric UW_ACC --out working/compare_sd_full_vs_noCF.csv
"""

import argparse
import csv
import logging
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402

from utils import stats as stat_utils  # noqa: E402

CANDIDATES = (("results_per_fold.csv", "run"), ("results_per_seed.csv", "seed"))


def load_units(run_dir, split="test.pkl", metric="UW_ACC"):
    """Return ``{fold: value}`` and the unit column name.

    Comparisons are made at the **fold** level: the value of a fold is the mean
    over its training seeds. That makes the fold the independent unit (which is
    what the session-disjoint protocol requires) and keeps runs comparable when
    one of them has more seeds than the other -- ``fold3`` and ``fold3_seed0``
    both map to ``fold3``.
    """
    column = "{}/{}".format(split, metric)
    for fname, unit_name in CANDIDATES:
        path = os.path.join(run_dir, fname)
        if not os.path.exists(path):
            continue
        buckets = {}
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if column not in (reader.fieldnames or []):
                raise KeyError(
                    "{} has no column {!r} (available: {})".format(
                        path, column, reader.fieldnames
                    )
                )
            for row in reader:
                value = row.get(column)
                if value in (None, ""):
                    continue
                fold = row[unit_name].split("_seed")[0]
                buckets.setdefault(fold, []).append(float(value))
        if buckets:
            return {fold: float(np.mean(v)) for fold, v in buckets.items()}, "fold"
    raise FileNotFoundError(
        "No results_per_fold.csv / results_per_seed.csv with column {!r} in {}".format(
            column, run_dir
        )
    )


def compare(run_a, run_b, split, metric):
    """Align two runs and compute the paired statistics."""
    units_a, unit_name = load_units(run_a, split, metric)
    units_b, _ = load_units(run_b, split, metric)
    common = sorted(set(units_a) & set(units_b))
    if len(common) < 2:
        raise ValueError(
            "Only {} common units between the two runs; need at least 2.".format(len(common))
        )
    a = np.array([units_a[u] for u in common])
    b = np.array([units_b[u] for u in common])
    t = stat_utils.paired_t_test(a, b)
    w = stat_utils.wilcoxon(a, b)
    ci_a = stat_utils.bootstrap_ci(a)
    ci_b = stat_utils.bootstrap_ci(b)
    ci_d = stat_utils.bootstrap_ci(a - b)
    return {
        "unit": unit_name,
        "n_units": len(common),
        "units": common,
        "a": stat_utils.describe(a),
        "b": stat_utils.describe(b),
        "ci_a": ci_a,
        "ci_b": ci_b,
        "diff": t,
        "diff_ci": ci_d,
        "wilcoxon": w,
    }


def format_report(res, name_a="A", name_b="B", metric="UW_ACC"):
    a, b, d = res["a"], res["b"], res["diff"]
    lines = [
        "metric: {} | unit: {} | n = {}".format(metric, res["unit"], res["n_units"]),
        "",
        "{:<12}{:>10}{:>10}{:>22}{:>22}".format("run", "mean", "std", "95% CI of mean", "paired t / p"),
        "{:<12}{:>10.2f}{:>10.2f}{:>22}{:>22}".format(
            name_a, a["mean"], a["std"], "[{:.2f}, {:.2f}]".format(res["ci_a"]["lo"], res["ci_a"]["hi"]),
            "",
        ),
        "{:<12}{:>10.2f}{:>10.2f}{:>22}{:>22}".format(
            name_b, b["mean"], b["std"], "[{:.2f}, {:.2f}]".format(res["ci_b"]["lo"], res["ci_b"]["hi"]),
            "",
        ),
        "",
        "difference ({} - {}): {:+.2f}  [95% CI {:+.2f}, {:+.2f}]".format(
            name_a, name_b, d["mean_diff"], res["diff_ci"]["lo"], res["diff_ci"]["hi"]
        ),
        "  t = {:.3f}, p = {:.4f}, dz = {:.3f}, n = {}".format(
            d["t"], d["p"], d["dz"], d["n"]
        ),
        "  Wilcoxon: stat = {:.1f}, p = {:.4f}".format(
            res["wilcoxon"]["stat"], res["wilcoxon"]["p"]
        ),
    ]
    return "\n".join(lines)


def main(args):
    res = compare(args.a, args.b, args.split, args.metric)
    report = format_report(res, name_a=args.name_a, name_b=args.name_b, metric=args.metric)
    logging.info("\n" + report)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["comparison", "metric", "unit", "n_units", "mean_a", "std_a",
                             "ci_a_lo", "ci_a_hi", "mean_b", "std_b", "ci_b_lo", "ci_b_hi",
                             "diff", "diff_ci_lo", "diff_ci_hi", "t", "p", "dz",
                             "wilcoxon_stat", "wilcoxon_p"])
            writer.writerow([
                "{} vs {}".format(args.name_a, args.name_b), args.metric, res["unit"],
                res["n_units"], res["a"]["mean"], res["a"]["std"],
                res["ci_a"]["lo"], res["ci_a"]["hi"], res["b"]["mean"], res["b"]["std"],
                res["ci_b"]["lo"], res["ci_b"]["hi"], res["diff"]["mean_diff"],
                res["diff_ci"]["lo"], res["diff_ci"]["hi"], res["diff"]["t"],
                res["diff"]["p"], res["diff"]["dz"],
                res["wilcoxon"]["stat"], res["wilcoxon"]["p"],
            ])
        logging.info("Saved comparison to %s", args.out)

    if args.show_units:
        logging.info("units: %s", ", ".join(res["units"]))


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="Run directory A (e.g. full model).")
    parser.add_argument("--b", required=True, help="Run directory B (e.g. ablation).")
    parser.add_argument("--split", default="test.pkl")
    parser.add_argument("--metric", default="UW_ACC")
    parser.add_argument("--name_a", default="A")
    parser.add_argument("--name_b", default="B")
    parser.add_argument("--out", default=None)
    parser.add_argument("--show_units", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main(arg_parser())
