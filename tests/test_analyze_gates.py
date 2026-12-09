"""Regression tests for ``scripts/analyze_gates.py``.

The important case is cross-validation: folds have **different numbers of
held-out utterances**, so per-sample arrays cannot be stacked across units. The
statistics must be computed on per-unit means instead (unit = fold or seed).

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import analyze_gates as AG  # noqa: E402


def _write_npz(directory, cond, unit, n, gate_text, gate_audio, conflict_frac=0.0,
               unit_key="fold"):
    conflict = np.zeros(n, dtype=bool)
    if conflict_frac > 0:
        conflict[: int(round(conflict_frac * n))] = True
    payload = dict(
        condition=np.array(cond),
        seed=np.array(unit),
        label=np.zeros(n, dtype=np.int64),
        pred=np.zeros(n, dtype=np.int64),
        prob=np.ones(n, dtype=np.float32),
        gate_text=np.full(n, gate_text, dtype=np.float32),
        gate_audio=np.full(n, gate_audio, dtype=np.float32),
        gate_text_low=np.zeros(n, dtype=np.float32),
        gate_audio_low=np.zeros(n, dtype=np.float32),
        sim_ta=np.full(n, 0.2, dtype=np.float32),
        sim_at=np.full(n, 0.2, dtype=np.float32),
        conflict=conflict,
    )
    if unit_key == "fold":
        payload["fold"] = np.array(unit)
    name = "gates_fold{}_{}.npz".format(unit, cond) if unit_key == "fold" else \
        "gates_seed{}_{}.npz".format(unit, cond)
    np.savez(os.path.join(directory, name), **payload)


class CrossValidationTests(unittest.TestCase):
    """Folds of different sizes (the case that used to crash with ValueError)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        sizes = [1151, 1085, 1023, 1031, 1241]
        for unit, n in enumerate(sizes):
            _write_npz(self.tmp, "clean", unit, n, 0.84, 0.78)
            _write_npz(self.tmp, "audio_snr0", unit, n, 0.80, 0.79)
            _write_npz(self.tmp, "conflict_a100", unit, n, 0.83, 0.78, conflict_frac=1.0)
            _write_npz(self.tmp, "conflict_a030", unit, n, 0.84, 0.78, conflict_frac=0.3)
        self.runs = AG.load_runs(self.tmp)

    def test_units_are_folds(self):
        self.assertEqual(sorted(self.runs["clean"]), [0, 1, 2, 3, 4])

    def test_summary_uses_unit_means(self):
        rows = AG.summarise(self.runs)
        by_cond = {r["condition"]: r for r in rows}
        self.assertEqual(by_cond["clean"]["n_units"], 5)
        self.assertAlmostEqual(by_cond["clean"]["gate_text_mean"], 0.84, places=4)
        # constant within a condition -> zero spread across folds
        self.assertAlmostEqual(by_cond["clean"]["gate_text_std"], 0.0, places=6)

    def test_paired_test_runs_with_unequal_fold_sizes(self):
        tests = AG.comparison_tests(self.runs, baseline="clean")
        self.assertTrue(tests)
        for row in tests:
            self.assertEqual(row["n_units"], 5)
            # pooled per-sample differences: 1151+1085+1023+1031+1241
            self.assertEqual(row["n_samples"], 5531)
        snr = [r for r in tests if r["condition"] == "audio_snr0" and r["gate"] == "gate_text"][0]
        self.assertAlmostEqual(snr["delta_vs_clean"], -0.04, places=4)
        # every utterance of every fold moves in the same direction
        self.assertAlmostEqual(snr["frac_negative"], 1.0, places=6)

    def test_conflict_split_per_unit(self):
        rows = {r["condition"]: r for r in AG.conflict_tests(self.runs)}
        self.assertIn("conflict_a030", rows)
        self.assertEqual(rows["conflict_a030"]["n_units"], 5)

    def test_full_report_without_matplotlib(self):
        # Should not raise even when matplotlib is missing / --no_figures is used.
        AG.main(_Args(self.tmp, no_figures=True))
        for name in ("gate_summary.csv", "gate_tests.csv", "gate_conflict_tests.csv",
                     "gate_correctness.csv", "gate_similarity_correlation.csv"):
            self.assertTrue(os.path.exists(os.path.join(self.tmp, name)), name)


class MultiSeedTests(unittest.TestCase):
    """Seeds share the same samples; the code path must stay backwards compatible."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        for unit in range(3):
            _write_npz(self.tmp, "clean", unit, 100, 0.70, 0.60, unit_key="seed")
            _write_npz(self.tmp, "text_missing", unit, 100, 0.75, 0.58, unit_key="seed")
        self.runs = AG.load_runs(self.tmp)

    def test_units_are_seeds(self):
        self.assertEqual(sorted(self.runs["clean"]), [0, 1, 2])

    def test_comparison(self):
        tests = AG.comparison_tests(self.runs, baseline="clean")
        miss = [r for r in tests if r["condition"] == "text_missing" and r["gate"] == "gate_text"][0]
        self.assertAlmostEqual(miss["delta_vs_clean"], 0.05, places=4)
        self.assertEqual(miss["n_units"], 3)


class _Args:
    def __init__(self, directory, no_figures=True, baseline="clean"):
        self.dir = directory
        self.no_figures = no_figures
        self.baseline = baseline


if __name__ == "__main__":
    unittest.main()
