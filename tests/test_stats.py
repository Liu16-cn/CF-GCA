"""Unit tests for ``utils/stats.py`` (NumPy only; SciPy optional).

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import stats  # noqa: E402


class PairedTestTests(unittest.TestCase):
    def test_identical_samples_give_zero_effect(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        res = stats.paired_t_test(a, a)
        self.assertEqual(res["mean_diff"], 0.0)
        self.assertEqual(res["std_diff"], 0.0)
        self.assertEqual(res["p"], 1.0)

    def test_constant_shift_detected(self):
        b = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        a = b + 1.0
        res = stats.paired_t_test(a, b)
        self.assertAlmostEqual(res["mean_diff"], 1.0)
        self.assertEqual(res["n"], 5)
        # A perfectly constant shift has zero sampling variance: it is exact,
        # so the helper reports t = +inf and p = 0 rather than NaN.
        self.assertEqual(res["t"], float("inf"))
        self.assertEqual(res["p"], 0.0)

    def test_noise_around_zero_is_not_significant(self):
        rng = np.random.default_rng(0)
        b = rng.normal(0.0, 1.0, size=200)
        a = b + rng.normal(0.0, 0.05, size=200)
        res = stats.paired_t_test(a, b)
        self.assertLess(abs(res["mean_diff"]), 0.05)
        if not np.isnan(res["p"]):
            self.assertGreater(res["p"], 0.05)

    def test_known_effect_is_significant(self):
        rng = np.random.default_rng(1)
        b = rng.normal(0.0, 1.0, size=50)
        a = b + 0.6
        res = stats.paired_t_test(a, b)
        self.assertGreater(res["dz"], 0.5)
        if not np.isnan(res["p"]):
            self.assertLess(res["p"], 0.01)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            stats.paired_t_test([1.0, 2.0], [1.0])

    def test_nan_rows_are_dropped(self):
        a = np.array([1.0, np.nan, 3.0])
        b = np.array([0.0, 1.0, 2.0])
        res = stats.paired_t_test(a, b)
        self.assertEqual(res["n"], 2)


class BootstrapTests(unittest.TestCase):
    def test_ci_brackets_the_mean(self):
        rng = np.random.default_rng(2)
        x = rng.normal(70.0, 5.0, size=100)
        res = stats.bootstrap_ci(x, n_boot=2000, seed=0)
        self.assertLess(res["lo"], res["mean"])
        self.assertGreater(res["hi"], res["mean"])
        self.assertAlmostEqual(res["mean"], float(np.mean(x)))

    def test_deterministic(self):
        x = np.arange(20, dtype=float)
        a = stats.bootstrap_ci(x, n_boot=500, seed=3)
        b = stats.bootstrap_ci(x, n_boot=500, seed=3)
        self.assertEqual(a, b)

    def test_empty(self):
        res = stats.bootstrap_ci([])
        self.assertTrue(np.isnan(res["mean"]))


class DescribeTests(unittest.TestCase):
    def test_basic(self):
        res = stats.describe([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(res["mean"], 2.5)
        self.assertAlmostEqual(res["std"], np.std([1, 2, 3, 4], ddof=1))
        self.assertEqual(res["n"], 4)

    def test_single_value_has_zero_std(self):
        res = stats.describe([5.0])
        self.assertEqual(res["std"], 0.0)


class WilcoxonTests(unittest.TestCase):
    def test_runs_and_reports_n(self):
        rng = np.random.default_rng(4)
        b = rng.normal(0.0, 1.0, 30)
        a = b + 0.5
        res = stats.wilcoxon(a, b)
        self.assertEqual(res["n"], 30)
        self.assertTrue(np.isfinite(res["p"]) or np.isnan(res["p"]))


if __name__ == "__main__":
    unittest.main()
