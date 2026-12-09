"""Unit tests for the metric definitions in ``utils/metrics.py``.

Run from the repository root::

    python -m unittest discover -s tests -v

Only NumPy is required.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import metrics  # noqa: E402


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        # 5 samples, 2 classes, 3 mistakes-free / 2 mistakes.
        self.y_true = [0, 0, 1, 1, 1]
        self.y_pred = [0, 1, 1, 1, 0]

    def test_overall_accuracy(self):
        self.assertAlmostEqual(metrics.accuracy(self.y_true, self.y_pred), 3 / 5)

    def test_uar_is_mean_recall(self):
        # recall(0) = 1/2, recall(1) = 2/3
        expected = (0.5 + 2 / 3) / 2
        self.assertAlmostEqual(
            metrics.unweighted_accuracy(self.y_true, self.y_pred), expected
        )

    def test_weighted_accuracy_equals_accuracy(self):
        """Regression test: W-ACC used to be computed as balanced accuracy.

        Every historical CSV therefore had ``W_ACC == UW_ACC``. By definition
        the support-weighted average recall *is* the overall accuracy, so the
        two columns must now coincide with ``ACC`` and differ from ``UW_ACC``
        on an imbalanced/unequal-recall split.
        """
        uw, acc, w = metrics.calculate_accuracy(self.y_true, self.y_pred)
        self.assertAlmostEqual(w, acc)
        self.assertNotAlmostEqual(w, uw, places=3)

    def test_balanced_accuracy_matches_sklearn_semantics(self):
        # Class 1 is never predicted: recall(0)=1, recall(1)=0 -> UAR = 0.5,
        # while the overall accuracy is 1/4. This is the difference the paper
        # needs to report correctly (UW-ACC vs ACC).
        uw, acc, _ = metrics.calculate_accuracy([0, 1, 1, 1], [0, 0, 0, 0])
        self.assertAlmostEqual(uw, 0.5)
        self.assertAlmostEqual(acc, 0.25)


class F1Tests(unittest.TestCase):
    def test_per_class_and_averages(self):
        y_true = [0, 0, 1, 1, 1]
        y_pred = [0, 1, 1, 1, 0]
        macro, weighted, per_class = metrics.calculate_f1_score(y_true, y_pred)

        # class 0: tp=1, fp=1, fn=1 -> F1=0.5 ; class 1: tp=2, fp=1, fn=1 -> F1=2/3
        self.assertAlmostEqual(per_class[0], 0.5)
        self.assertAlmostEqual(per_class[1], 2 / 3)
        self.assertAlmostEqual(macro, (0.5 + 2 / 3) / 2)
        # supports are 2 and 3 -> (2*0.5 + 3*(2/3)) / 5
        self.assertAlmostEqual(weighted, (1.0 + 2.0) / 5)

    def test_explicit_labels_keep_array_aligned(self):
        _, _, per_class = metrics.calculate_f1_score([0, 0], [0, 0], labels=[0, 1])
        self.assertEqual(len(per_class), 2)
        self.assertAlmostEqual(per_class[0], 1.0)
        self.assertAlmostEqual(per_class[1], 0.0)

    def test_weighted_f1_uses_support(self):
        # Perfect predictions -> every average is 1.
        macro, weighted, per_class = metrics.calculate_f1_score([0, 0, 1], [0, 0, 1])
        self.assertAlmostEqual(macro, 1.0)
        self.assertAlmostEqual(weighted, 1.0)
        self.assertTrue(all(abs(v - 1.0) < 1e-12 for v in per_class))


class ValidationTests(unittest.TestCase):
    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            metrics.calculate_accuracy([0, 1], [0])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            metrics.calculate_accuracy([], [])


if __name__ == "__main__":
    unittest.main()
