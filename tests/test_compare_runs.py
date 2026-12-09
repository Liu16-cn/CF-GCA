"""Unit tests for ``scripts/compare_runs.py`` (fold-level alignment).

The point of these tests is the migration path: runs produced before the unit
names became seed-explicit store ``fold3`` while newer runs store
``fold3_seed0``; both must align, and a fold with several seeds must be averaged
before the paired test.

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import compare_runs  # noqa: E402


def write_csv(path, rows, columns=("run", "test.pkl/UW_ACC", "test.pkl/ACC")):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class FoldAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dir_a = os.path.join(self.tmp, "a")
        self.dir_b = os.path.join(self.tmp, "b")
        os.makedirs(self.dir_a)
        os.makedirs(self.dir_b)

        # Legacy naming: one row per fold, no seed suffix.
        write_csv(
            os.path.join(self.dir_a, "results_per_fold.csv"),
            [
                {"run": "fold0", "test.pkl/UW_ACC": "70.0", "test.pkl/ACC": "71.0"},
                {"run": "fold1", "test.pkl/UW_ACC": "74.0", "test.pkl/ACC": "73.0"},
            ],
        )
        # New naming with two seeds per fold; fold0 averages to 72.0.
        write_csv(
            os.path.join(self.dir_b, "results_per_fold.csv"),
            [
                {"run": "fold0_seed0", "test.pkl/UW_ACC": "71.0", "test.pkl/ACC": "70.0"},
                {"run": "fold0_seed1", "test.pkl/UW_ACC": "73.0", "test.pkl/ACC": "72.0"},
                {"run": "fold1_seed0", "test.pkl/UW_ACC": "75.0", "test.pkl/ACC": "74.0"},
                {"run": "fold1_seed1", "test.pkl/UW_ACC": "77.0", "test.pkl/ACC": "76.0"},
            ],
        )

    def test_units_align_on_fold(self):
        units_a, _ = compare_runs.load_units(self.dir_a)
        units_b, unit_name = compare_runs.load_units(self.dir_b)
        self.assertEqual(unit_name, "fold")
        self.assertEqual(sorted(units_a), ["fold0", "fold1"])
        self.assertEqual(sorted(units_b), ["fold0", "fold1"])
        self.assertAlmostEqual(units_b["fold0"], 72.0)
        self.assertAlmostEqual(units_b["fold1"], 76.0)

    def test_compare_uses_fold_as_unit(self):
        res = compare_runs.compare(self.dir_a, self.dir_b, "test.pkl", "UW_ACC")
        self.assertEqual(res["n_units"], 2)
        self.assertEqual(res["unit"], "fold")
        # A: (70 + 74) / 2 = 72 ; B: (72 + 76) / 2 = 74
        self.assertAlmostEqual(res["a"]["mean"], 72.0)
        self.assertAlmostEqual(res["b"]["mean"], 74.0)
        self.assertAlmostEqual(res["diff"]["mean_diff"], -2.0)

    def test_missing_column_raises(self):
        with self.assertRaises(KeyError):
            compare_runs.load_units(self.dir_a, metric="MACRO_F1")

    def test_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            compare_runs.load_units(os.path.join(self.tmp, "nope"))


if __name__ == "__main__":
    unittest.main()
