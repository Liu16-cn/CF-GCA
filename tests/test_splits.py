"""Unit tests for the CV split helpers in ``utils/splits.py``.

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import splits  # noqa: E402


class GroupKfoldTests(unittest.TestCase):
    def setUp(self):
        # 10 speakers x 5 utterances, fake paths that carry the speaker id.
        self.groups = np.repeat(["s{}".format(i) for i in range(10)], 5)
        self.paths = [
            "Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F{:03d}.wav".format(i)
            for i in range(len(self.groups))
        ]

    def test_folds_are_disjoint_and_cover_all_samples(self):
        folds = splits.speaker_kfold_indices(self.groups, 5, seed=0)
        self.assertEqual(len(folds), 5)
        all_idx = np.sort(np.concatenate(folds))
        self.assertTrue(np.array_equal(all_idx, np.arange(len(self.groups))))

    def test_no_group_appears_in_two_test_folds(self):
        folds = splits.speaker_kfold_indices(self.groups, 5, seed=3)
        for i in range(len(folds)):
            for j in range(i + 1, len(folds)):
                gi = set(self.groups[folds[i]].tolist())
                gj = set(self.groups[folds[j]].tolist())
                self.assertFalse(gi & gj, "folds {} and {} share groups".format(i, j))

    def test_too_many_folds_raises(self):
        with self.assertRaises(ValueError):
            splits.speaker_kfold_indices(self.groups, 11, seed=0)

    def test_session_grouping_leaves_one_session_out(self):
        sessions = np.repeat(["Ses0{}".format(i) for i in range(1, 6)], 20)
        folds = splits.speaker_kfold_indices(sessions, 5, seed=0)
        self.assertEqual(len(folds), 5)
        for k, fold in enumerate(folds):
            held = set(sessions[fold].tolist())
            self.assertEqual(len(held), 1, "fold {} holds out {}".format(k, held))
        held_out = [list(set(sessions[f].tolist()))[0] for f in folds]
        self.assertEqual(sorted(held_out), ["Ses01", "Ses02", "Ses03", "Ses04", "Ses05"])


class StratifiedTests(unittest.TestCase):
    def setUp(self):
        # Imbalanced binary labels.
        self.labels = [0] * 30 + [1] * 70

    def test_kfold_keeps_class_proportions(self):
        folds = splits.stratified_kfold_indices(self.labels, 5, seed=0)
        self.assertEqual(len(folds), 5)
        for fold in folds:
            frac1 = np.mean(np.asarray(self.labels)[fold])
            self.assertAlmostEqual(frac1, 0.7, delta=0.05)

    def test_train_val_split_keeps_every_class_in_train(self):
        labels = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
        tr, va = splits.stratified_train_val_split(labels, val_ratio=0.1, seed=0)
        self.assertTrue(set(np.asarray(labels)[tr].tolist()) == {0, 1})
        self.assertEqual(len(tr) + len(va), len(labels))
        self.assertTrue(len(va) > 0)


if __name__ == "__main__":
    unittest.main()
