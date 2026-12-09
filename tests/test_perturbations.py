"""Unit tests for ``utils/perturbations.py`` (NumPy only).

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import perturbations as P  # noqa: E402


def speech_like(n=16000, seed=0):
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(n)).astype(np.float32)


class NoiseTests(unittest.TestCase):
    def test_requested_snr_is_achieved(self):
        x = speech_like()
        for snr in (20.0, 10.0, 5.0, 0.0):
            noisy = P.add_white_noise(x, snr, rng=np.random.default_rng(1))
            self.assertAlmostEqual(P.snr_db(x, noisy), snr, delta=0.5)

    def test_padding_stays_zero(self):
        x = speech_like(1000)
        padded = np.concatenate([x, np.zeros(400, dtype=np.float32)])
        noisy = P.add_white_noise(padded, 0.0, rng=np.random.default_rng(2))
        self.assertTrue(np.all(noisy[-400:] == 0.0), "padding must not be noised")

    def test_deterministic_given_seed(self):
        x = speech_like()
        a = P.add_white_noise(x, 5.0, rng=np.random.default_rng(7))
        b = P.add_white_noise(x, 5.0, rng=np.random.default_rng(7))
        c = P.add_white_noise(x, 5.0, rng=np.random.default_rng(8))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_silent_input_is_untouched(self):
        silent = np.zeros(500, dtype=np.float32)
        out = P.add_white_noise(silent, 0.0)
        self.assertTrue(np.all(out == 0.0))


class TextTests(unittest.TestCase):
    TEXT = "I do not know what to say about that"

    def test_drop_prob_zero_keeps_text(self):
        self.assertEqual(P.drop_words(self.TEXT, 0.0), self.TEXT)

    def test_drop_prob_one_keeps_single_word(self):
        out = P.drop_words(self.TEXT, 1.0, rng=np.random.default_rng(0))
        self.assertEqual(len(out.split()), 1)

    def test_drop_fraction_is_approximately_respected(self):
        out = P.drop_words(self.TEXT, 0.5, rng=np.random.default_rng(3))
        kept = len(out.split())
        self.assertGreater(kept, 0)
        self.assertLess(kept, len(self.TEXT.split()))

    def test_deterministic_given_seed(self):
        a = P.drop_words(self.TEXT, 0.5, rng=np.random.default_rng(5))
        b = P.drop_words(self.TEXT, 0.5, rng=np.random.default_rng(5))
        self.assertEqual(a, b)

    def test_remove_text(self):
        self.assertEqual(P.remove_text(self.TEXT), "")


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.labels = [0, 0, 1, 1, 2, 2, 3, 3]
        self.samples = [
            ("audio{}.wav".format(i), "text{}".format(i), lab)
            for i, lab in enumerate(self.labels)
        ]
        self.groups = ["S1", "S1", "S1", "S2", "S2", "S2", "S3", "S3"]

    def test_donors_have_different_labels(self):
        donors = P.build_conflict_pairs(self.labels, 1.0, np.random.default_rng(0))
        self.assertTrue(np.all(donors >= 0))
        for i, j in enumerate(donors):
            self.assertNotEqual(self.labels[i], self.labels[j], "donor must differ in label")
            self.assertNotEqual(i, int(j), "self-pairing is not a conflict")

    def test_prevalence_matches_rate(self):
        for rate in (0.0, 0.25, 0.5, 1.0):
            donors = P.build_conflict_pairs(
                self.labels, rate, np.random.default_rng(1)
            )
            self.assertAlmostEqual(P.conflict_prevalence(donors), rate, places=6)

    def test_same_group_preferred(self):
        donors = P.build_conflict_pairs(
            self.labels, 1.0, np.random.default_rng(2), groups=self.groups
        )
        # Every speaker in the toy set carries a single label, so a same-speaker
        # donor cannot differ in label; the fallback must still be a conflict.
        for i, j in enumerate(donors):
            self.assertNotEqual(self.labels[i], self.labels[j])

    def test_single_class_split_has_no_conflict(self):
        donors = P.build_conflict_pairs([0, 0, 0, 0], 1.0, np.random.default_rng(0))
        self.assertTrue(np.all(donors == -1))
        self.assertEqual(P.conflict_prevalence(donors), 0.0)

    def test_apply_conflict_audio_keeps_text_and_label(self):
        donors = P.build_conflict_pairs(self.labels, 1.0, np.random.default_rng(4))
        swapped = P.apply_conflict(self.samples, donors, modality="audio")
        self.assertEqual(len(swapped), len(self.samples))
        for i, j in enumerate(donors):
            self.assertEqual(swapped[i][0], self.samples[int(j)][0])
            self.assertEqual(swapped[i][1], self.samples[i][1])
            self.assertEqual(swapped[i][2], self.samples[i][2])

    def test_apply_conflict_text_swaps_transcript(self):
        donors = P.build_conflict_pairs(self.labels, 1.0, np.random.default_rng(5))
        swapped = P.apply_conflict(self.samples, donors, modality="text")
        for i, j in enumerate(donors):
            self.assertEqual(swapped[i][1], self.samples[int(j)][1])
            self.assertEqual(swapped[i][0], self.samples[i][0])

    def test_invalid_modality_raises(self):
        with self.assertRaises(ValueError):
            P.apply_conflict(self.samples, np.full(len(self.samples), -1), "video")


if __name__ == "__main__":
    unittest.main()
