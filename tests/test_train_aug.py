"""Unit tests for ``utils/train_aug.py`` (NumPy only).

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import perturbations as P  # noqa: E402
from utils.train_aug import TrainAugmenter, build_train_augmenter  # noqa: E402


def make_samples(n=40, n_classes=4, n_groups=4):
    """(audio_path, text, label) tuples with IEMOCAP-style speaker paths."""
    samples = []
    for i in range(n):
        g = i % n_groups
        lab = (i // n_groups) % n_classes  # decorrelated from group
        path = "Session{}/sentences/wav/Ses{:02d}F_impro01/Ses{:02d}F_impro01_F{:03d}.wav".format(
            g + 1, g + 1, g + 1, i
        )
        samples.append((path, "word{} another thing here".format(i), lab))
    return samples


def groups_of(samples):
    from utils.grouping import extract_iemocap_speaker

    return [extract_iemocap_speaker(s[0]) for s in samples]


class IdentityTests(unittest.TestCase):
    def test_zero_probs_leave_everything_untouched(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=0,
                             p_missing=0, p_conflict=0)
        for i, (path, text, lab) in enumerate(samples):
            p, t, atf, ttf = aug.perturb(i, path, text, lab)
            self.assertEqual(p, path)
            self.assertEqual(t, text)
            self.assertIsNone(atf)
            self.assertIsNone(ttf)

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            TrainAugmenter(make_samples(), p_noise=1.5)


class ReproducibilityTests(unittest.TestCase):
    def test_same_seed_same_decisions(self):
        samples = make_samples()
        a = TrainAugmenter(samples, seed=7, p_conflict=0.5, groups=groups_of(samples))
        b = TrainAugmenter(samples, seed=7, p_conflict=0.5, groups=groups_of(samples))
        for i, (path, text, lab) in enumerate(samples):
            self.assertEqual(a.perturb(i, path, text, lab)[:2],
                             b.perturb(i, path, text, lab)[:2])

    def test_different_seed_changes_decisions(self):
        samples = make_samples(200)
        a = TrainAugmenter(samples, seed=1, p_conflict=0.5)
        b = TrainAugmenter(samples, seed=2, p_conflict=0.5)
        diffs = sum(
            a.perturb(i, *samples[i])[:2] != b.perturb(i, *samples[i])[:2]
            for i in range(len(samples))
        )
        self.assertGreater(diffs, 0)

    def test_worker_streams_are_independent(self):
        samples = make_samples(200)
        aug = TrainAugmenter(samples, seed=3, p_conflict=0.5)
        w0 = [aug.perturb(i, *samples[i], worker_id=0)[:2] for i in range(50)]
        w1 = [aug.perturb(i, *samples[i], worker_id=1)[:2] for i in range(50)]
        self.assertNotEqual(w0, w1)


class NoiseTests(unittest.TestCase):
    def test_noise_transform_hits_requested_snr(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=1.0,
                             snr_range=(5.0, 5.0), p_drop=0, p_missing=0)
        x = (0.1 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
        for i in range(5):
            _, _, atf, _ = aug.perturb(i, *samples[i])
            self.assertIsNotNone(atf)
            noisy = atf(x)
            self.assertAlmostEqual(P.snr_db(x, noisy), 5.0, delta=0.5)

    def test_noise_keeps_padding_zero(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=1.0, p_drop=0, p_missing=0)
        x = np.concatenate([
            (0.1 * np.random.default_rng(1).standard_normal(8000)).astype(np.float32),
            np.zeros(2000, dtype=np.float32),
        ])
        _, _, atf, _ = aug.perturb(0, *samples[0])
        noisy = atf(x)
        self.assertTrue(np.all(noisy[-2000:] == 0.0))


class TextTests(unittest.TestCase):
    def test_missing_removes_text(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=0, p_missing=1.0)
        _, _, _, ttf = aug.perturb(0, *samples[0])
        self.assertEqual(ttf("some transcript"), "")

    def test_drop_keeps_at_least_one_word(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=1.0,
                             drop_range=(0.99, 0.99), p_missing=0)
        for i in range(10):
            _, _, _, ttf = aug.perturb(i, *samples[i])
            out = ttf("one two three four five")
            self.assertGreaterEqual(len(out.split()), 1)

    def test_missing_and_drop_mutually_exclusive(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=1.0, p_missing=1.0)
        _, _, _, ttf = aug.perturb(0, *samples[0])
        self.assertEqual(ttf("anything"), "")  # missing wins


class ConflictTests(unittest.TestCase):
    def test_donor_has_different_label(self):
        samples = make_samples()
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=0, p_missing=0,
                             p_conflict=1.0)
        for i, (path, text, lab) in enumerate(samples):
            p, t, _, _ = aug.perturb(i, path, text, lab)
            if p != path:  # audio swapped
                donor = next(j for j, s in enumerate(samples) if s[0] == p)
                self.assertNotEqual(samples[donor][2], lab)
                self.assertEqual(t, text)
            elif t != text:  # text swapped
                donor = next(j for j, s in enumerate(samples) if s[1] == t)
                self.assertNotEqual(samples[donor][2], lab)
                self.assertEqual(p, path)
            else:
                self.fail("p_conflict=1 must swap some modality")

    def test_same_group_donor_preferred(self):
        samples = make_samples()
        groups = groups_of(samples)
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=0, p_missing=0,
                             p_conflict=1.0, groups=groups)
        for i, (path, text, lab) in enumerate(samples):
            p, t, _, _ = aug.perturb(i, path, text, lab)
            swapped = p if p != path else None
            if swapped is not None:
                donor = next(j for j, s in enumerate(samples) if s[0] == swapped)
                self.assertEqual(groups[donor], groups[i])

    def test_single_class_no_conflict_possible(self):
        samples = [(p, t, 0) for p, t, _ in make_samples()]
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=0, p_missing=0,
                             p_conflict=1.0)
        for i, (path, text, lab) in enumerate(samples):
            p, t, _, _ = aug.perturb(i, path, text, lab)
            self.assertEqual((p, t), (path, text))

    def test_conflict_audio_prob_controls_modality(self):
        samples = make_samples(200)
        aug = TrainAugmenter(samples, seed=0, p_noise=0, p_drop=0, p_missing=0,
                             p_conflict=1.0, conflict_audio_prob=1.0)
        for i, (path, text, lab) in enumerate(samples):
            p, t, _, _ = aug.perturb(i, path, text, lab)
            self.assertEqual(t, text)  # audio-only swaps
            self.assertNotEqual(p, path)


class BuilderTests(unittest.TestCase):
    def test_disabled_returns_none(self):
        cfg = SimpleNamespace(train_aug_enabled=False, data_name="IEMOCAP")
        self.assertIsNone(build_train_augmenter(cfg, make_samples()))

    def test_enabled_reads_cfg(self):
        cfg = SimpleNamespace(
            train_aug_enabled=True, data_name="IEMOCAP",
            train_aug_p_noise=0.5, train_aug_snr_range=(3.0, 15.0),
            train_aug_p_drop=0.1, train_aug_drop_range=(0.3, 0.6),
            train_aug_p_missing=0.02, train_aug_p_conflict=0.0,
        )
        aug = build_train_augmenter(cfg, make_samples(), seed=11)
        self.assertIsInstance(aug, TrainAugmenter)
        self.assertEqual(aug.p_noise, 0.5)
        self.assertEqual(aug.snr_range, (3.0, 15.0))
        self.assertEqual(aug.seed, 11)
        self.assertIsNotNone(aug.groups)  # IEMOCAP speaker grouping resolved

    def test_defaults_when_fields_missing(self):
        cfg = SimpleNamespace(train_aug_enabled=True, data_name="IEMOCAP")
        aug = build_train_augmenter(cfg, make_samples())
        self.assertEqual(aug.p_noise, 0.35)
        self.assertEqual(aug.p_conflict, 0.0)

    def test_string_encoded_ranges_from_cfg_load(self):
        # Config.load serializes tuples as strings and does not decode them back.
        cfg = SimpleNamespace(
            train_aug_enabled=True, data_name="IEMOCAP",
            train_aug_p_noise=0.35,
            train_aug_snr_range="(0.0, 20.0)",
            train_aug_p_drop=0.25,
            train_aug_drop_range="(0.2, 0.8)",
            train_aug_p_missing=0.05,
            train_aug_p_conflict=0.0,
        )
        aug = build_train_augmenter(cfg, make_samples(), seed=5)
        self.assertEqual(aug.snr_range, (0.0, 20.0))
        self.assertEqual(aug.drop_range, (0.2, 0.8))

    def test_malformed_range_falls_back_to_default(self):
        cfg = SimpleNamespace(
            train_aug_enabled=True, data_name="IEMOCAP",
            train_aug_snr_range="garbage",
            train_aug_drop_range="(oops)",
        )
        aug = build_train_augmenter(cfg, make_samples())
        self.assertEqual(aug.snr_range, (0.0, 20.0))
        self.assertEqual(aug.drop_range, (0.2, 0.8))


if __name__ == "__main__":
    unittest.main()
