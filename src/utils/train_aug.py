"""Training-time modality-degradation augmentation (Route A).

Motivation (see EXPERIMENT_LOG.md 4.4): the soft-aligned similarity signal
*can* detect audio corruption (AUROC 0.72-0.81) and text degradation, but the
gate never learned to use it because training only ever showed clean, aligned
pairs -- the similarity had almost no variance, so the feedback strength beta
had no gradient reason to move (it stayed at its init in all 15 folds).

This module exposes the *same* perturbation families used by the robustness
harness (``utils/perturbations.py``) as stochastic training-time augmentation:

* with probability ``p_noise``: additive white noise at SNR ~ U(snr_range),
* with probability ``p_drop``: each transcript word deleted with rate ~ U(drop_range),
* with probability ``p_missing``: the transcript is removed entirely,
* with probability ``p_conflict``: one modality is replaced by a
  different-emotion donor's (same speaker preferred). Default 0: the AUROC
  diagnostic showed the similarity signal cannot detect semantic conflict,
  so conflict augmentation is optional and off by default.

Decisions are drawn per sample, per epoch pass, from a seeded NumPy generator
(one independent stream per DataLoader worker), so runs are reproducible for a
fixed ``num_workers``. Labels are never changed: the target emotion stays the
label of the original utterance.

Integration: ``BaseDataset(..., augmenter=TrainAugmenter(...))``; the helper
``build_train_augmenter(cfg, data_list, seed)`` reads ``cfg.train_aug_*`` and
returns ``None`` when ``cfg.train_aug_enabled`` is falsy. Only the *training*
dataset is ever augmented -- validation / test loaders stay clean.

NumPy-only (no torch), unit-tested in ``tests/test_train_aug.py``.
"""

import logging
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from utils import perturbations as perturb


class TrainAugmenter:
    """Per-sample stochastic degradation of (audio_path, text) pairs.

    Args:
        data_list: The training samples ``[(audio_path, text, label), ...]``;
            used to draw different-emotion conflict donors.
        seed: Base seed of the augmentation stream.
        p_noise / snr_range: Probability and SNR range (dB) of audio noise.
        p_drop / drop_range: Probability and word-drop-rate range of partial text.
        p_missing: Probability of removing the transcript entirely.
        p_conflict: Probability of swapping one modality with a different-emotion
            donor (0 disables conflict augmentation).
        conflict_audio_prob: When a conflict happens, probability it swaps the
            audio (vs the transcript).
        groups: Optional speaker/session id per sample; donors are drawn from
            the same group whenever possible.
    """

    def __init__(
        self,
        data_list: Sequence[tuple],
        seed: int = 0,
        p_noise: float = 0.35,
        snr_range: Tuple[float, float] = (0.0, 20.0),
        p_drop: float = 0.25,
        drop_range: Tuple[float, float] = (0.2, 0.8),
        p_missing: float = 0.05,
        p_conflict: float = 0.0,
        conflict_audio_prob: float = 0.5,
        groups: Optional[Sequence] = None,
    ):
        for name, p in (("p_noise", p_noise), ("p_drop", p_drop),
                        ("p_missing", p_missing), ("p_conflict", p_conflict)):
            if not 0.0 <= p <= 1.0:
                raise ValueError("{} must be in [0, 1], got {}".format(name, p))
        self.data_list = data_list
        self.labels = np.asarray([s[2] for s in data_list])
        self.groups = np.asarray(groups) if groups is not None else None
        self.seed = int(seed)
        self.p_noise = float(p_noise)
        self.snr_range = (float(snr_range[0]), float(snr_range[1]))
        self.p_drop = float(p_drop)
        self.drop_range = (float(drop_range[0]), float(drop_range[1]))
        self.p_missing = float(p_missing)
        self.p_conflict = float(p_conflict)
        self.conflict_audio_prob = float(conflict_audio_prob)

        # Donor index structures: label -> indices, (group, label) -> indices.
        self._label_indices = {}
        for i, lab in enumerate(self.labels):
            self._label_indices.setdefault(int(lab), []).append(i)
        self._label_indices = {k: np.asarray(v) for k, v in self._label_indices.items()}
        self._group_label_indices = {}
        if self.groups is not None:
            for i, lab in enumerate(self.labels):
                key = (self.groups[i], int(lab))
                self._group_label_indices.setdefault(key, []).append(i)
            self._group_label_indices = {
                k: np.asarray(v) for k, v in self._group_label_indices.items()
            }

        self._rng = None
        self._worker_id = None

    # ------------------------------------------------------------------
    def _get_rng(self, worker_id: int) -> np.random.Generator:
        """One independent, reproducible stream per DataLoader worker."""
        if self._rng is None or self._worker_id != worker_id:
            self._rng = np.random.default_rng(self.seed + 1000 * int(worker_id))
            self._worker_id = worker_id
        return self._rng

    def _pick_donor(self, index: int, rng: np.random.Generator) -> int:
        """Index of a different-emotion donor (same group preferred), or -1."""
        lab = int(self.labels[index])
        other_labels = [l for l in self._label_indices if l != lab]
        if not other_labels:
            return -1
        donor_label = other_labels[int(rng.integers(len(other_labels)))]
        candidates = self._label_indices[donor_label]
        if self.groups is not None:
            same = self._group_label_indices.get((self.groups[index], donor_label))
            if same is not None and len(same) > 0:
                candidates = same
        return int(candidates[int(rng.integers(len(candidates)))])

    # ------------------------------------------------------------------
    def perturb(
        self,
        index: int,
        audio_path: str,
        text: str,
        label: int,
        worker_id: int = 0,
    ) -> Tuple[str, str, Optional[Callable], Optional[Callable]]:
        """Return ``(audio_path, text, audio_transform, text_transform)``.

        The paths/text may be swapped with a donor's (conflict); the returned
        transforms apply noise / word-drop to the loaded waveform / transcript.
        Either transform can be ``None`` (leave that modality untouched).
        """
        rng = self._get_rng(worker_id)
        audio_tf = None
        text_tf = None

        # 1) Cross-modal conflict: swap one modality with a donor's.
        if self.p_conflict > 0 and rng.random() < self.p_conflict:
            donor = self._pick_donor(index, rng)
            if donor >= 0:
                if rng.random() < self.conflict_audio_prob:
                    audio_path = self.data_list[donor][0]
                else:
                    text = self.data_list[donor][1]

        # 2) Audio corruption.
        if self.p_noise > 0 and rng.random() < self.p_noise:
            snr = float(rng.uniform(*self.snr_range))

            def audio_tf(wave):
                is_tensor = hasattr(wave, "numpy")
                arr = wave.numpy() if is_tensor else np.asarray(wave)
                out = perturb.add_white_noise(arr, snr, rng)
                if is_tensor:
                    import torch

                    return torch.from_numpy(out)
                return out

        # 3) Incomplete / missing text (mutually exclusive per sample).
        if self.p_missing > 0 and rng.random() < self.p_missing:
            text_tf = perturb.remove_text
        elif self.p_drop > 0 and rng.random() < self.p_drop:
            rate = float(rng.uniform(*self.drop_range))

            def text_tf(t):
                return perturb.drop_words(t, rate, rng)

        return audio_path, text, audio_tf, text_tf


def _to_float_pair(value, default):
    """Coerce a 2-number range to ``(float, float)``.

    ``Config.load`` serializes tuples as strings (``"(0.0, 20.0)"``) and does
    not decode them back, so this accepts either a real tuple/list or a string
    such as ``"(0.0, 20.0)"`` / ``"0.0,20.0"``. Falls back to ``default`` on
    anything unparseable.
    """
    if value is None:
        return (float(default[0]), float(default[1]))
    if isinstance(value, str):
        s = value.strip().strip("()[]{}")
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 2:
            try:
                return (float(parts[0]), float(parts[1]))
            except ValueError:
                pass
        return (float(default[0]), float(default[1]))
    try:
        return (float(value[0]), float(value[1]))
    except (TypeError, IndexError, ValueError):
        return (float(default[0]), float(default[1]))


def build_train_augmenter(cfg, data_list: Sequence[tuple], seed: int = 0):
    """Build a :class:`TrainAugmenter` from ``cfg.train_aug_*`` (or ``None``).

    Reads:
        train_aug_enabled (default False)
        train_aug_p_noise / train_aug_snr_range
        train_aug_p_drop / train_aug_drop_range
        train_aug_p_missing
        train_aug_p_conflict / train_aug_conflict_audio_prob

    Donor preference uses speaker-level grouping when the dataset defines one.
    """
    if not getattr(cfg, "train_aug_enabled", False):
        return None

    groups = None
    try:
        from utils.grouping import resolve_group_extractor

        _name, extractor = resolve_group_extractor(cfg.data_name, "speaker")
        if extractor is not None:
            groups = [extractor(s[0]) for s in data_list]
    except (ValueError, KeyError):
        groups = None  # unknown dataset / path convention: no group preference

    augmenter = TrainAugmenter(
        data_list,
        seed=seed,
        p_noise=getattr(cfg, "train_aug_p_noise", 0.35),
        snr_range=_to_float_pair(getattr(cfg, "train_aug_snr_range", (0.0, 20.0)), (0.0, 20.0)),
        p_drop=getattr(cfg, "train_aug_p_drop", 0.25),
        drop_range=_to_float_pair(getattr(cfg, "train_aug_drop_range", (0.2, 0.8)), (0.2, 0.8)),
        p_missing=getattr(cfg, "train_aug_p_missing", 0.05),
        p_conflict=getattr(cfg, "train_aug_p_conflict", 0.0),
        conflict_audio_prob=getattr(cfg, "train_aug_conflict_audio_prob", 0.5),
        groups=groups,
    )
    logging.info(
        "Training-time augmentation ENABLED (seed=%d): p_noise=%.2f SNR~U%s, "
        "p_drop=%.2f rate~U%s, p_missing=%.2f, p_conflict=%.2f",
        seed, augmenter.p_noise, augmenter.snr_range,
        augmenter.p_drop, augmenter.drop_range,
        augmenter.p_missing, augmenter.p_conflict,
    )
    return augmenter
