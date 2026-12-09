"""Controlled perturbations used by the robustness / gate-analysis harness.

Three families, matching the reviewers' request for (i) corrupted audio,
(ii) incomplete text and (iii) conflicting cross-modal cues:

* :func:`add_white_noise` -- additive white Gaussian noise at a target SNR.
  Noise is added **only to the voice-active region** (samples that are not
  exactly zero) so the padding mask used by the model stays valid, and the SNR
  is defined with respect to that active region:

      SNR_dB = 10 * log10(mean(x_active^2) / mean(n_active^2))

* :func:`drop_words` / :func:`remove_text` -- delete a fraction of the
  transcript words, or drop the whole transcript (the dataset then substitutes
  the literal token ``NULL``, which is exactly how a missing transcript is
  handled at preprocessing time).

* :func:`build_conflict_pairs` / :func:`apply_conflict` -- pair an utterance
  with the audio (or transcript) of a *different-emotion* utterance, preferably
  from the same speaker/session so the conflict is not confounded with a
  speaker change. The returned donor map makes the prevalence of inconsistent
  samples explicit and reproducible.

Everything here is NumPy-only so it can be unit-tested without torch
(``tests/test_perturbations.py``).
"""

from typing import Optional, Sequence

import numpy as np

#: Samples with |x| below this threshold are considered padding / digital silence.
_SILENCE_EPS = 1e-6


def _rng(seed_or_rng) -> np.random.Generator:
    if isinstance(seed_or_rng, np.random.Generator):
        return seed_or_rng
    return np.random.default_rng(0 if seed_or_rng is None else seed_or_rng)


def active_mask(wave: np.ndarray) -> np.ndarray:
    """Boolean mask of the voice-active (non-padding) samples of a waveform."""
    return np.abs(np.asarray(wave)) > _SILENCE_EPS


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """SNR in dB of ``estimate`` against ``reference`` over the active region."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    mask = active_mask(ref)
    if not np.any(mask):
        return float("inf")
    signal_power = np.mean(ref[mask] ** 2)
    noise_power = np.mean((est[mask] - ref[mask]) ** 2)
    if noise_power <= 0:
        return float("inf")
    return float(10.0 * np.log10(signal_power / noise_power))


def add_white_noise(
    wave: np.ndarray, snr: float, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Add white Gaussian noise at ``snr`` dB to the voice-active region.

    Padding (exact zeros) is left untouched so the model's zero-padding mask
    remains correct. Returns ``float32`` with the input shape.
    """
    x = np.asarray(wave, dtype=np.float64).reshape(-1)
    mask = active_mask(x)
    out = x.copy()
    if not np.any(mask):
        return out.astype(np.float32)

    signal_power = np.mean(x[mask] ** 2)
    noise_std = np.sqrt(signal_power / (10.0 ** (snr / 10.0)))
    noise = _rng(rng).normal(0.0, noise_std, size=x.shape)
    out[mask] = x[mask] + noise[mask]
    return out.astype(np.float32)


def drop_words(
    text: str, drop_prob: float, rng: Optional[np.random.Generator] = None
) -> str:
    """Delete each word of ``text`` independently with probability ``drop_prob``.

    At least one word is kept so the result is a genuine partial transcript
    rather than an empty string; use :func:`remove_text` for the missing case.
    """
    words = str(text).split()
    if not words or drop_prob <= 0:
        return text
    keep = _rng(rng).random(len(words)) >= drop_prob
    if not keep.any():
        keep[_rng(rng).integers(len(words))] = True
    return " ".join(w for w, k in zip(words, keep) if k)


def remove_text(text: str) -> str:
    """Drop the whole transcript (becomes the ``NULL`` token downstream)."""
    return ""


def build_conflict_pairs(
    labels: Sequence[int],
    rate: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    groups: Optional[Sequence] = None,
) -> np.ndarray:
    """Choose donor indices that carry a *different* emotion label.

    Args:
        labels: Emotion label per sample.
        rate: Fraction of samples to corrupt (0 -> none, 1 -> all).
        rng: Seeded generator for reproducibility.
        groups: Optional speaker / session id per sample. When given, donors are
            drawn from the same group whenever possible, so the cross-modal
            conflict is not confounded with a change of speaker.

    Returns:
        ``donors`` array of length ``len(labels)``; ``-1`` means "keep the
        original sample", otherwise the index whose modality replaces it.
        ``np.mean(donors >= 0)`` is the prevalence of inconsistent samples.
    """
    labels = np.asarray(labels)
    n = len(labels)
    donors = np.full(n, -1, dtype=np.int64)
    if n < 2 or rate <= 0:
        return donors

    rng = _rng(rng)
    n_conf = int(round(rate * n))
    n_conf = max(0, min(n, n_conf))
    if n_conf == 0:
        return donors

    chosen = rng.choice(n, size=n_conf, replace=False)
    if groups is not None:
        groups = np.asarray(groups)
    for i in chosen:
        candidates = np.where(labels != labels[i])[0]
        if candidates.size == 0:
            continue  # single-class split: no meaningful conflict possible
        if groups is not None:
            same_group = candidates[groups[candidates] == groups[i]]
            if same_group.size > 0:
                candidates = same_group
        donors[i] = int(rng.choice(candidates))
    return donors


def apply_conflict(
    samples: Sequence[tuple], donors: np.ndarray, modality: str = "audio"
):
    """Replace one modality of each conflicted sample with its donor's.

    Args:
        samples: List of ``(audio_path, text, label)`` tuples.
        donors: Output of :func:`build_conflict_pairs`.
        modality: ``"audio"`` (keep the transcript, swap the waveform) or
            ``"text"`` (keep the waveform, swap the transcript).

    Returns:
        A new list of tuples; the labels are untouched, so the swapped modality
        now contradicts the target label.
    """
    if modality not in ("audio", "text"):
        raise ValueError("modality must be 'audio' or 'text', got {!r}".format(modality))
    col = 0 if modality == "audio" else 1
    out = list(samples)
    for i, j in enumerate(np.asarray(donors)):
        if j < 0:
            continue
        # Take the donor's *original* value (read from ``samples``, never from
        # ``out``) so that conflicts cannot chain into each other.
        row = list(samples[i])
        row[col] = samples[int(j)][col]
        out[i] = tuple(row)
    return out


def conflict_prevalence(donors: np.ndarray) -> float:
    """Fraction of samples whose modality was replaced (the "inconsistency rate")."""
    donors = np.asarray(donors)
    if donors.size == 0:
        return 0.0
    return float(np.mean(donors >= 0))
