"""Torch-free metric implementations shared by ``scripts/eval.py`` and the trainer.

The definitions follow the speech-emotion-recognition (SER) convention used by
the IEMOCAP / ESD literature:

* ``UW-ACC`` (unweighted accuracy) -- unweighted average recall (UAR), i.e. the
  mean of the per-class recalls over the classes present in ``y_true``. This is
  exactly ``sklearn.metrics.balanced_accuracy_score``.
* ``ACC`` -- overall accuracy, ``#correct / N``.
* ``W-ACC`` (weighted accuracy) -- support-weighted average recall. Weighting
  each class recall by its support makes the weighted sum collapse to the
  overall accuracy, so ``W-ACC == ACC`` **by definition**. The key is kept for
  backward compatibility with the existing CSV schema and reported tables; do
  not treat it as an independent measurement.
* ``macro F1`` / ``weighted F1`` / per-class ``F1`` follow the usual
  precision/recall definitions (same as scikit-learn, including the
  zero-division convention ``F1 = 0``).

The implementation only depends on NumPy so that metric code can be unit-tested
without the model stack, and so that the reported numbers do not depend on the
installed scikit-learn version.
"""

from typing import List, Sequence, Tuple

import numpy as np


def _as_int_arrays(y_true: Sequence, y_pred: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and convert the two label sequences to 1-D integer arrays."""
    yt = np.asarray(y_true).reshape(-1).astype(np.int64)
    yp = np.asarray(y_pred).reshape(-1).astype(np.int64)
    if yt.shape != yp.shape:
        raise ValueError(
            "y_true and y_pred must have the same length, got {} and {}".format(
                yt.shape[0], yp.shape[0]
            )
        )
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on an empty set of predictions.")
    return yt, yp


def confusion_counts(
    y_true: Sequence, y_pred: Sequence, labels: Sequence = None
) -> Tuple[np.ndarray, List[int]]:
    """Return the confusion matrix (rows = truth, cols = prediction) and labels.

    ``labels`` defaults to the sorted union of the labels seen in ``y_true`` and
    ``y_pred``, matching scikit-learn's behaviour.
    """
    yt, yp = _as_int_arrays(y_true, y_pred)
    if labels is None:
        labels = sorted(set(yt.tolist()) | set(yp.tolist()))
    labels = [int(l) for l in labels]
    index = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(yt.tolist(), yp.tolist()):
        cm[index[t], index[p]] += 1
    return cm, labels


def per_class_recall(y_true: Sequence, y_pred: Sequence, labels: Sequence = None):
    """Per-class recall, ignoring classes without support in ``y_true``."""
    cm, labels = confusion_counts(y_true, y_pred, labels)
    support = cm.sum(axis=1)
    recalls = np.zeros(len(labels), dtype=np.float64)
    np.divide(np.diag(cm), support, out=recalls, where=support > 0)
    return recalls, support, labels


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Overall accuracy (equivalent to the support-weighted average recall)."""
    yt, yp = _as_int_arrays(y_true, y_pred)
    return float(np.mean(yt == yp))


def unweighted_accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Unweighted average recall (UAR) = ``sklearn`` balanced accuracy."""
    recalls, support, _ = per_class_recall(y_true, y_pred)
    present = support > 0
    if not np.any(present):
        raise ValueError("No class with support in y_true; cannot compute UAR.")
    return float(np.mean(recalls[present]))


def weighted_accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Support-weighted average recall.

    By construction this equals :func:`accuracy`; it is exposed as a separate
    function only to document *why* ``W-ACC`` and ``ACC`` coincide.
    """
    return accuracy(y_true, y_pred)


def calculate_accuracy(y_true: Sequence, y_pred: Sequence) -> Tuple[float, float, float]:
    """Return ``(uw_acc, acc, w_acc)`` -- see the module docstring.

    ``uw_acc`` is UAR (balanced accuracy), ``acc`` is the overall accuracy and
    ``w_acc`` is the support-weighted average recall, which is numerically equal
    to ``acc``.
    """
    return (
        unweighted_accuracy(y_true, y_pred),
        accuracy(y_true, y_pred),
        weighted_accuracy(y_true, y_pred),
    )


def per_class_f1(y_true: Sequence, y_pred: Sequence, labels: Sequence = None):
    """Per-class F1 plus the label order used for the returned array."""
    cm, labels = confusion_counts(y_true, y_pred, labels)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.zeros(len(labels), dtype=np.float64)
    np.divide(2.0 * tp, denom, out=f1, where=denom > 0)
    return f1, labels


def calculate_f1_score(
    y_true: Sequence, y_pred: Sequence, labels: Sequence = None
) -> Tuple[float, float, np.ndarray]:
    """Return ``(macro_f1, weighted_f1, per_class_f1)``.

    ``weighted_f1`` weights each class F1 by its support (so it is the expected
    F1 of a randomly drawn sample), matching scikit-learn's ``average="weighted"``.
    Pass ``labels=list(range(num_classes))`` to keep the per-class array aligned
    with the model's class order even when a class is missing from the split.
    """
    f1, labels = per_class_f1(y_true, y_pred, labels)
    cm, _ = confusion_counts(y_true, y_pred, labels)
    support = cm.sum(axis=1).astype(np.float64)
    total = support.sum()
    macro = float(np.mean(f1)) if len(f1) else 0.0
    weighted = float(np.sum(support * f1) / total) if total > 0 else 0.0
    return macro, weighted, f1
