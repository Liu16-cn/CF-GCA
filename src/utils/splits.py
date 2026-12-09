"""Deterministic stratified split helpers for K-fold cross-validation.

Implemented with numpy only so the CV pipeline has no extra dependency on
scikit-learn. The split is deterministic given (labels, n_splits, seed).
"""

import numpy as np


def _rng(seed):
    return np.random.RandomState(seed)


def _stratified_indices(labels, n_splits, seed):
    """Assign every sample to one of ``n_splits`` folds, stratified by label.

    Within each class the (seeded-)shuffled indices are distributed
    round-robin across folds, so every fold keeps approximately the same
    class proportions as the full dataset.
    """
    labels = np.asarray(labels)
    fold_of_sample = np.empty(len(labels), dtype=np.int64)
    rng = _rng(seed)
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        fold_of_sample[idx] = np.arange(len(idx)) % n_splits
    return fold_of_sample


def stratified_kfold_indices(labels, n_splits, seed=0):
    """Return ``n_splits`` test-index arrays, one per fold."""
    fold_of_sample = _stratified_indices(labels, n_splits, seed)
    return [np.where(fold_of_sample == fold)[0] for fold in range(n_splits)]


def speaker_kfold_indices(groups, n_splits, seed=0):
    """Return ``n_splits`` test-index arrays, one per fold.

    Folds are formed at the group level (e.g. speaker IDs) so that every sample
    of a group lands in the same fold and no group ever appears in both the
    training and test partitions of a fold (speaker-independent CV).
    """
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(
            "Cannot create {} speaker-disjoint folds from {} unique groups".format(
                n_splits, len(unique_groups)
            )
        )
    rng = _rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)
    group_to_fold = {g: i % n_splits for i, g in enumerate(shuffled)}
    fold_of_sample = np.array([group_to_fold[g] for g in groups], dtype=np.int64)
    return [np.where(fold_of_sample == fold)[0] for fold in range(n_splits)]


def stratified_train_val_split(labels, val_ratio=0.1, seed=0):
    """Split indices into (train, val), stratified by label.

    Within each class the (seeded-)shuffled indices are split so that
    ``val_ratio`` of each class goes to the validation set.
    """
    labels = np.asarray(labels)
    rng = _rng(seed)
    train_idx, val_idx = [], []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        n_val = min(n_val, len(idx) - 1)  # keep at least one training sample per class
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.concatenate(train_idx), np.concatenate(val_idx)
