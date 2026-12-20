"""Reproducible, size-balanced validation groups across CPU architectures."""

from hashlib import sha256

import numpy as np


def row_hash(rows):
    return sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def balanced(groups, n_splits):
    """Place larger groups first, resolving equal counts by fixed pseudo-random keys."""
    values = np.asarray(groups)
    if values.ndim != 1 or n_splits < 2:
        raise ValueError("Expected group IDs and at least two folds")
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(counts) < n_splits:
        raise ValueError("Need at least one distinct group per fold")
    # Sorted group IDs fix the input order. Avoid architecture-specific argsort
    # ties and periodic patterns from dealing sorted equal-sized groups in turn.
    tie = np.random.PCG64(85).random_raw(len(counts))
    order = np.lexsort((np.arange(len(counts)), tie, -counts))
    loads = np.zeros(n_splits, dtype=np.int64)
    owner = np.empty(len(counts), dtype=np.int64)
    for k in order:
        owner[k] = j = np.argmin(loads)
        loads[j] += counts[k]
    assignment = owner[inverse.reshape(-1)]
    for j in range(n_splits):
        yield np.flatnonzero(assignment != j), np.flatnonzero(assignment == j)
