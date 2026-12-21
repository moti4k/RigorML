"""Replay a pair of fixed forecast streams with delayed feedback and blocked refits."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mix:
    windows_ms: np.ndarray
    eligible: np.ndarray
    weights: np.ndarray
    picks: np.ndarray
    blended: np.ndarray
    selected: np.ndarray


def replay_mix(
    y,
    reference,
    candidate,
    *,
    window_ms,
    decision_ms,
    end_ms,
    reported_ms,
    gap_ms,
):
    """Choose one forecast or fit a convex combination under squared loss.

    Each start time freezes a new window. Outcomes must be final and their
    evaluation intervals must clear the gap strictly before that start.
    Inputs must already be out of fit. Rows share a target and a unit.
    """
    typed = [np.asarray(v) for v in (y, reference, candidate)]
    if not typed[0].size or any(
        v.ndim != 1
        or v.shape != typed[0].shape
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
        or np.abs(v.astype(float)).max() > 1e100
        for v in typed
    ):
        raise ValueError("Expected finite paired observations")
    y, a, b = [v.astype(float) for v in typed]
    clocks = [np.asarray(v) for v in (window_ms, decision_ms, end_ms, reported_ms)]
    if (
        type(gap_ms) is not int
        or not 0 <= gap_ms < 2**53
        or any(
            t.shape != y.shape
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= 2**53
            for t in clocks
        )
    ):
        raise ValueError("Expected integer milliseconds")
    start, decision, end, reported = [v.astype(np.int64) for v in clocks]
    windows, group = np.unique(start, return_inverse=True)
    if (
        (start > decision).any()
        or (decision > end).any()
        or (end > reported).any()
        or (np.searchsorted(windows, decision, side="right") != group + 1).any()
    ):
        raise ValueError("Inconsistent clocks or overlapping decision windows")

    # Each example enters once. Summing by first eligible window also works
    # when resolutions arrive out of order or after the final window.
    release = np.maximum(end + gap_ms, reported)
    first = np.searchsorted(windows, release, side="right")

    def accumulate(values=None):
        bins = np.bincount(first, weights=values, minlength=len(windows) + 1)
        return bins[:-1].cumsum()

    count = accumulate()
    diff = b - a
    cross = accumulate(diff * (y - a))
    square = accumulate(diff**2)
    weights = np.divide(cross, square, out=np.zeros_like(cross), where=square > 0)
    weights = np.clip(weights, 0, 1)
    picks = 2 * cross > square
    w = weights[group]
    return Mix(
        windows,
        count,
        weights,
        picks,
        (1 - w) * a + w * b,
        np.where(picks[group], b, a),
    )
