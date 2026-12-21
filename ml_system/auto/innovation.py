"""Features for an older binary forecast and a faster reference on the same target."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Innovation:
    current_log_odds: np.ndarray
    raw_log_odds: np.ndarray
    surprise: np.ndarray
    age_adjusted: np.ndarray
    unit_update: np.ndarray


def aligned_innovation(
    observed,
    anchor_then,
    anchor_now,
    *,
    observed_ms,
    available_ms,
    decision_ms,
    scale_ms,
    clip=0.001,
):
    """Align the slow source's surprise to its timestamp before moving it forward.

    Supply the latest availability of all input legs, including any revisions.
    A clock check cannot establish identity or causal feature construction.
    """
    if (
        type(scale_ms) not in (int, float)
        or not 0 < scale_ms < 1e100
        or type(clip) not in (int, float)
        or not 0 < clip < 0.5
        or 1 - clip == 1
    ):
        raise ValueError("Invalid age scale or clipping limit")
    p, before, now = values = [
        np.asarray(v) for v in (observed, anchor_then, anchor_now)
    ]
    if not p.size or any(
        v.ndim != 1
        or v.shape != p.shape
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
        or v.min() < 0
        or v.max() > 1
        for v in values
    ):
        raise ValueError("Expected aligned probability vectors")
    event, received, decision = clocks = [
        np.asarray(v) for v in (observed_ms, available_ms, decision_ms)
    ]
    if any(
        v.shape != p.shape
        or v.dtype.kind not in "iu"
        or v.min() < 0
        or v.max() > 2**53 - 1
        for v in clocks
    ):
        raise ValueError("Use aligned integer milliseconds")
    if (event > received).any() or (received > decision).any():
        raise ValueError("Invalid clock order or future information")

    def odds(v):
        v = np.clip(v.astype(float), clip, 1 - clip)
        return np.log(v) - np.log1p(-v)

    old, current = odds(p), odds(now)
    residual = old - odds(before)
    age = decision.astype(float) - event.astype(float)
    return Innovation(
        current,
        old,
        residual,
        residual * (scale_ms / (scale_ms + age)),
        np.clip(1 / (1 + np.exp(-(current + residual))), clip, 1 - clip),
    )
