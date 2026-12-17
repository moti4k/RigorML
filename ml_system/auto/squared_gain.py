"""Explain one fixed correction. Estimate amplitude on development predictions only."""

import numpy as np


def diagnose(y, control, candidate):
    """Same ordered rows in all vectors. The returned amplitude is a development fit."""
    y, a, b = [np.asarray(v, float) for v in (y, control, candidate)]
    if (
        y.ndim != 1
        or not y.size
        or y.shape != a.shape
        or y.shape != b.shape
        or not all(np.isfinite(v).all() for v in (y, a, b))
    ):
        raise ValueError("Supply finite aligned one-dimensional predictions and labels")
    with np.errstate(over="raise", invalid="raise"):
        r, d = y - a, b - a
        cross = float(np.mean(r * d))
        energy = float(np.mean(d * d))
        gain = 2 * cross - energy
        direct = float(np.mean(r * r - (r - d) ** 2))
        if not np.isfinite(gain) or not np.isclose(
            gain, direct, atol=1e-10, rtol=1e-10
        ):
            raise ValueError("Rescale before evaluating the correction")
    factor = 0.0 if energy == 0 else min(1.0, max(0.0, cross / energy))
    kind = (
        "identical"
        if energy == 0
        else (
            "wrong direction"
            if cross <= 0
            else "overshoot" if gain <= 0 else "improves"
        )
    )
    return dict(
        twice_alignment=2 * cross,
        size_cost=energy,
        mse_reduction=gain,
        diagnosis=kind,
        development_factor=factor,
    )
