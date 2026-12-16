"""Attenuate a proposed change using an earlier, disjoint calibration window."""

import numpy as np


def calibrate(run, target, start, stop, period):
    base = run["arms"]["add"]
    y = np.asarray(target, dtype=float)
    if (
        y.ndim != 1
        or len(base) != len(y)
        or not 0 <= start < stop <= len(y)
        or not isinstance(period, int)
        or period < 2
    ):
        raise ValueError("Check calibration interval, period and row alignment")
    indices = np.flatnonzero(np.isfinite(y[start:stop])) + start
    if not len(indices):
        raise ValueError("No feedback to calibrate")
    h = run["arms"]["joint"][indices] - base[indices]
    e = y[indices] - base[indices]
    energy = float(h @ h)
    g = float(np.clip((e @ h) / energy, 0, 1)) if energy else 0.0
    penalty = period * energy / len(indices)
    ans = {"global": g}
    for group, keep in [
        ("large", abs(h) > run["cutoff"]),
        ("rest", abs(h) <= run["cutoff"]),
    ]:
        v = h[keep]
        ans[group] = (
            float(np.clip((e[keep] @ v + penalty * g) / (v @ v + penalty), 0, 1))
            if len(v) and penalty
            else g
        )
    return ans


def apply(run, factors):
    base = run["arms"]["add"]
    h = run["arms"]["joint"] - base
    w = np.where(abs(h) > run["cutoff"], factors["large"], factors["rest"])
    return {
        "regional": base + w * h,
        "global": base + factors["global"] * h,
        "half": base + 0.5 * h,
    }
