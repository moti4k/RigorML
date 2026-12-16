"""Separate count calibration from within-hour concentration for paired intensities."""

import numpy as np


def decompose(y, a, b, period):
    """Sum exact likelihood contrasts per period. Only previous periods set multipliers."""
    y, a, b = map(lambda x: np.asarray(x, float), (y, a, b))
    units = np.asarray(period)
    if (
        y.ndim != 1
        or not len(y)
        or any(t.shape != y.shape for t in (a, b, units))
        or not np.isfinite(np.stack([y, a, b, units])).all()
        or np.any(y < 0)
        or np.any(a <= 0)
        or np.any(b <= 0)
        or not np.all(np.isin(np.diff(units), [0, 1]))
    ):
        raise ValueError("Check count, intensity and consecutive period arrays")
    _, ix = np.unique(units, return_inverse=True)
    total, la, lb = [np.bincount(ix, weights=x) for x in (y, a, b)]
    rate = total * np.log(lb / la) - (lb - la)
    timing = np.bincount(ix, weights=y * np.log((b / lb[ix]) / (a / la[ix])))
    full = np.bincount(ix, weights=y * np.log(b / a) - (b - a))
    if not np.allclose(full, rate + timing, atol=1e-6, rtol=1e-8):
        raise ArithmeticError("Likelihood reconciliation failed")

    def adjust(x, base):
        multiplier = np.r_[1.0, (total[:-1] / base[:-1]).clip(min=1e-6)]
        return x * multiplier[ix]

    c, d = adjust(a, la), adjust(b, lb)
    return dict(
        bins=len(y),
        actual=int(y.sum()),
        local=float(la.sum()),
        cross=float(lb.sum()),
        full=float(full.sum() / len(y)),
        rate=float(rate.sum() / len(y)),
        timing=float(timing.sum() / len(y)),
        hours_timing_positive=int((timing > 0).sum()),
        adjusted_vs_adjusted_local=float(np.mean(y * np.log(d / c) - (d - c))),
        adjusted_vs_raw_cross=float(np.mean(y * np.log(d / b) - (d - b))),
    )
