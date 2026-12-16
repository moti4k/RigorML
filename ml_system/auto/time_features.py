"""One-sided features for paired regularly spaced measurements."""

import numpy as np
from scipy.signal import lfilter

BRANCHES = ("lags", "haar", "state", "nonlinear", "phase", "regime")


def mean(a, k):
    return lfilter(np.ones(k) / k, [1.0], a)


def lag(a, k):
    return np.r_[np.zeros(k), a[:-k]] if k else a


def volatility(y, p):
    return np.sqrt(np.maximum(mean(np.diff(y, prepend=y[0]) ** 2, p), 0.0))


def harmonic(x, width, period):
    """Projection on quadratures with time zero at the last available sample."""
    angle = 2 * np.pi * np.arange(width) / period
    return np.column_stack(
        [
            lfilter((w - w.mean()) / width, [1.0], x)
            for w in (np.cos(angle), np.sin(angle))
        ]
    )


def local_linear(x, width):
    # Fixed-gain level and slope filter (alpha-beta). Reset at the start of this series.
    alpha = 2 / (1 + width)
    beta = alpha * alpha / 2
    level, slope = float(x[0]), 0.0
    out = np.empty((len(x), 3))
    for j, value in enumerate(x):
        predicted = level + slope
        innovation = value - predicted
        level = predicted + alpha * innovation
        slope += beta * innovation
        out[j] = level, slope, innovation
    return out


def control(y, period, long):
    t = np.arange(len(y))
    cols = [lag(y, k) for k in (0, 1, 2, 3, 6, 12)]
    for k in (1, 2):
        angle = 2 * np.pi * k * t / period
        cols.extend((np.cos(angle), np.sin(angle)))
    if long:
        cols.extend(lag(y, k * period) for k in (1, 2, 7))
        cols.extend((mean(y, period), mean(y, 7 * period)))
    return np.column_stack(cols)


def mechanism(name, x, y, period, long, peak):
    width = 7 * period if long else 12
    if name == "lags":
        return np.column_stack(
            [lag(x, k) for k in (0, 1, 3, 6, 12, width // 2, width)]
            if long
            else [lag(x, k) for k in (0, 1, 3, 6, 12)]
        )
    if name == "haar":
        # Trailing Haar detail, normalized by scale. No centered window or symmetric extension.
        return np.column_stack(
            [
                (mean(x, k) - lag(mean(x, k), k)) * np.sqrt(k / 2)
                for k in (2**j for j in range(width.bit_length() - 1))
            ]
        )
    if name == "state":
        return local_linear(x, width)
    if name == "nonlinear":
        z = x - mean(x, width)
        return np.column_stack((z * z, abs(z), z * (y - mean(y, width))))
    if name == "phase":
        return harmonic(x, width, peak)
    if name == "regime":
        v = volatility(y, width)
        return np.column_stack((v, x * v, (x - mean(x, width)) * v))
    raise ValueError("Unknown mechanism")
