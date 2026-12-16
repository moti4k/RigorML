"""Nonnegative discrete Hawkes regressions on equal-width count bins."""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

BIN = 100_000
DAY = 864_000
TRIM = 600


def counts(ready, start):
    """Groups on the exact boundary belong to the NEW bin."""
    if np.any(np.diff(ready) < 0):
        raise ValueError("Supply sorted availability")
    ticks = ready[np.r_[True, ready[1:] != ready[:-1]]]
    ix = (ticks - start) // BIN
    return np.bincount(ix[(ix >= 0) & (ix < DAY)], minlength=DAY)


def kernels(y):
    """Mass-one causal filters at 200 ms and 5 s. Current counts excluded."""
    x = np.asarray(y, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or (x < 0).any() or not len(x):
        raise ValueError("Need nonnegative bin counts")
    return np.column_stack(
        [
            lfilter([0.0, 1 - a], [1.0, -a], x)
            for a in np.exp(-0.1 / np.array([0.2, 5.0]))
        ]
    )


def shuffle(ticks, per_second):
    """Offline falsifier only. Rotate whole five-minute blocks within each hour."""
    rng = np.random.default_rng(451)
    hour = 3600 * per_second
    blocks = np.repeat(rng.integers(1, 12, 24), hour) * 300 * per_second
    if len(blocks) != ticks:
        raise ValueError("Use a full UTC day")
    ix = np.arange(ticks)
    return ix // hour * hour + (ix + blocks) % hour


def fit(x, y):
    # A row sum below one also bounds the spectral radius of the two-row system.
    if (
        len(x) != len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (x < 0).any()
        or (y < 0).any()
    ):
        raise ValueError("Invalid history")

    def objective(b):
        mu = (b[0] + x @ b[1:]).clip(min=1e-10)
        error = 1 - y / mu
        return float(np.mean(mu - y * np.log(mu))), np.r_[
            error.mean(), error @ x / len(x)
        ]

    fit = minimize(
        objective,
        np.r_[max(0.3 * y.mean(), 1e-6), np.full(x.shape[1], 0.7 / x.shape[1])],
        method="SLSQP",
        jac=True,
        bounds=[(1e-8, None)] + [(0.0, 0.995)] * x.shape[1],
        constraints=[
            dict(
                type="ineq",
                fun=lambda b: 0.995 - b[1:].sum(),
                jac=lambda b: np.r_[0.0, -np.ones(len(b) - 1)],
            )
        ],
        options={"ftol": 1e-10, "maxiter": 120},
    )
    if not fit.success or not np.isfinite(fit.x).all() or fit.x[1:].sum() > 0.9950001:
        raise RuntimeError(f"Unresolved intensity fit: {fit.message}")
    return fit.x.tolist()


def predict(b, x):
    return b[0] + x @ np.asarray(b[1:])


def score(y, p):
    if np.any(p <= 0) or not np.isfinite(p).all():
        raise ValueError("Nonpositive intensity")
    return y * np.log(p) - p - gammaln(y + 1)
