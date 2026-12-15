"""Training-only temporal diagnostics for regularly spaced paired series."""

import numpy as np
from scipy.signal import coherence, welch
from scipy.stats import rankdata

from ..deep_eda.checks import holm


def contiguous(x, y, indices, limit=2048):
    good = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if not len(good):
        return good
    runs = np.split(good, np.flatnonzero(np.diff(indices[good]) != 1) + 1)
    return max(runs, key=len)[-limit:]


def analyze(source, target, indices, *, seed=2701):
    """Choose one peak and lag on the early half. Inspect them on the later half."""
    x, y, index = map(np.asarray, (source, target, indices))
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.shape != index.shape
        or index.dtype.kind != "i"
        or np.any(np.diff(index) <= 0)
    ):
        raise ValueError("Provide one ordered integer grid index per pair")
    ix = contiguous(x, y, index)
    note = "Exploratory fit-only diagnostic. Time shifts assume approximate stationarity. No causal inference."
    if len(ix) < 256:
        return dict(status="insufficient contiguous pairs", rows=len(ix), note=note)
    halves = np.array_split(ix, 2)
    if any(np.std(arr[i]) <= 1e-12 for arr in (x, y) for i in halves):
        return dict(status="constant half", rows=len(ix), note=note)

    def ranks(arr):
        z = rankdata(arr)
        return (z - z.mean()) / z.std()

    def contrast(a, b):
        # Sorted from 1 to 12 ticks, equal-length non-circular overlaps in each direction.
        steps = np.arange(1, 13)
        ids = np.arange(len(a) - steps[-1])
        shifted = ids[:, None] + steps
        return (a[ids, None] * b[shifted] - b[ids, None] * a[shifted]).mean(axis=0)

    def spectrum(a, b):
        f, p = welch(a, nperseg=64, noverlap=32, detrend="linear")
        _, c = coherence(a, b, nperseg=64, noverlap=32, detrend="linear")
        return f, p, c

    a, b = [(ranks(x[i]), ranks(y[i])) for i in halves]
    f, p, c = spectrum(*a)
    peak = int(p[1:].argmax()) + 1
    k = int(np.abs(contrast(*a)).argmax())
    direction = float(contrast(*a)[k])
    _, pv, cv = spectrum(*b)
    effect = float(contrast(*b)[k])
    if not np.isfinite([c[peak], cv[peak]]).all() or min(p.sum(), pv.sum()) <= 0:
        return dict(status="degenerate spectrum", rows=len(ix), note=note)
    # Retain exact autocorrelation within the shifted circular vector.
    rng = np.random.default_rng(seed)
    shifts = rng.choice(np.arange(1, len(b[0])), min(399, len(b[0]) - 1), replace=False)
    hits = np.zeros(2, dtype=int)
    for lag in shifts:
        z = np.roll(b[0], lag)
        hits[0] += abs(contrast(z, b[1])[k]) >= abs(effect)
        null = coherence(z, b[1], nperseg=64, noverlap=32, detrend="linear")[1][peak]
        hits[1] += not np.isfinite(null) or null >= cv[peak]
    adjusted = holm(((hits + 1) / (len(shifts) + 1)).tolist())
    return dict(
        status="screened",
        rows=len(ix),
        note=note,
        span=[int(index[ix[0]]), int(index[ix[-1]])],
        shifts=len(shifts),
        lag=dict(
            ticks=k + 1,
            early=direction,
            late=effect,
            same_sign=bool(direction * effect > 0),
            p_holm=adjusted[0],
        ),
        frequency=dict(
            period_ticks=float(1 / f[peak]),
            power_share=[float(p[peak] / p.sum()), float(pv[peak] / pv.sum())],
            coherence=[float(c[peak]), float(cv[peak])],
            p_holm=adjusted[1],
        ),
    )
