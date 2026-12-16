"""Fixed chronological folds, standardized control and paired error checks."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def signed_blocks(delta, block, seed):
    """Directional test of positive loss reduction. Assumes independent symmetric block sums under H0."""
    count = len(delta) // block
    out = dict(width=block, blocks=count, unused=len(delta) % block)
    if count < 12:
        return dict(out, p=None)
    totals = delta[: count * block].reshape(count, block).sum(1)
    rng = np.random.default_rng(seed)
    observed = totals.sum()
    hits = 0
    remaining = 8191
    while remaining:
        n = min(remaining, max(1, 262144 // count))
        signs = rng.integers(0, 2, (n, count), dtype=np.int8) * 2 - 1
        hits += int(np.sum(signs @ totals >= observed - 1e-12 * np.abs(totals).sum()))
        remaining -= n
    return dict(out, p=(hits + 1) / 8192)


def windows(n, period, horizon):
    if (
        type(period) is not int
        or type(horizon) is not int
        or not 4 <= period <= 512
        or not 1 <= horizon <= period
    ):
        raise ValueError(
            "Use a period of 4 to 512 ticks and a positive horizon up to one period"
        )
    q = n // 4
    warm = 7 * period
    if n > 200000 or q - warm - horizon < 256:
        raise ValueError(
            "Need 256 eligible training rows after warm-up and purge, at most 200000 total"
        )
    # Forecast at tick t using observed x[t] and y[t]. No label crosses a cut.
    return [
        (np.arange(warm, start - horizon), np.arange(start, end - horizon))
        for start, end in ((q, 2 * q), (2 * q, 3 * q), (3 * q, n))
    ]


def fit(design, y, train, test, horizon):
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0, solver="cholesky"))
    model.fit(design[train], y[train + horizon])
    pred = model.predict(design[test])
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")
    return pred


def rmse(loss):
    return float(np.sqrt(loss.mean())) if len(loss) else None


def evidence(ref, other, masks, block, seed):
    delta = ref - other
    slices = {}
    for k, m in masks.items():
        slices[k] = dict(rows=int(m.sum()), base=rmse(ref[m]), candidate=rmse(other[m]))
    tests = [signed_blocks(delta, w, seed) for w in (block, 2 * block)]
    return dict(
        base=rmse(ref),
        candidate=rmse(other),
        gain=rmse(ref) - rmse(other),
        slices=slices,
        tests=tests,
    )
