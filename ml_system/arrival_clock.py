"""Past-only arrival and batching diagnostics for an observation-limited stream."""

import numpy as np

MINUTE = 60000
DAY = 1440 * MINUTE


def clock(values):
    x = np.asarray(values)
    if (
        x.ndim != 1
        or not len(x)
        or x.dtype.kind not in "iu"
        or np.any(x < 0)
        or np.any(x > 2**62)
    ):
        raise ValueError("Require one-dimensional UTC millisecond clocks")
    return x.astype(np.int64)


def windows(arrivals, decisions, delay_ms=0):
    """Include all ties at the cutoff. The calendar phase refers to the decision."""
    if type(delay_ms) is not int or not 0 <= delay_ms < 2**62:
        raise ValueError("Invalid delay")
    ts = np.sort(clock(arrivals))
    decision = clock(decisions)
    end = decision - delay_ms
    pos = np.searchsorted(ts, end, side="right")
    counts = np.column_stack(
        [pos - np.searchsorted(ts, end - m * MINUTE, side="right") for m in (2, 10, 60)]
    )
    angle = (decision % DAY) * (2 * np.pi / DAY)
    base = np.column_stack([np.log1p(counts), np.sin(angle), np.cos(angle)])
    times, sizes = np.unique(ts, return_counts=True)
    lo, hi = [np.searchsorted(times, a, side="right") for a in (end - 10 * MINUTE, end)]
    more = np.zeros((len(end), 5))
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        if not b:
            more[j, 0] = -1
            continue
        more[j, :3] = [(end[j] - times[b - 1]) / 1000, b - a, sizes[b - 1]]
        if a < b:
            v = sizes[a:b]
            more[j, 3:] = [v.max(), v.std()]
    return counts, base, np.column_stack([base, more])


def pressure(arrivals, decisions, horizon_ms, capacity):
    """An evaluation label. The caller must enforce full horizon coverage and fit cutoffs."""
    if (
        type(horizon_ms) is not int
        or not 0 < horizon_ms < 2**62
        or type(capacity) is not int
        or capacity < 1
    ):
        raise ValueError("Invalid observation horizon or capacity")
    ts = np.sort(clock(arrivals))
    d = clock(decisions)
    return (
        ts.searchsorted(d + horizon_ms, side="right") - ts.searchsorted(d, side="right")
    ) >= capacity
