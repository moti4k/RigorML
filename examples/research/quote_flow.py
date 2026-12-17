"""Event-time prediction of the last observed midpoint one second later.

Rows are public-format examples of inputs, never order instructions. Each market
runs for five minutes and has one asset. A millisecond must close before use.
"""

import numpy as np


def increment(b, a, bid, ask):
    """Signed change in visible best queues between successive retained snapshots."""
    return (
        (b[1:] >= b[:-1]) * bid[1:]
        - (b[1:] <= b[:-1]) * bid[:-1]
        - (a[1:] <= a[:-1]) * ask[1:]
        + (a[1:] >= a[:-1]) * ask[:-1]
    )


COLUMNS = ["mid", "fraction", "spread", "top", "depth", "log_top", "log_depth"]
for window in (100, 500, 2000):
    COLUMNS += [
        f"{name}_{window}"
        for name in ("move", "count", "flow", "tension", "persistence")
    ]

VIEWS = {
    "snapshot": list(range(7)),
    "history": list(range(7)) + [7, 8, 12, 13, 17, 18],
    "flow": list(range(7)) + [7, 8, 9, 12, 13, 14, 17, 18, 19],
    "tension": list(range(7)) + [7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21],
    "joint": list(range(len(COLUMNS))),
}


def panel(frame):
    """Produce features and labels for one or more complete markets in receipt order."""
    cols = ["b", "a", "bs", "az", "bd", "ad"]
    q = (
        frame[["start", "ts", "asset", *cols]]
        .sort_values(["start", "ts"])
        .drop_duplicates()
    )
    if q.isna().any().any() or q.groupby("start").asset.nunique().max() != 1:
        raise ValueError("Check missing data and asset identity")
    q = q[~q.duplicated(["start", "ts"], keep=False)]
    q = q[
        np.isfinite(q[cols]).all(axis=1)
        & (q.b > 0)
        & (q.a < 1)
        & (q.a > q.b)
        & (q[cols[2:]] > 0).all(axis=1)
    ]
    s = q.start.to_numpy(dtype=np.int64) * 1000
    t = q.ts.to_numpy(dtype=np.int64)
    age = t - s
    if (
        not len(t)
        or np.any(s % 300000)
        or np.any((age < 0) | (age >= 300000))
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError(
            "Expected distinct receipt times in nonoverlapping five-minute markets"
        )
    b, a, bid, ask, bd, ad = (q[c].to_numpy(dtype=np.float64) for c in cols)
    mid = (b + a) / 2
    top = (bid - ask) / (bid + ask)
    depth = (bd - ad) / (bd + ad)
    flow = np.r_[0.0, increment(b, a, bid, ask)]
    flow[1:][s[1:] != s[:-1]] = 0
    i = np.flatnonzero((age >= 3000) & (age < 298000))
    if not len(i):
        raise ValueError("No eligible observations")
    first = t.searchsorted(s[i])
    # Prefix sums reset at each market to preserve numerical parity across batches.
    prefix = np.empty_like(flow)
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, len(s)]
    for left, right in zip(starts, starts[1:]):
        np.cumsum(flow[left:right], out=prefix[left:right])
    x = [
        mid[i],
        age[i] / 300000,
        a[i] - b[i],
        top[i],
        depth[i],
        np.log1p(bid[i] + ask[i]),
        np.log1p(bd[i] + ad[i]),
    ]
    for window in (100, 500, 2000):
        j = t.searchsorted(t[i] - window, side="right") - 1
        valid = j >= first
        j = np.maximum(first, j)
        # Compare change in visible top pressure with change in aggregate depth.
        gap = (top[i] - depth[i]) - (top[j] - depth[j])
        persistence = top[i] * top[j] - depth[i] * depth[j]
        change = (prefix[i] - prefix[j]) / (1 + bid[i] + ask[i])
        x.extend(
            (
                np.where(valid, mid[i] - mid[j], 0.0),
                i - j + (~valid),
                np.arcsinh(change),
                np.where(valid, gap, 0.0),
                np.where(valid, persistence, 0.0),
            )
        )
    end = t.searchsorted(t[i] + 1000, side="right") - 1
    if np.any(s[i] != s[end]):
        raise ValueError("Crossed the market boundary")
    y = (mid[end] - mid[i]) * 100
    return (
        np.column_stack(x).astype("float32"),
        y.astype("float32"),
        t[i],
        t[end] - t[i],
    )
