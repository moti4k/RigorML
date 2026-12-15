"""Candidate features for nonnegative seasonal counts on one regular decision grid."""

from pathlib import Path

import numpy as np
import pandas as pd


def transport(ticks, counts, *, period, delay=1, offset=10.0):
    """Estimate a phase-specific level plus a rescaled last known deviation.

    period and delay count grid rows. A count for slot t becomes available at t+delay.
    Process each entity independently. Pass NaN for missing measurements.
    """
    t = np.asarray(ticks)
    y = np.asarray(counts, dtype=float)
    if (
        t.ndim != 1
        or t.dtype.kind != "i"
        or len(t) < 2
        or t.shape != y.shape
        or (t < 0).any()
        or np.diff(t)[0] <= 0
        or not np.all(np.diff(t) == np.diff(t)[0])
        or np.isinf(y).any()
        or (y < 0).any()
        or type(period) is not int
        or type(delay) is not int
        or not 1 <= delay <= period
        or period >= len(t)
        or type(offset) not in (int, float)
        or not 0 < offset < float("inf")
    ):
        raise ValueError(
            "Supply one complete ordered grid, nonnegative counts, positive offset and 1 <= delay <= period"
        )
    history = pd.Series(y)
    weeks = pd.concat([history.shift(lag * period) for lag in (1, 2, 3, 4)], axis=1)
    level = weeks.median(axis=1).where(weeks.count(axis=1) >= 3)
    residual = (history - level).shift(delay)
    ratio = (level + offset) / (level.shift(delay) + offset)
    correction = residual * ratio.clip(0.25, 4)
    return pd.DataFrame(dict(decision=t, level=level, residual=residual, transport=correction))


def bind(cmds):
    p = cmds.add_parser(
        "seasonal", help="Make past-only features on one regular grid of observed counts"
    )
    p.add_argument("data", type=Path, help="CSV with decision and count")
    p.add_argument("output", type=Path)
    p.add_argument("--period", type=int, required=True)
    p.add_argument("--delay", type=int, default=1)
    p.add_argument("--offset", type=float, default=10.0)


def main(a):
    f = pd.read_csv(a.data, usecols=["decision", "count"])
    result = transport(f.decision, f["count"], period=a.period, delay=a.delay, offset=a.offset)
    if not result.transport.notna().any():
        raise ValueError(
            "No complete history. Keep missing slots and supply at least three prior cycles."
        )
    result.to_csv(a.output, mode="x", index=False)
