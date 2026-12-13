"""Offline one-unit quote diagnostics. No order placement or fill inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["seconds", "bid", "ask", "bid_size", "ask_size"]


def study(frame, *, delay=.1, horizon=1., step=5., max_age=2., start=None, end=None, fee_bps=0.):
    """Use post-event snapshots, the last observation at or before each clock and fixed grid opportunities."""
    if (not np.isfinite([delay, horizon, step, max_age, fee_bps]).all() or
            min(delay, max_age, fee_bps) < 0 or horizon <= 0 or step < delay+horizon or step < 1):
        raise ValueError("Check nonnegative delays, age, fees and a non-overlapping decision grid")
    t, b, a, qb, qa = frame[COLUMNS].to_numpy(dtype=float).T
    if (not len(t) or not np.isfinite(t).all() or (np.diff(t) < 0).any()):
        raise ValueError("Provide one ordered receipt or venue clock for one instrument and session")
    first = start if start is not None else np.ceil(t[0]/step)*step
    last = end if end is not None else t[-1]
    if not np.isfinite([first, last]).all() or last <= first or (last-first)/step > 2_000_000:
        raise ValueError("Check the session bounds")
    grid = np.arange(first, last-delay-horizon, step, dtype=float)
    if not len(grid):
        raise ValueError("No complete grid intervals")
    valid = (b > 0) & (a > b) & (qb >= 1) & (qa >= 1) & np.isfinite([b, a, qb, qa]).all(axis=0)
    # Never skip a bad update and trade against an earlier, cleaner book.
    def snapshot(at):
        j = np.searchsorted(t, at, side="right") - 1
        idx = j.clip(min=0)
        return idx, (j >= 0) & valid[idx] & (at-t[idx] <= max_age)

    now, now_ok = snapshot(grid)
    old, old_ok = snapshot(grid-1.)
    lag, lag_ok = snapshot(grid-step)
    entry, entry_ok = snapshot(grid+delay)
    exit_, exit_ok = snapshot(grid+delay+horizon)
    bad = np.cumsum(~valid)
    history_ok = old_ok & lag_ok & (bad[now] == bad[old])
    # Each best-level update uses the immediately preceding book. Both equality terms apply on size changes.
    event = np.zeros(len(t))
    event[1:] = (np.where(b[1:] >= b[:-1], qb[1:], 0) - np.where(b[1:] <= b[:-1], qb[:-1], 0)
                 - np.where(a[1:] <= a[:-1], qa[1:], 0) + np.where(a[1:] >= a[:-1], qa[:-1], 0))
    event[1:][~(valid[1:] & valid[:-1])] = 0.
    flow = np.cumsum(event)
    # No future quote may affect the side or decision-time eligibility.
    sides = {"queue": np.sign(qb[now]-qa[now]), "flow": np.sign(flow[now]-flow[old]),
             "lagged_queue": np.sign(qb[lag]-qa[lag])}
    eligible = now_ok & history_ok
    measured = eligible & entry_ok & exit_ok & (bad[exit_] == bad[now])
    e, x = entry[measured], exit_[measured]
    mid = (a + b)/2
    rows = {}
    for key, raw in sides.items():
        side = raw[measured]
        buy = side > 0
        opened = np.where(buy, a[e], b[e])
        closed = np.where(buy, b[x], a[x])
        scale = 1e4 / mid[e]
        signed = side*(mid[x]-mid[e])*scale
        crossing = side*(closed-opened)*scale
        after = crossing - np.abs(side)*fee_bps*(opened+closed)/mid[e]
        rows[key] = dict(nonzero=int(np.count_nonzero(side)),
                         signed_mid_bps=float(signed.mean()) if len(side) else None,
                         cross_bps=float(crossing.mean()) if len(side) else None,
                         after_fee_bps=float(after.mean()) if len(side) else None)
    return dict(grid=len(grid), eligible=int(eligible.sum()), evaluated=len(e),
                unmeasured=int(eligible.sum())-len(e), seconds=dict(step=step, delay=delay, horizon=horizon,
                max_age=max_age), fee_bps_per_side=fee_bps, results=rows,
                scope="Common observed intervals, neutral contributes zero. Missing exits remain unknown. "
                      "Venue clocks omit feed delay. No queue, fills, inventory, impact, borrow or profit estimates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    for name, value in [("delay", .1), ("horizon", 1.), ("step", 5.), ("max-age", 2.), ("fee-bps", 0.)]:
        parser.add_argument("--"+name, type=float, default=value)
    values = vars(parser.parse_args())
    result = study(pd.read_csv(values.pop("csv")), **values)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
