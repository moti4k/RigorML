"""Count paired ask discrepancies at receipt time, including interrupted spells.

Use the quote_parts schema for each complementary side. Market identity and
complementarity must be independently established before running the audit.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from examples.research.quote_parts import FIELDS


def prepare(frame, size):
    for col in ("ts", "start"):
        if not pd.api.types.is_integer_dtype(frame[col]) or frame[col].isna().any():
            raise ValueError("Integer timestamps required")
    if frame.empty or frame.asset.isna().any() or frame.groupby("start").asset.nunique().max() != 1:
        raise ValueError("Expected one token per market")
    if (frame.ts < 0).any() or not (frame.ts // 300000 * 300 == frame.start).all():
        raise ValueError("Invalid five-minute market")
    frame = frame.drop_duplicates(["ts", *FIELDS]).sort_values("ts")
    valid = (
        ~frame.ts.duplicated(keep=False) & np.isfinite(frame[FIELDS]).all(axis=1)
        & (frame.b > 0) & (frame.a > frame.b) & (frame.a < 1)
        & (frame.bs > 0) & (frame.az > 0)
        & (frame.bd >= frame.bs) & (frame.ad >= frame.az)
    )
    return (frame.ts.to_numpy("int64"), frame.a.to_numpy(float),
            valid.to_numpy(), (frame.az >= size).to_numpy())


def at(source, grid):
    ts, ask, valid, size = source
    i = ts.searchsorted(grid, "right") - 1
    stamp = ts[i]
    ok = (i >= 0) & (grid - stamp <= 500) & (stamp // 300000 == grid // 300000) & valid[i]
    return stamp, ask[i], ok, ok & size[i]


def discount(up, down, fee):
    u, d = up[1], down[1]
    cost = fee * (u * (1 - u) + d * (1 - d))
    return up[3] & down[3] & (1 - u - d - cost > 1e-6)


def sampling_audit(a, b, grid, interval, fee, delays):
    """Replay a rate-limited chart and the underlying feeds at identical cutoffs."""
    if type(interval) is not int or interval <= 0:
        raise ValueError("Positive integer chart interval required")
    boundaries = np.flatnonzero(np.r_[True, grid[1:] // 300000 != grid[:-1] // 300000, True])
    sampled = np.empty_like(grid)
    count = 0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        times = grid[start:stop]
        i = 0
        while i < len(times):
            sampled[count] = times[i]
            count += 1
            i = times.searchsorted(times[i] + interval)
    sampled = sampled[:count]
    up, down = at(a, sampled), at(b, sampled)
    edge = discount(up, down, fee)
    selected = np.flatnonzero(edge)
    start = sampled[selected]
    counts = {"sampled": count, "signals": len(selected)}
    for delay in delays:
        target = start + delay
        last = sampled.searchsorted(target, "right") - 1
        x, y = at(a, target), at(b, target)
        mask = ((start // 300000 == target // 300000) & x[2] & y[2]
                & (target - sampled[last] <= 500) & up[2][last] & down[2][last])
        shown = mask & edge[last]
        observed = mask & discount(x, y, fee)
        for key, values in {
            "comparable": mask,
            "reported": shown,
            "updated_reported": shown & (last != selected),
            "raw": observed,
            "both": observed & shown,
            "overcount": shown & ~observed,
            "missed": observed & ~shown,
        }.items():
            counts[f"{delay}_{key}"] = int(values.sum())
    return {"chart_" + key: value for key, value in counts.items()}


def episodes(up, down, *, fee, size=5., chart_ms=None, delays=(10, 50, 100, 250, 500, 1000)):
    if not math.isfinite(size) or size <= 0 or not 0 <= fee <= 1:
        raise ValueError("Invalid size or fee rate")
    a, b = prepare(up, size), prepare(down, size)
    left = up.drop_duplicates("start").set_index("start").asset
    right = down.drop_duplicates("start").set_index("start").asset
    common = left.index.intersection(right.index)
    if left.loc[common].eq(right.loc[common]).any():
        raise ValueError("Identical tokens")
    grid = np.union1d(a[0], b[0])
    u, v = at(a, grid), at(b, grid)
    signal = discount(u, v, fee)
    # A refresh after the old state expired begins a new spell.
    expiry = np.minimum(u[0], v[0]) + 500
    linked = ((grid[:-1] // 300000 == grid[1:] // 300000)
              & (grid[1:] <= expiry[:-1]) & signal[:-1] & signal[1:])
    first = np.flatnonzero(signal & ~np.r_[False, linked])
    last = np.flatnonzero(signal & ~np.r_[linked, False])
    begin = grid[first]
    end = expiry[last]
    following = last + 1 < len(grid)
    end[following] = np.minimum(end[following], grid[last[following] + 1] - 1)
    result = Counter(events=len(grid), fresh=int((u[2] & v[2]).sum()),
                     signal=int(signal.sum()), episodes=len(first),
                     markets=len(np.unique(begin // 300000)),
                     sync_at_signal=int((u[0][first] == v[0][first]).sum()))
    for delay in delays:
        if type(delay) is not int or not 0 < delay < 300000:
            raise ValueError("Delay in integer milliseconds required")
        later = begin + delay
        x, y = at(a, later), at(b, later)
        known = (begin // 300000 == later // 300000) & x[2] & y[2]
        paired = known & discount(x, y, fee)
        buy_u = x[3] & (x[1] <= u[1][first] + 1e-6)
        buy_d = y[3] & (y[1] <= v[1][first] + 1e-6)
        refresh = (x[0] > begin) & (y[0] > begin)
        continuous = paired & (later <= end)
        for key, mask in {
            "known": known,
            "edge": paired,
            "limits": known & buy_u & buy_d,
            "one_side": known & (buy_u ^ buy_d),
            "neither": known & ~(buy_u | buy_d),
            "refresh": known & refresh,
            "refreshed_edge": refresh & paired,
            "refreshed_limits": known & refresh & buy_u & buy_d,
            "continuous": continuous,
            "continuous_refreshed_limits": continuous & refresh & buy_u & buy_d,
        }.items():
            result[f"{delay}_{key}"] = int(mask.sum())
    if chart_ms is not None:
        result.update(sampling_audit(a, b, grid, chart_ms, fee, delays))
    return result


def scan(up, down, *, fee, size, chart_ms=None):
    def days(folder):
        return {p.stem: p for p in folder.glob("[0-9]" * 8 + ".parquet")}

    def load(path):
        frame = pd.read_parquet(path, columns=["start", "ts", "asset", *FIELDS])
        start = pd.Timestamp(path.stem, tz="UTC").timestamp()
        if not frame.start.between(start, start + 86399).all():
            raise ValueError("Incorrect UTC date")
        return frame

    left, right = days(up), days(down)
    if not left or left.keys() != right.keys():
        raise ValueError("Empty or unmatched dates")
    daily, total = {}, Counter()
    for day in sorted(left):
        counts = episodes(load(left[day]), load(right[day]), fee=fee, size=size, chart_ms=chart_ms)
        daily[day] = counts
        total.update(counts)
    return dict(fee=fee, size=size, chart_ms=chart_ms, total=total, daily=daily)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("up", type=Path)
    parser.add_argument("down", type=Path)
    parser.add_argument("--fee", type=float, required=True)
    parser.add_argument("--size", type=float, default=5)
    parser.add_argument("--chart-ms", type=int, help="Also simulate a rate-limited chart")
    print(json.dumps(scan(**vars(parser.parse_args()))))
