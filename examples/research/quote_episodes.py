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


def episodes(up, down, *, fee, size=5., delays=(10, 50, 100, 250, 500, 1000)):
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
    return result


def scan(up, down, *, fee, size):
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
        counts = episodes(load(left[day]), load(right[day]), fee=fee, size=size)
        daily[day] = counts
        total.update(counts)
    return dict(fee=fee, size=size, total=total, daily=daily)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("up", type=Path)
    parser.add_argument("down", type=Path)
    parser.add_argument("--fee", type=float, required=True)
    parser.add_argument("--size", type=float, default=5)
    print(json.dumps(scan(**vars(parser.parse_args()))))
