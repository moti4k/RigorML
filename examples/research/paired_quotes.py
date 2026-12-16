"""Audit complementary markets one day at a time using quote_parts panels.

The two feeds must describe complementary outcomes of the same contracts.
The unit is a clock observation, never a fill or a unique opportunity.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system.auto.seal import sha


def pair(up, down):
    keys = ["start", "offset"]
    if up[keys].isna().any().any() or down[keys].isna().any().any():
        raise ValueError("Missing quote key")
    return up.merge(
        down, how="outer", on=keys, suffixes=("_u", "_d"),
        validate="one_to_one", indicator=True, sort=True,
    )


def audit(data, size=5., fee=.05):
    if not math.isfinite(size) or size <= 0 or not 0 <= fee <= 1:
        raise ValueError("Invalid size or fee rate")
    result = Counter(rows=len(data), up_only=int((data._merge == "left_only").sum()),
                     down_only=int((data._merge == "right_only").sum()))

    def count(label, mask):
        result[label] = int(mask.sum())

    def book(clock):
        def field(name, side):
            return data[f"{clock}_{name}_{side}"]

        def valid(side):
            b, a = field("b", side), field("a", side)
            qty = field("az", side)
            return (field("age", side).between(0, 500) & (b > 0) & (a < 1)
                    & (a > b) & (qty > 0) & np.isfinite(qty))

        u, d = field("a", "u"), field("a", "d")
        both = valid("u") & valid("d")
        depth = both & (field("az", "u") >= size) & (field("az", "d") >= size)
        gap = 1 - u - d
        cost = fee * (u * (1 - u) + d * (1 - d))
        return both, depth, depth & (gap > 1e-6), depth & (gap - cost > 1e-6)

    both, depth, gross, net = book("obs")
    count("fresh", both)
    count("size_ok", depth)
    sync = both & (data.obs_age_u == data.obs_age_d)
    mirror = both & ((data.obs_a_u + data.obs_b_d - 1).abs() <= 1e-6)
    mirror &= (data.obs_b_u + data.obs_a_d - 1).abs() <= 1e-6
    count("same_receipt_time", sync)
    count("mirrored_prices", mirror)
    count("mirrored_at_same_time", mirror & sync)
    count("gross", gross)
    count("after_fee", net)
    count("gross_same_time", gross & sync)
    for clock, suffix in (("in", "500ms"), ("slow_in", "1000ms")):
        later, enough, g, n = book(clock)
        for label, signal, survives in (("gross", gross, g), ("after_fee", net, n)):
            key = f"{label}_{suffix}"
            count(key + "_unknown", signal & ~later)
            count(key + "_too_small", signal & later & ~enough)
            count(key + "_gone", signal & enough & ~survives)
            count(key + "_persists", signal & survives)
    return result


def entries(path):
    out = {}
    for line in path.read_bytes().splitlines():
        item = json.loads(line)
        day = item["day"]
        if day in out or day != item["identity"]["key"]:
            raise ValueError("Duplicate or mismatched day")
        out[day] = (path.parent / item["file"], item["output_sha256"])
    if not out:
        raise ValueError("Empty manifest")
    return out


def panels(up, down):
    left, right = entries(up), entries(down)
    if left.keys() != right.keys():
        raise ValueError("Day sets differ")
    for day in sorted(left):
        parts = []
        for path, digest in (left[day], right[day]):
            if sha(path) != digest:
                raise ValueError("Panel digest mismatch")
            frame = pd.read_parquet(path)
            if frame.empty or not pd.to_datetime(
                frame.start, unit="s", utc=True
            ).dt.strftime("%Y%m%d").eq(day).all():
                raise ValueError("Wrong day or empty partition")
            parts.append(frame)
        yield day, pair(*parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("up", type=Path)
    parser.add_argument("down", type=Path)
    parser.add_argument("--size", type=float, default=5)
    parser.add_argument("--fee", type=float, required=True)
    args = parser.parse_args()
    total = Counter()
    daily = {}
    for date, data in panels(args.up, args.down):
        daily[date] = audit(data, args.size, args.fee)
        total.update(daily[date])
    print(json.dumps(dict(size=args.size, fee=args.fee, totals=total, daily=daily)))
