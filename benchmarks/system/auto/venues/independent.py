"""Reconstruct held queue labels by scanning short raw windows, independent of vector code."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from datetime import date

import pandas as pd

from . import prepare


def audit(folder, m, asset, venue):
    archive = folder / "raw"
    q = pd.read_csv(archive / prepare.filename(m, asset, venue, "quotes"))
    t = pd.read_csv(
        archive / prepare.filename(m, asset, venue, "trades"),
        usecols=["timestamp", "price", "amount", "side"],
    )
    if not t.timestamp.is_monotonic_increasing:
        raise ValueError("This reference is for the held files in their recorded order")
    q = q.sort_values("timestamp", kind="stable")
    expected, _ = prepare.cache(folder, m, asset, venue)
    clock = q.timestamp.to_numpy()
    trades = t.timestamp.to_numpy()
    seen = q.local_timestamp.to_numpy()
    buy = (t.side == "buy").to_numpy()
    price = t.price.to_numpy()
    volume = t.amount.to_numpy()
    start = (date(2026, m, 1) - date(1970, 1, 1)).days * 86400_000_000
    result = Counter()
    for side, quote in ((1, "bid"), (-1, "ask")):
        px = q[quote + "_price"].to_numpy()
        size = q[quote + "_amount"].to_numpy()
        for delay in (250000, 750000):
            suffix = f"_{side}_{delay}"
            for idx in range(12, 17280 - 12):
                decision = start + idx * 5000000
                first = decision + delay
                last = first + 1000000
                i = clock.searchsorted(decision) - 1
                while i >= 0 and seen[i] >= decision:
                    i -= 1
                j = clock.searchsorted(first, side="right") - 1
                label = -1
                end = first
                if (
                    i >= 0
                    and j >= 0
                    and clock[i] >= decision - 300000
                    and clock[j] >= first - 300000
                    and first >= trades[0]
                ):
                    label = 0
                    end = min(last + 1, trades[-1] + 1)
                    limit = px[i]
                    if px[j] != limit:
                        label, end = 2, first
                    else:
                        prev = clock[j]
                        for u in range(j + 1, len(clock)):
                            if prev + 750001 <= min(clock[u], end):
                                end = prev + 750001
                                break
                            if clock[u] >= end:
                                break
                            if px[u] != limit:
                                label, end = 2, clock[u]
                                break
                            prev = clock[u]
                        end = min(end, clock[-1] + 1)
                        ahead = round(size[j] * 100_000_000) + 100_000
                        for z in range(
                            trades.searchsorted(first + 100001),
                            trades.searchsorted(end),
                        ):
                            if price[z] == limit and buy[z] == (side < 0):
                                ahead -= round(volume[z] * 100_000_000)
                                if ahead <= 0:
                                    label, end = 1, trades[z]
                                    break
                if label != expected["status" + suffix][idx] or (
                    label != -1
                    and min(1000000, end - first) != expected["time" + suffix][idx]
                ):
                    raise ValueError(
                        f"Different outcome at {idx} in {m} {asset} {venue} {suffix}"
                    )
                result[str(label)] += 1
    return dict(result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    print(
        json.dumps(
            {
                f"{m}-{a}-{v}": audit(folder, m, a, v)
                for m in (11, 12)
                for a in prepare.ASSETS
                for v in prepare.VENUES
            },
            sort_keys=True,
        )
    )
