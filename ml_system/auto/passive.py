"""Observed top-of-book features and forward, same-price trade volume labels.

A threshold on aggregated public trades is not an execution report.
Both clocks use UTC microseconds internally. Keep unresolved labels missing.
"""

import numpy as np
import pandas as pd

from .receipt_clock import STEP

PRINT_COLUMNS = ["agg_trade_id", "transact_time", "price", "quantity", "is_buyer_maker"]
FEATURES = ["pressure", "log_depth", "log_other", "spread_bps", "past_bps", "age_ms"]


def fixed(x):
    """Fixed point comparison of price and volume, with no neighboring-tick matches."""
    y = np.asarray(x, dtype=float) * 1_000_000
    if not np.all(
        np.isfinite(y) & (y > 0) & (y < 2**52) & (np.abs(y - y.round()) < 0.0001)
    ):
        raise ValueError("Expected positive values with at most six decimal places")
    return y.round().astype(np.int64)


class Tape:
    def __init__(self, frame):
        if len(frame) < 2 or any(k not in frame for k in PRINT_COLUMNS):
            raise ValueError("Need a timestamped aggregate trade archive")
        ids = frame.agg_trade_id.to_numpy()
        t = frame.transact_time.to_numpy()
        self.maker = frame.is_buyer_maker.to_numpy()
        if (
            ids.dtype != np.int64
            or np.any(np.diff(ids) != 1)
            or ids.min() < 0
            or t.dtype != np.int64
            or t.min() < 0
            or t.max() > 10**14
            or np.any(np.diff(t) < 0)
            or self.maker.dtype != bool
        ):
            raise ValueError(
                "Check contiguous trade IDs, millisecond time and boolean maker flags"
            )
        self.clock = t * 1000
        self.price = fixed(frame.price)
        self.volume = fixed(frame.quantity)
        if self.volume.max() > np.iinfo(np.int64).max // len(frame):
            raise ValueError("Unsafe integer volume sum")

    def count(self, start, end, limit, bid):
        """Strict left bound, inclusive right. Count all ties together."""
        if np.any(end <= start):
            raise ValueError("Invalid observation interval")
        lo = self.clock.searchsorted(start, side="right")
        hi = self.clock.searchsorted(end, side="right")
        seen = (start >= self.clock[0]) & (end <= self.clock[-1])
        q = np.zeros(len(start), dtype=np.int64)
        for i in np.flatnonzero(seen & (hi > lo)):
            sl = slice(lo[i], hi[i])
            match = (self.price[sl] == limit[i]) & (self.maker[sl] == bid[i])
            q[i] = self.volume[sl][match].sum()
        return q, seen


def proposals(book, grid=None, opposite=False):
    """No trade input, arrival or future quote is used in this function."""
    if grid is None:
        first = ((int(book.event[0]) + 1_000_000 + STEP - 1) // STEP) * STEP
        grid = np.arange(first, book.event[-1] + 1, STEP, dtype=np.int64)
    index, _, sign = book.actions(grid)
    use = sign != 0
    side = sign[use] * (-1 if opposite else 1)
    i = index[use]
    grid = grid[use]
    j, _ = book.at(grid - 1_000_000, True)
    bid = side > 0
    return pd.DataFrame(
        dict(
            time=grid,
            source=i,
            side=side,
            limit=np.where(bid, book.bid[i], book.ask[i]),
            pressure=abs(book.imbalance[i]),
            log_depth=np.log(np.where(bid, book.buy[i], book.sell[i])),
            log_other=np.log(np.where(bid, book.sell[i], book.buy[i])),
            spread_bps=(book.ask[i] - book.bid[i]) / book.mid[i] * 1e4,
            past_bps=side * (book.mid[i] / book.mid[j] - 1) * 1e4,
            age_ms=(grid - book.event[i]) / 1000,
        )
    )


def label(book, tape, orders, quantity, delay=250_000):
    if type(delay) is not int or delay < 0 or delay > 60_000_000:
        raise ValueError("Expected 0 to 60 seconds in integer microseconds")
    size = int(fixed(quantity))
    start = orders.time.to_numpy() + delay
    end = start + 1_000_000
    side = orders.side.to_numpy()
    bid = side > 0
    origin = orders.source.to_numpy()
    price = orders.limit.to_numpy()
    i, valid = book.at(start, False)
    j, expired = book.at(end, False)
    k, marked = book.at(start + 5_000_000, False)
    limit = fixed(price)
    volume, covered = tape.count(start + 100_000, end, limit, bid)
    known = valid & expired & covered & (book.segment[origin] == book.segment[j])
    # Invalid quotes are masked out before converting values to fixed point.
    current = fixed(np.where(known, np.where(bid, book.bid[i], book.ask[i]), 1))
    ahead = fixed(np.where(known, np.where(bid, book.buy[i], book.sell[i]), 1))
    stable = limit == current
    follow = (
        known
        & marked
        & (book.segment[origin] == book.segment[k])
        & (start + 5_000_000 <= book.event[-1])
    )
    return orders.assign(
        unchanged=np.where(known, stable, np.nan),
        crossed_volume=np.where(known, volume / 1e6, np.nan),
        optimistic=np.where(known, stable & (volume >= size), np.nan),
        hit=np.where(known, stable & (volume >= size + ahead), np.nan),
        move_bps=np.where(
            follow, side * (book.mid[k] / book.mid[origin] - 1) * 1e4, np.nan
        ),
        markout_bps=np.where(follow, side * (book.mid[k] / price - 1) * 1e4, np.nan),
    )


def describe(rows):
    known = rows.dropna(subset="hit")

    def mean(x):
        return None if x.count() == 0 else float(x.mean())

    hits = known[known.hit == 1]
    misses = known[known.hit == 0]
    return dict(
        actions=len(rows),
        unresolved=len(rows) - len(known),
        known=len(known),
        changed=int((known.unchanged == 0).sum()),
        optimistic=int(known.optimistic.sum()),
        hits=len(hits),
        hit_marks=int(hits.move_bps.count()),
        miss_marks=int(misses.move_bps.count()),
        move_hit=mean(hits.move_bps),
        move_miss=mean(misses.move_bps),
        hit_markout=mean(hits.markout_bps),
    )
