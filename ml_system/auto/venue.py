"""One-day quote and trade diagnostics. UTC microseconds. No account or order interface."""

from dataclasses import dataclass

import numpy as np

SECOND = 1_000_000
AGE = 300_000
GAP = 750_000
FAR = np.iinfo(np.int64).max
UNIT = 100_000_000


def fixed(x):
    v = np.asarray(x, float) * UNIT
    if not np.all(np.isfinite(v) & (v > 0) & (v < 2**52) & (abs(v - v.round()) < 0.01)):
        raise ValueError(
            "Check positive prices and amounts with eight decimal places or fewer"
        )
    return v.round().astype(np.int64)


def clocks(event, receipt):
    t, r = map(np.asarray, (event, receipt))
    if (
        t.shape != r.shape
        or t.ndim != 1
        or len(t) < 2
        or any(x.dtype != np.int64 or x.min() < 0 or x.max() > 10**17 for x in (t, r))
    ):
        raise ValueError("Use aligned integer microsecond clocks")
    return t, np.maximum(t, r)


def _until_change(values):
    indexes = np.arange(len(values))
    changes = np.r_[values[:-1] != values[1:], True]
    return np.minimum.accumulate(np.where(changes, indexes + 1, len(values))[::-1])[
        ::-1
    ]


class Book:
    """Keep the freshest available exchange state. Sequence within ties is capture order."""

    def __init__(self, event, receipt, bid, ask, buy, sell):
        t, a = clocks(event, receipt)
        idx = np.argsort(t, kind="stable")
        self.t, self.a = t[idx], a[idx]
        self.bid, self.ask, self.buy, self.sell = [
            np.asarray(z, float)[idx] for z in (bid, ask, buy, sell)
        ]
        self.mid = (self.bid + self.ask) / 2
        ok = (
            np.isfinite(self.mid)
            & (self.bid > 0)
            & (self.ask > self.bid)
            & np.isfinite(self.buy + self.sell)
            & (self.buy > 0)
            & (self.sell > 0)
        )
        self.valid = ok
        perm = np.argsort(self.a, kind="stable")
        self.available = self.a[perm]
        self.latest = np.maximum.accumulate(perm)
        # Interruption starts at an invalid row or when silence first exceeds GAP.
        silence = np.r_[np.diff(self.t) > GAP, True]
        deadline = np.where(silence, self.t + GAP + 1, FAR)
        interrupted = np.where(ok, deadline, self.t)
        self.until = np.minimum.accumulate(interrupted[::-1])[::-1]
        self.until = np.minimum(self.until, self.t[-1] + 1)

    def at(self, grid, observed=True):
        """Strictly before a feature decision, inclusive at an outcome horizon."""
        grid = np.asarray(grid, np.int64)
        if observed:
            idx = self.available.searchsorted(grid, side="left") - 1
            j = self.latest[idx.clip(min=0)]
        else:
            idx = self.t.searchsorted(grid, side="right") - 1
            j = idx.clip(min=0)
        return j, (idx >= 0) & self.valid[j] & ((grid - self.t[j]) <= AGE)

    def response(self, grid, delay):
        start = grid + delay
        stop = start + 2 * SECOND
        i, ok = self.at(start, False)
        j, last = self.at(stop, False)
        valid = ok & last & (self.until[i] > stop)
        for size in (self.buy, self.sell):
            valid &= (size[i] >= 0.001) & (size[j] >= 0.001)
        scale = 1e4 / self.mid[i]
        return dict(
            ok=valid,
            mid=scale * (self.mid[j] - self.mid[i]),
            long=scale * (self.bid[j] - self.ask[i]),
            short=scale * (self.bid[i] - self.ask[j]),
        )


class Tape:
    def __init__(self, event, receipt, price, amount, aggressor):
        t, a = clocks(event, receipt)
        qty, px = fixed(amount), fixed(price)
        sign = np.asarray(aggressor)
        if (
            any(x.shape != t.shape for x in (qty, px, sign))
            or not np.isin(sign, (-1, 1)).all()
        ):
            raise ValueError("Need one known aggressor per trade")
        idx = np.argsort(t, kind="stable")
        self.t, self.price, self.vol, self.side = t[idx], px[idx], qty[idx], sign[idx]
        idx = np.argsort(a, kind="stable")
        self.ready = a[idx]
        self.flow = np.r_[np.int64(0), np.cumsum((qty * sign)[idx], dtype=np.int64)]
        self.volume = np.r_[np.int64(0), np.cumsum(qty[idx], dtype=np.int64)]
        if (np.diff(self.volume) <= 0).any():
            raise ValueError("Volume overflow")

    def pressure(self, g):
        lo, hi = self.ready.searchsorted(g - SECOND), self.ready.searchsorted(g)
        return (self.flow[hi] - self.flow[lo]) / (
            self.volume[hi] - self.volume[lo]
        ).clip(min=1)


@dataclass
class View:
    x: np.ndarray
    ok: np.ndarray
    unseen: np.ndarray


def observed(book, tape, grid):
    """Signed inputs first, then unsigned inputs. No future gap filter."""
    i, v = book.at(grid)
    j, w = book.at(grid - SECOND)
    oracle, oracle_ok = book.at(grid - 1, False)
    bid, ask = book.bid, book.ask
    u, d = book.buy, book.sell
    flow = (
        (bid[i] >= bid[j]) * u[i]
        - (bid[i] <= bid[j]) * u[j]
        - (ask[i] <= ask[j]) * d[i]
        + (ask[i] >= ask[j]) * d[j]
    )
    depth = u[i] + d[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.column_stack(
            (
                (u[i] - d[i]) / depth,
                flow / (depth + u[j] + d[j]),
                1e4 * (book.mid[i] / book.mid[j] - 1),
                tape.pressure(grid),
                1e4 * (ask[i] - bid[i]) / book.mid[i],
                np.log1p(depth),
                (grid - book.t[i]) / SECOND,
            )
        )
    ok = v & w & np.isfinite(x).all(axis=1)
    x[~ok] = np.nan
    return View(x, ok, oracle_ok & (book.a[oracle] >= grid))


def competing(times, status, horizons):
    """Aalen–Johansen estimates. 0 censored, 1 volume, 2 changed, -1 unresolved."""
    t, s = map(np.asarray, (times, status))
    if (
        t.shape != s.shape
        or not np.isin(s, (-1, 0, 1, 2)).all()
        or (t[s >= 0] < 0).any()
    ):
        raise ValueError("Invalid competing-risk labels")
    keep = s >= 0
    ticks, inv, n = np.unique(t[keep], return_inverse=True, return_counts=True)
    risk = n[::-1].cumsum()[::-1]
    d = [np.bincount(inv[s[keep] == k], minlength=len(ticks)) for k in (1, 2)]
    survival = np.r_[1.0, np.cumprod(1 - (d[0] + d[1]) / risk)]
    cif = [np.r_[0.0, np.cumsum(survival[:-1] * a / risk)] for a in d]
    output = []
    for h in horizons:
        i = ticks.searchsorted(h, side="right")
        supported = bool(len(ticks) and (h <= ticks[-1] or survival[i] < 1e-12))
        output.append(
            dict(
                us=int(h),
                at_risk=int((t[keep] >= h).sum()),
                alive=float(survival[i]) if supported else None,
                clear=float(cif[0][i]) if supported else None,
                changed=float(cif[1][i]) if supported else None,
            )
        )
    return output


def passive(book, tape, grid, side, delay):
    """Ex-post volume thresholds. Count same-price trades before touch loss, never infer fills."""
    if side not in (-1, 1) or delay < 0:
        raise ValueError("Check side and delay")
    bid = side == 1
    price, size = (book.bid, book.buy) if bid else (book.ask, book.sell)
    i, valid = book.at(grid)
    start = grid + delay
    end = start + SECOND
    j, arrived = book.at(start, False)
    valid &= arrived & (start >= tape.t[0])
    limit = fixed(np.where(valid, price[i], 1))
    ahead = fixed(np.where(valid, size[j], 1))
    at = fixed(np.where(valid, price[j], 1))
    move = _until_change(price)[j]
    change = np.where(limit != at, start, np.r_[book.t, FAR][move])
    change = change.clip(min=start)
    cut = np.minimum(book.until[j], tape.t[-1] + 1)
    changed = (change <= end) & (change < cut)
    finish = np.minimum(np.minimum(cut, change), end + 1)
    stop = (finish - start).clip(min=0, max=SECOND)
    status = np.where(changed, 2, 0)
    status[~valid] = -1
    lo = tape.t.searchsorted(start + 100_000, side="right")
    hi = tape.t.searchsorted(finish)
    small = (finish > end) | changed
    alone = np.where(small, 0.0, np.nan)
    alone[~valid] = np.nan
    for z in np.flatnonzero(valid & (hi > lo)):
        sl = slice(lo[z], hi[z])
        sel = (tape.side[sl] == -side) & (tape.price[sl] == limit[z])
        volume = np.cumsum(tape.vol[sl][sel])
        if not len(volume) or volume[-1] < 100_000:
            continue
        alone[z] = 1
        pos = volume.searchsorted(ahead[z] + 100_000)
        if pos < len(volume):
            status[z] = 1
            stop[z] = tape.t[sl][sel][pos] - start[z]
    known = valid & ((status > 0) | (finish > end))
    y = np.where(known, (status == 1).astype(float), np.nan)
    k, marked = book.at(start + 5 * SECOND, False)
    follow = marked & (book.until[j] > start + 5 * SECOND) & known
    mark = np.where(follow, side * (book.mid[k] / book.mid[j] - 1) * 1e4, np.nan)
    return dict(y=y, time=stop, status=status, alone=alone, mark=mark)
