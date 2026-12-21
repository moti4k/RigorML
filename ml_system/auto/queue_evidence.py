"""Passive bid scenarios for one instrument. A volume threshold cannot verify a fill."""

from dataclasses import dataclass

import numpy as np


def integers(x, columns=None):
    a = np.asarray(x)
    if a.size == 0 and columns and a.shape == (0,):
        return np.empty((0, columns), dtype=np.int64)
    if (
        (a.ndim != 1 if columns is None else a.ndim != 2 or a.shape[1] != columns)
        or a.dtype.kind not in "iu"
        or (a.size and (a.max() >= 2**53 or a.min() <= -(2**53)))
    ):
        raise ValueError("Expected integer clocks, prices and sizes in fixed units")
    return a.astype(np.int64, copy=False)


@dataclass(frozen=True)
class Snapshot:
    usable: np.ndarray
    bid: np.ndarray
    depth: np.ndarray
    ask: np.ndarray
    offered: np.ndarray
    age_ms: np.ndarray
    feed_ms: np.ndarray


@dataclass(frozen=True)
class QueueStudy:
    decision: Snapshot
    arrival: Snapshot
    mark: Snapshot
    known: np.ndarray
    changed: np.ndarray
    observed_volume: np.ndarray
    strict_volume: np.ndarray
    size: int

    def quantity(self, ahead="full", *, strict=False):
        """Units cleared at that price. Unknown rows carry NaN, including missing arrivals."""
        q = self.arrival.depth
        if ahead == "none":
            q = np.zeros_like(q)
        elif ahead == "half":
            q = (q + 1) // 2
        elif ahead != "full":
            raise ValueError("Choose none, half or full")
        volume = self.strict_volume if strict else self.observed_volume
        cleared = np.clip(volume - q, 0, self.size)
        return np.where(self.known, np.where(self.changed, 0, cleared), np.nan)


class TokenTape:
    """One contract, one token. All times are integer milliseconds.

    Book columns are receipt, event, bid, bid quantity, ask, ask quantity.
    Print columns are receipt, event, price, quantity, aggressor (-1 sell, +1 buy).
    Keys identify prints. Transaction IDs are a conservative proxy if prints
    within the transaction cannot be separated. Use one consistent quantity unit.
    """

    def __init__(self, books, prints, keys):
        b = integers(books, 6)
        tr = integers(prints, 5)
        if not len(b) or (b < 0).any() or (tr[:, :2] < 0).any():
            raise ValueError("Books required with nonnegative fields and clocks")
        if (tr[:, 2:4] <= 0).any() or not np.isin(tr[:, 4], (-1, 1)).all():
            raise ValueError("Invalid print price, size or aggressor")
        if len(keys) != len(tr) or any(
            not isinstance(k, str) or not k or k.strip() != k for k in keys
        ):
            raise ValueError("Supply one nonempty print identifier per row")
        if len(tr) and int(tr[:, 3].max()) * len(tr) > np.iinfo(np.int64).max:
            raise ValueError("Unsafe aggregate volume")
        # Never backfill an event into a decision made before receipt. Among
        # reports received together take the newest event. Conflicting ties
        # and clock reversals invalidate the state until a fresh report.
        b = b[np.lexsort((b[:, 1], b[:, 0]))]
        r, s, bid, depth, ask, offered = b.T
        tie = (r[:-1] == r[1:]) & (s[:-1] == s[1:])
        conflict = tie & np.any(b[:-1, 2:] != b[1:, 2:], axis=1)
        high = np.maximum.accumulate(np.where(s <= r, s, -1))
        ok = (
            (s == high)
            & (s <= r)
            & (bid > 0)
            & (bid < ask)
            & (depth > 0)
            & (offered > 0)
        )
        if conflict.any():
            starts = np.flatnonzero(np.r_[True, ~tie])
            bad = np.logical_or.reduceat(np.r_[conflict, False], starts)
            ok &= ~np.repeat(bad, np.diff(np.r_[starts, len(b)]))
        self.books = b
        self.valid = ok
        # First report wins. Never drop an earlier print based on later duplicates.
        # Ambiguous reports in the first millisecond cannot establish a volume.
        order = np.argsort(tr[:, 0], kind="stable")
        seen = {}
        keep = np.zeros(len(tr), dtype=bool)
        for i in order:
            k = keys[i]
            first = seen.get(k)
            if first is None:
                seen[k] = i
                keep[i] = tr[i, 1] <= tr[i, 0]
            elif tr[first, 0] == tr[i, 0] and not np.array_equal(tr[first], tr[i]):
                keep[first] = False
        self.prints = tr[order[keep[order]]]
        self.discarded = len(tr) - len(self.prints)

    def at(self, clock, max_age_ms=1000):
        """Strictly prior observation. An invalid last quote masks earlier quotes."""
        clock = integers(clock)
        if type(max_age_ms) is not int or max_age_ms < 0 or (clock < 0).any():
            raise ValueError("Invalid clock or freshness limit")
        i = self.books[:, 0].searchsorted(clock, side="left") - 1
        j = i.clip(min=0)
        r, s, bid, q, ask, a = self.books[j].T
        age = clock - s
        ok = (i >= 0) & self.valid[j] & (age <= max_age_ms)
        return Snapshot(ok, *(np.where(ok, v, 0) for v in (bid, q, ask, a, age, r - s)))

    def replay(self, decisions, *, size, delay_ms, ttl_ms, mark_ms, max_age_ms=1000):
        """Freeze each bid and compare displayed queue assumptions on identical rows."""
        d = integers(decisions)
        if (
            not len(d)
            or (d < 0).any()
            or (np.diff(d) <= 0).any()
            or any(
                type(v) is not int or not 0 <= v < 2**53
                for v in (size, delay_ms, ttl_ms, mark_ms)
            )
            or not size
            or not ttl_ms
            or delay_ms + ttl_ms > mark_ms
            or int(d[-1]) + mark_ms >= 2**53
        ):
            raise ValueError("Invalid decision grid, size or horizon")
        start = d + delay_ms
        end = start + ttl_ms
        decision, arrival, expiry, mark = [
            self.at(t, max_age_ms) for t in (d, start, end, d + mark_ms)
        ]
        known = decision.usable & arrival.usable & expiry.usable
        # Book updates alone cannot attest to the print stream. Bracketing is
        # only a necessary coverage proxy and can select for more active periods.
        if len(self.prints):
            known &= (self.prints[0, 0] <= start) & (self.prints[-1, 0] >= end)
        else:
            known[:] = False
        changed = known & (arrival.bid != decision.bid)
        volume = np.zeros(len(d), dtype=np.int64)
        strict = volume.copy()
        receipt, event, price, shares, side = self.prints.T
        lo = receipt.searchsorted(start, side="right")
        hi = receipt.searchsorted(end, side="right")
        for i in np.flatnonzero(known & ~changed & (lo < hi)):
            sl = slice(lo[i], hi[i])
            yes = (
                (event[sl] > start[i])
                & (price[sl] == decision.bid[i])
                & (side[sl] == -1)
            )
            volume[i] = shares[sl][yes].sum()
            # Sensitivity to a further 100 ms of arrival uncertainty.
            strict[i] = shares[sl][yes & (event[sl] > start[i] + 100)].sum()
        return QueueStudy(decision, arrival, mark, known, changed, volume, strict, size)


def depth_revision(
    volume,
    size,
    *,
    snapshot,
    update,
    arrival_ms,
):
    """Compare two depth labels on already matched, unchanged bid opportunities.

    Supply aligned [receipt, event, bid, depth] rows in integer units, one pair
    per intent for the same instrument. The caller must establish that an update
    replaces the displayed level, is unique and keeps that bid at the top.
    Volume must be measured independently on the original forward window.
    """
    base = integers(snapshot, 4)
    latest = integers(update, 4)
    t = integers(arrival_ms)
    v = integers(volume)
    if (
        not len(v)
        or base.shape != latest.shape
        or len(base) != len(v)
        or t.shape != v.shape
        or type(size) is not int
        or not 0 < size < 2**53
        or (v < 0).any()
        or (base[:, :2] < 0).any()
        or (base[:, 2:] <= 0).any()
        or (latest[:, 3] <= 0).any()
        or (base[:, 2] != latest[:, 2]).any()
        or (base[:, 1] > base[:, 0]).any()
        or (latest[:, 1] > latest[:, 0]).any()
        or (latest[:, :2] <= base[:, :2]).any()
        or (latest[:, 0] >= t).any()
    ):
        raise ValueError("Require one fresh, same-price depth update before arrival")
    old = np.clip(v - base[:, 3], 0, size)
    new = np.clip(v - latest[:, 3], 0, size)
    before, after = old == size, new == size
    return dict(
        paired=len(v),
        depth_changed=int((base[:, 3] != latest[:, 3]).sum()),
        original_complete=int(before.sum()),
        revised_complete=int(after.sum()),
        lost=int((before & ~after).sum()),
        added=int((~before & after).sum()),
        unchanged_complete=int((before & after).sum()),
        original_units=sum(map(int, old)),
        revised_units=sum(map(int, new)),
        quantity_changed=int((old != new).sum()),
        execution_demonstrated=False,
    )
