"""Audit one stream of full observations against a fixed receipt delay."""

import json
from pathlib import Path

import numpy as np


def _ticks(values):
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.dtype.kind != "i" or not arr.size or np.any(arr < 0):
        raise ValueError("Use nonempty vectors of nonnegative signed integers in the same units")
    return arr.astype(np.int64, copy=False)


def _duration(value):
    if type(value) is not int or not 0 <= value <= np.iinfo(np.int64).max:
        raise ValueError("Use a nonnegative integer duration")
    return value


class Stream:
    """One entity and field or complete snapshot. Output indices refer to input positions."""

    def __init__(self, event, received, *, published=None, revision=None):
        self.event = e = _ticks(event).copy()
        self.received = _ticks(received).copy()
        self.release = e if published is None else _ticks(published).copy()
        rev = np.zeros_like(e) if revision is None else _ticks(revision)
        if any(a.shape != e.shape for a in (self.received, self.release, rev)):
            raise ValueError("All row clocks and revisions must have matching lengths")
        # A late delivery of an earlier vintage must not roll back a newer one.
        self.order = np.lexsort((rev, e))
        ordered, versions = e[self.order], rev[self.order]
        if np.any((ordered[1:] == ordered[:-1]) & (versions[1:] == versions[:-1])):
            raise ValueError("Need a unique event and revision pair per stream")
        self.base = np.maximum(e, self.release)
        self.ready = np.maximum(self.base, self.received)
        for vector in (self.event, self.received, self.release, self.base, self.ready, self.order):
            vector.flags.writeable = False

    def at(self, decision, *, max_age=None, delay=None):
        """Return the latest legal (event, revision), or -1. A delay simulates receipt."""
        query = _ticks(decision)
        ready = self.ready
        if delay is not None:
            wait = _duration(delay)
            if int(self.event.max()) + wait > np.iinfo(np.int64).max:
                raise ValueError("Simulated receipt exceeds int64")
            ready = np.maximum(self.base, self.event + wait)
        # Each prefix of arrivals gets the maximum rank in event/revision order.
        # Sorting by arrival alone would overwrite newer observations with backfills.
        times = ready[self.order]
        if np.all(times[1:] >= times[:-1]):
            selected = self.order
        else:
            arrived = np.argsort(times, kind="stable")
            times = times[arrived]
            selected = self.order[np.maximum.accumulate(arrived)]
        pos = np.searchsorted(times, query, side="left") - 1
        index = selected[pos.clip(min=0)]
        usable = pos >= 0
        if max_age is not None:
            usable &= query - self.event[index] <= _duration(max_age)
        return np.where(usable, index, -1)

    def compare(self, decision, *, max_age=None, delay):
        """Return counts and both index vectors. Only the measured vector can drive a fit."""
        query = _ticks(decision)
        actual = self.at(query, max_age=max_age)
        proxy = self.at(query, max_age=max_age, delay=_duration(delay))
        x, y = actual >= 0, proxy >= 0
        masks = {
            "same": x & (actual == proxy),
            "both_absent": ~x & ~y,
            "false_available": ~x & y,
            "missed": x & ~y,
            "different": x & y & (actual != proxy),
        }
        counts = {name: int(mask.sum()) for name, mask in masks.items()}
        counts["decisions"] = len(query)
        counts["premature"] = int((self.received[proxy[y]] >= query[y]).sum())
        return counts, actual, proxy


def bind(cmds):
    p = cmds.add_parser("visibility", help=__doc__)
    p.add_argument("data", type=Path, help="CSV for one stream of full observations")
    p.add_argument("queries", type=Path, help="CSV of decision timestamps")
    p.add_argument("--event", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--published")
    p.add_argument("--revision", help="Increasing revision or sequence number within an event")
    p.add_argument("--decision", required=True)
    p.add_argument("--max-age", type=int)
    p.add_argument(
        "--delay", type=int, required=True, help="Hypothetical receipt lag in clock units"
    )
    series = p.add_mutually_exclusive_group(required=True)
    series.add_argument("--key", help="Column naming the single stream in both CSV files")
    series.add_argument(
        "--single-stream", action="store_true", help="Files already contain one series"
    )


def main(a):
    import pandas as pd

    fields = [k for k in (a.event, a.receipt, a.published, a.revision, a.key) if k is not None]
    if len(set(fields)) != len(fields) or a.decision == a.key or not all(fields):
        raise ValueError("Use distinct columns for each input role")
    keys = [a.key] if a.key else []
    types = {a.key: "string"} if a.key else {}
    rows = pd.read_csv(a.data, usecols=fields, dtype=types)
    query = pd.read_csv(a.queries, usecols=[a.decision, *keys], dtype=types)
    if a.key:
        names = pd.concat([rows[a.key], query[a.key]])
        if names.isna().any() or names.nunique() != 1 or not names.iloc[0].strip():
            raise ValueError("Partition observations and decisions by a single matching key")
    feed = Stream(
        rows[a.event],
        rows[a.receipt],
        published=rows[a.published] if a.published else None,
        revision=rows[a.revision] if a.revision else None,
    )
    counts, _, _ = feed.compare(query[a.decision], max_age=a.max_age, delay=a.delay)
    result = dict(
        counts=counts,
        delay=a.delay,
        max_age=a.max_age,
        rows=len(rows),
        receipt_before_event=int((feed.received < feed.event).sum()),
        receipt_before_publication=int((feed.received < feed.release).sum())
        if a.published
        else None,
        publication_recorded=bool(a.published),
        rule="Strictly before decision, latest event then revision. Premature overlaps other counts.",
    )
    print(json.dumps(result, indent=2))
