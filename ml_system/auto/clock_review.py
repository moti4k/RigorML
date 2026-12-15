"""Audit event, receipt and optional parent timestamps before trusting an external source."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd


def chunks(path, names, key=None):
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Provide separate event, receipt and key fields")
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        yield from (
            batch.to_pandas()
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=131072, columns=names, use_threads=False
            )
        )
    else:
        yield from pd.read_csv(
            path, usecols=names, chunksize=131072, dtype={key: "string"} if key else None
        )


def clock(frame, name):
    x = frame[name].to_numpy()
    if x.dtype.kind != "i" or np.any(x < 0):
        raise ValueError("Use full nonnegative signed integer clocks in matching units")
    return x.astype(np.int64, copy=False)


def intervals(hist, n):
    if hist is None:
        return None
    keys = sorted(hist)
    cdf = np.cumsum([hist[k] for k in keys])
    out = []
    for q in (0.01, 0.5, 0.99):
        h = q * (n - 1)
        lo, hi = np.searchsorted(cdf, [int(h), int(np.ceil(h))], side="right")
        out.append(keys[lo] + (keys[hi] - keys[lo]) * (h - int(h)))
    return out


def review(path, event, receipt, *, anchor=None, key=None, anchor_time=None):
    """Count every clock inversion. Bound memory by read batch, histogram and anchor count."""
    if any(a is not None for a in (key, anchor, anchor_time)) and not all(
        (key, anchor, anchor_time)
    ):
        raise ValueError("Specify anchor, key and anchor time together")
    mapping = {}
    if anchor:
        for part in chunks(anchor, [key, anchor_time], key):
            if len(mapping) + len(part) > 500000:
                raise ValueError("Partition into at most 500,000 anchors per audit")
            if part[key].isna().any():
                raise ValueError("Missing anchor key")
            for k, t in zip(part[key], clock(part, anchor_time)):
                if k in mapping:
                    raise ValueError("Duplicate anchor key")
                mapping[k] = int(t)
    counts = np.zeros(3, dtype=np.int64)
    hist = Counter()
    matched = equal = 0
    lookup = pd.Series(mapping, dtype="int64") if mapping else None
    for part in chunks(path, [event, receipt] + ([key] if key else []), key):
        r = clock(part, receipt)
        delta = r - clock(part, event)
        counts += np.bincount(np.sign(delta).astype(int) + 1, minlength=3)
        if hist is not None:
            v, n = np.unique(delta, return_counts=True)
            hist.update(dict(zip(v.tolist(), n.tolist())))
            if len(hist) > 250000:
                hist = None
        if lookup is not None:
            # Avoid float conversion when joining nanosecond clocks with missing parents.
            indices = lookup.index.get_indexer(part[key])
            ok = indices >= 0
            matched += int(ok.sum())
            equal += int((lookup.to_numpy()[indices[ok]] == r[ok]).sum())
    n = int(counts.sum())
    if not n:
        raise ValueError("Empty feed")
    issues = []
    if counts[0]:
        issues.append("Receipt precedes event. Verify time bases, units and upstream semantics.")
    if anchor:
        if matched != n:
            issues.append("Some records have no matching anchor.")
        if equal and equal == matched:
            issues.append(
                "All matched receipts repeat their parent clock. Request per-event arrival logs."
            )
    return dict(
        rows=n,
        earlier=int(counts[0]),
        equal=int(counts[1]),
        later=int(counts[2]),
        receipt_minus_event_p01_p50_p99=intervals(hist, n),
        anchor=dict(matched=matched, same_time=equal) if anchor else None,
        issues=issues,
        status="investigate" if issues else "order_consistent",
        limit="No clock correction or latency certification. Quantiles omitted beyond 250,000 distinct gaps.",
    )


def bind(cmds):
    p = cmds.add_parser(
        "clocks", help="Scan event and receipt fields for clock inversions and reused parent times"
    )
    p.add_argument("data", type=Path)
    p.add_argument("--event", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--anchor", type=Path)
    p.add_argument("--key")
    p.add_argument("--anchor-time")


def main(a):
    print(
        json.dumps(
            review(
                a.data, a.event, a.receipt, anchor=a.anchor, key=a.key, anchor_time=a.anchor_time
            ),
            indent=2,
            allow_nan=False,
        )
    )
