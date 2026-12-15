"""Causal join of signed, delayed trades to a single instrument's depth snapshots."""

import numpy as np
import pandas as pd


def incremental(book, tape, *, lag_ms, start_ms, stop_ms):
    """The input tape covers [start_ms, stop_ms). Return newly observable quantity per snapshot."""
    if any(type(x) is not int for x in (lag_ms, start_ms, stop_ms)) or not (
        0 <= lag_ms <= 2**52 and 0 <= start_ms < stop_ms <= 2**52
    ):
        raise ValueError("Supply the nonnegative delay and the coverage interval in integer milliseconds")
    if len(book) < 2 or not len(tape) or "signed_volume" in book:
        raise ValueError("Provide raw depth and a nonempty, independently verified trade tape")
    for frame, field in ((book, "ms"), (tape, "transact_time")):
        v = frame[field]
        if not pd.api.types.is_integer_dtype(v) or v.isna().any() or not v.between(0, 2**52).all():
            raise ValueError("Invalid millisecond timestamps")
    clock = book.ms.to_numpy(dtype=np.int64)
    t = tape.transact_time.to_numpy(dtype=np.int64)
    q = tape.quantity.to_numpy(dtype=float)
    maker = tape.is_buyer_maker
    if not pd.api.types.is_bool_dtype(maker) or maker.isna().any():
        raise ValueError("Maker flag must be boolean")
    if not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError("Trade quantities must be positive and finite")
    if np.any(np.diff(t) < 0) or np.any(np.diff(clock) <= 0):
        raise ValueError("Supply an ordered trade tape and unique book clocks")
    if "agg_trade_id" in tape:
        ids = tape.agg_trade_id
        if (
            not pd.api.types.is_integer_dtype(ids)
            or ids.isna().any()
            or not (np.diff(ids.to_numpy(dtype=np.int64)) == 1).all()
        ):
            raise ValueError("Duplicate or missing aggregate trade IDs")
    cutoff = clock - lag_ms
    if min(cutoff[0], t[0]) < start_ms or max(cutoff[-1], t[-1]) >= stop_ms:
        raise ValueError("Quote cutoff or trade outside verified tape coverage")
    # Inclusive as-of lookup. The next trade is never used to set a feature or a threshold.
    index = np.searchsorted(t, cutoff, side="right")
    signed = np.where(maker.to_numpy(dtype=bool), -q, q)
    total = np.concatenate(([0.0], np.cumsum(signed)))
    volume = np.diff(total[index], prepend=0.0)
    reset = book.segment.ne(book.segment.shift()) | book.session.ne(book.session.shift())
    volume[reset.to_numpy(dtype=bool, na_value=True)] = 0.0
    if not np.isfinite(volume).all():
        raise ValueError("Nonfinite volume after aggregation")
    return volume
