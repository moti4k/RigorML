"""Bounded chronological merge for the single-instrument signed-volume contract."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FIELDS = {"quantity", "transact_time", "is_buyer_maker"}
BATCH = 100_000


def batches(path):
    if Path(path).suffix == ".parquet":
        with pq.ParquetFile(path) as source:
            names = source.schema_arrow.names
            if len(names) != len(set(names)) or not FIELDS.issubset(names):
                raise ValueError("Check trade columns")
            columns = sorted((FIELDS | {"agg_trade_id"}).intersection(names))
            for batch in source.iter_batches(
                batch_size=BATCH, columns=columns, use_threads=False
            ):
                yield batch.to_pandas()
    else:
        with pd.read_csv(path, chunksize=BATCH) as source:
            yield from source


def _clock(values):
    if (
        not pd.api.types.is_integer_dtype(values)
        or values.isna().any()
        or not values.between(0, 2**52).all()
    ):
        raise ValueError("Invalid millisecond timestamps")
    return values.to_numpy(dtype=np.int64)


def _blocks(parts, start, stop):
    """Keep the original cumulative addition order, even at a batch boundary."""
    last_time = last_id = None
    carry = 0.0
    for frame in parts:
        if not FIELDS.issubset(frame):
            raise ValueError(
                "Supply the transaction timestamp, size and boolean buyer maker flag"
            )
        if frame.empty:
            continue
        t = _clock(frame.transact_time)
        if t[0] < start or t[-1] >= stop:
            raise ValueError("Trade outside verified tape coverage")
        if (last_time is not None and t[0] < last_time) or (np.diff(t) < 0).any():
            raise ValueError("Supply an ordered trade tape")
        last_time = t[-1]
        if "agg_trade_id" in frame:
            ids = frame.agg_trade_id
            if (
                not pd.api.types.is_integer_dtype(ids)
                or ids.isna().any()
                or not ids.between(0, 2**63 - 1).all()
            ):
                raise ValueError("Invalid trade IDs")
            values = ids.to_numpy(dtype=np.int64)
            if (last_id is not None and int(values[0]) != last_id + 1) or not (
                np.diff(values) == 1
            ).all():
                raise ValueError("Duplicate or missing aggregate trade IDs")
            last_id = int(values[-1])
        q = frame.quantity.to_numpy(dtype=float)
        maker = frame.is_buyer_maker
        if not pd.api.types.is_bool_dtype(maker) or maker.isna().any():
            raise ValueError("Maker flag must be boolean")
        if not np.isfinite(q).all() or np.any(q <= 0):
            raise ValueError("Trade quantities must be positive and finite")
        total = np.empty(len(q) + 1)
        total[0] = carry
        total[1:] = np.where(maker.to_numpy(dtype=bool), -q, q)
        np.cumsum(total, out=total)
        if not np.isfinite(total).all():
            raise ValueError("Nonfinite volume after aggregation")
        carry = total[-1]
        yield t, total


def align(sessions, parts, *, lag_ms, start_ms, stop_ms):
    """Yield every depth session once. Exhaust this iterator to validate the tape tail."""
    if any(type(x) is not int for x in (lag_ms, start_ms, stop_ms)) or not (
        0 <= lag_ms <= 2**52 and 0 <= start_ms < stop_ms <= 2**52
    ):
        raise ValueError(
            "Supply nonnegative delay and coverage in integer milliseconds"
        )
    blocks = _blocks(parts, start_ms, stop_ms)
    block = next(blocks, None)
    if block is None:
        raise ValueError("Empty trade tape")
    carry = 0.0
    previous = None
    for book in sessions:
        if len(book) < 2 or "signed_volume" in book:
            raise ValueError("Provide raw depth with at least two rows per session")
        cutoff = _clock(book.ms) - lag_ms
        if cutoff[0] < start_ms or cutoff[-1] >= stop_ms:
            raise ValueError("Quote cutoff outside verified tape coverage")
        if (np.diff(cutoff) <= 0).any() or (
            previous is not None and cutoff[0] <= previous
        ):
            raise ValueError("Supply unique ordered book clocks")
        previous = cutoff[-1]
        levels = np.empty(len(cutoff))
        i = 0
        while i < len(cutoff):
            if block is None:
                levels[i:] = carry
                break
            t, total = block
            # A trade at t[-1] can have siblings with that exact time in the next block.
            j = cutoff.searchsorted(t[-1], side="left")
            levels[i:j] = total[t.searchsorted(cutoff[i:j], side="right")]
            if j == len(cutoff):
                break
            carry = total[-1]
            block = next(blocks, None)
            i = j
        volume = np.diff(levels, prepend=0.0)
        reset = book.segment.ne(book.segment.shift()) | book.session.ne(
            book.session.shift()
        )
        volume[reset.to_numpy(dtype=bool, na_value=True)] = 0
        if not np.isfinite(volume).all():
            raise ValueError("Nonfinite volume after aggregation")
        book["signed_volume"] = volume
        yield book
    for _ in blocks:
        pass
