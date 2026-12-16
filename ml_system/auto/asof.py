"""Keep only clock winners when aligning a large, unordered numeric stream."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def latest(files, cutoffs, *, clock, values, ties, batch_size=65536):
    """Return one row per distinct requested cutoff, indexed by cutoff.

    Use a single logical stream with nonnegative integer receipt times.
    Values are finite measurements. Ties at the latest timestamp must be
    explicitly pooled by mean or rejected. A rejected tie never revives a
    stale quote. No maximum age or business rule is assumed.
    """
    if isinstance(values, str):
        raise ValueError("Supply a list of numeric fields")
    fields = [clock, *values]
    if len(fields) < 2 or len(set(fields)) != len(fields) or "cutoff" in fields:
        raise ValueError("Provide unique clock and value names distinct from cutoff")
    if ties not in ("mean", "reject") or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Choose mean or reject for ties and a positive batch size")
    targets = np.asarray(cutoffs)
    if (
        targets.ndim != 1
        or not targets.size
        or targets.dtype.kind != "i"
        or targets.min() < 0
    ):
        raise ValueError("Expected nonnegative signed integer cutoff times")
    targets = np.unique(targets.astype("int64", copy=False))
    n = len(targets)
    # Bucket each observation into the first decision allowed to know it.
    best = np.full(n, -1, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    sums = np.zeros((n, len(fields) - 1), dtype=np.float64)
    seen = False
    for path in files:
        with pq.ParquetFile(path) as file:
            seen = True
            if not pa.types.is_signed_integer(file.schema_arrow.field(clock).type):
                raise ValueError(
                    "Supply signed integer receipt times in the cutoff unit"
                )
            for name in fields[1:]:
                dtype = file.schema_arrow.field(name).type
                if not (pa.types.is_floating(dtype) or pa.types.is_integer(dtype)):
                    raise ValueError("Expected integer or floating measurements")
            for batch in file.iter_batches(
                batch_size=batch_size, columns=fields, use_threads=False
            ):
                if batch[clock].null_count:
                    raise ValueError("Missing receipt time")
                t = batch[clock].to_numpy()
                if (t < 0).any():
                    raise ValueError("Negative receipt time")
                for name in fields[1:]:
                    if not np.isfinite(batch[name].to_numpy()).all():
                        raise ValueError("Supply finite numeric observations")
                idx = targets.searchsorted(t)
                take = idx < n
                if not take.any():
                    continue
                idx = idx[take]
                t = t[take]
                keys = np.unique(idx)
                before = best[keys]
                np.maximum.at(best, idx, t)
                reset = keys[before < best[keys]]
                counts[reset] = 0
                sums[reset] = 0
                win = t == best[idx]
                idx = idx[win]
                np.add.at(counts, idx, 1)
                for j, name in enumerate(fields[1:]):
                    a = batch[name].to_numpy()[take][win].astype(np.float64)
                    np.add.at(sums[:, j], idx, a)
    if not seen:
        raise ValueError("No input files")
    # Carry the last observed bucket through gaps, including ambiguous ties.
    last = np.maximum.accumulate(np.where(counts > 0, np.arange(n), -1))
    ok = last >= 0
    if ties == "reject":
        ok &= counts[last] == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        sums /= counts[:, None]
    data = sums[last]
    data[~ok] = np.nan
    result = pd.DataFrame(
        data, index=pd.Index(targets, name="cutoff"), columns=fields[1:]
    )
    result[clock] = pd.arrays.IntegerArray(best[last], ~ok)
    return result
