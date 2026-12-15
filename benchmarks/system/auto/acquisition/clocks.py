"""Compare archived timestamps without estimating a physical latency or adjusting the clocks."""

from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

from ml_system.auto.seal import save, sha
from .updates import stamp


def clock_summary(path):
    counts = np.zeros(3, dtype=np.int64)
    by_hour = {}
    names = ["platform_timestamp_ms", "collected_at_ms"]
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=131072, columns=names, use_threads=False
    ):
        if any(batch.column(k).null_count for k in names):
            raise ValueError("Missing clock")
        e, r = [batch.column(k).to_numpy() for k in names]
        if e.dtype.kind != "i" or r.dtype.kind != "i" or np.any(e < 0) or np.any(r < 0):
            raise ValueError("Use integer UTC milliseconds")
        diff = r - e
        counts += np.bincount(np.sign(diff).astype(int) + 1, minlength=3)
        hours = e // 3600000
        for h in np.unique(hours):
            by_hour.setdefault(int(h), []).append(diff[hours == h])
    hourly = [np.concatenate(by_hour[h]) for h in sorted(by_hour)]
    if not hourly:
        raise ValueError("Empty feed")
    quantiles = [0.01, 0.5, 0.99]

    def q(x):
        return np.quantile(x, quantiles).tolist()

    return dict(
        rows=int(counts.sum()),
        earlier=int(counts[0]),
        equal=int(counts[1]),
        later=int(counts[2]),
        quantiles=quantiles,
        ms=q(np.concatenate(hourly)),
        utc_hour={str(h): dict(rows=len(v), ms=q(v)) for h, v in zip(sorted(by_hour), hourly)},
    )


def report(raw, out):
    inputs = stamp(raw)
    summaries = {k: clock_summary(raw / (k + ".parquet")) for k in ["trades", "deltas"]}
    return save(
        out,
        dict(
            source=inputs,
            code=sha(__file__),
            summary=summaries,
            units="archived collected_at_ms minus platform_timestamp_ms, grouped by platform hour",
        ),
    )


if __name__ == "__main__":
    print(report(*map(Path, sys.argv[1:])))
