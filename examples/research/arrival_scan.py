"""Count delay bands from two UTC millisecond clocks in independent Parquet files."""

from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ml_system.auto.seal import encode, sha
from ml_system.auto.shards import map_files


FIELDS = ["timestamp", "timestamp_received", "event_type"]
BANDS = ["negative", "0_500", "501_1000", "1001_5000", "5001_300000", "over_300000"]


def _counts(lag):
    n = [int((lag <= limit).sum()) for limit in (-1, 500, 1000, 5000, 300000)]
    return dict(zip(BANDS, np.diff([0, *n, len(lag)]).tolist()))


def scan(source, output):
    file = pq.ParquetFile(source)
    for name in FIELDS[:2]:
        if file.schema_arrow.field(name).type != pa.timestamp("ms", tz="UTC"):
            raise ValueError(f"{name} must be a UTC timestamp in milliseconds")
    stats = dict(
        rows=0, missing_clocks=0, all=_counts(np.array([])), book=_counts(np.array([]))
    )
    for batch in file.iter_batches(batch_size=65536, columns=FIELDS, use_threads=False):
        stats["rows"] += len(batch)
        lag = pc.subtract_checked(batch["timestamp_received"], batch["timestamp"])
        stats["missing_clocks"] += lag.null_count
        books = pc.equal(batch["event_type"], "book")
        for key, values in (("all", lag), ("book", pc.filter(lag, books))):
            a = values.drop_null().cast(pa.int64()).to_numpy()
            for band, count in _counts(a).items():
                stats[key][band] += count
    if sum(stats["all"].values()) + stats["missing_clocks"] != file.metadata.num_rows:
        raise ValueError("Incomplete scan")
    output.write_bytes(encode(stats))
    return stats


def unique(paths):
    """Treat basenames as partition IDs. A conflicting copy requires investigation."""
    files = {}
    for path in paths:
        path = Path(path)
        if path.name in files:
            if sha(files[path.name]) != sha(path):
                raise ValueError(f"Different content for {path.name}")
            continue
        files[path.name] = path
    return files


def audit(paths, directory, reserve_bytes=0):
    recipe = dict(program=sha(__file__), arrow=pa.__version__, numpy=np.__version__)
    for part in map_files(
        unique(paths), directory, scan, recipe=recipe, reserve_bytes=reserve_bytes
    ):
        yield dict(
            key=part.key, reused=part.reused, **json.loads(part.file.read_bytes())
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    for row in audit(sorted(args.input.rglob("*.parquet")), args.cache):
        print(json.dumps(row), flush=True)
