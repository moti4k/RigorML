"""Reduce independent UTC files of five-minute binary markets to delayed clock panels.

Columns start (epoch seconds), ts (local receipt milliseconds), asset (one
token per market), b/a (best prices), bs/az (best quantities), bd/ad
(depth over five levels). All clocks are offsets from the market open.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from ml_system.auto.seal import sha
from ml_system.auto.shards import map_files


FIELDS = ["b", "a", "bs", "az", "bd", "ad"]
CLOCKS = {
    "lag": -1000,
    "obs": 0,
    "in": 500,
    "out": 5500,
    "slow_in": 1000,
    "slow_out": 6000,
}


def panel(x):
    for col in ("start", "ts"):
        if not pd.api.types.is_integer_dtype(x[col]) or x[col].isna().any():
            raise ValueError("Integer seconds and milliseconds required")
    if x.empty or x.asset.isna().any() or x.groupby("start").asset.nunique().max() != 1:
        raise ValueError("Supply exactly one asset per market")
    starts = np.sort(x.start.unique().astype("int64"))
    if (starts < 0).any() or (starts > 2**40).any() or (starts % 300).any():
        raise ValueError("Expected five-minute market boundaries")
    elapsed = x.ts.astype("int64") - x.start.astype("int64") * 1000
    if not elapsed.between(0, 299999).all():
        raise ValueError("Quotes must belong to their market")
    n = len(x)
    # A conflict at one timestamp blocks the quote until a new message.
    x = x.drop_duplicates(["ts", *FIELDS]).sort_values("ts", kind="stable")
    conflict = x.ts.duplicated(keep=False)
    valid = (
        ~conflict
        & np.isfinite(x[FIELDS]).all(axis=1)
        & (x.b > 0)
        & (x.b < x.a)
        & (x.a < 1)
        & (x.bs > 0)
        & (x.az > 0)
        & (x.bd >= x.bs)
        & (x.ad >= x.az)
    )
    ts = x.ts.to_numpy(dtype="int64")
    market = np.repeat(starts, 29)
    offset = np.tile(np.arange(10000, 300000, 10000), len(starts))
    data = {"start": market, "offset": offset}
    for clock, shift in CLOCKS.items():
        cutoff = market * 1000 + offset + shift
        idx = ts.searchsorted(cutoff, side="right") - 1
        age = cutoff - ts[idx]
        ok = (
            (idx >= 0)
            & (age <= 500)
            & valid.to_numpy()[idx]
            & (x.start.to_numpy()[idx] == market)
        )
        data[clock + "_age"] = np.where(ok, age, np.nan)
        for col in FIELDS if clock in ("obs", "lag") else FIELDS[:4]:
            data[clock + "_" + col] = np.where(
                ok, x[col].to_numpy(dtype=float)[idx], np.nan
            )
    stats = dict(
        rows=n,
        unique_rows=len(x),
        conflicting_ms=int(x.ts[conflict].nunique()),
        markets=len(starts),
        decisions=len(offset),
    )
    return pd.DataFrame(data), stats


def reduce_day(source, output):
    day = pd.Timestamp(source.stem, tz="UTC").timestamp()
    x = (
        pq.ParquetFile(source)
        .read(columns=["start", "ts", "asset", *FIELDS], use_threads=False)
        .to_pandas()
    )
    if not x.start.between(day, day + 86399).all():
        raise ValueError("Expected one UTC day per file, named YYYYMMDD.parquet")
    y, stats = panel(x)
    y.to_parquet(output, index=False, engine="pyarrow")
    return stats


def build(root, cache, reserve_bytes):
    files = {f.stem: f for f in Path(root).glob("[0-9]" * 8 + ".parquet")}
    recipe = dict(
        program=sha(__file__),
        pandas=pd.__version__,
        numpy=np.__version__,
        arrow=pyarrow.__version__,
    )
    for part in map_files(
        files, cache, reduce_day, recipe=recipe, reserve_bytes=reserve_bytes
    ):
        print(
            json.dumps(
                dict(
                    day=part.key,
                    file=str(part.file),
                    reused=part.reused,
                    **part.receipt,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--reserve-bytes", type=int, default=0)
    args = parser.parse_args()
    build(args.input, args.cache, args.reserve_bytes)
