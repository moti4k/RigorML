"""Cross-section ablations on two separate groups of observations."""

from itertools import combinations
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .study import HERE, TEST, brier, factor, forecast, seal


def june(root, year):
    files = json.loads((HERE / "june.json").read_bytes())
    epoch = int(pd.Timestamp(f"{year}-06-01", tz="UTC").timestamp())
    units = 1000 if year < 2025 else 1000000
    clocks = (epoch + np.arange(720) * 3600) * units
    out = []
    for symbol in factor.SYMBOLS:
        key = f"{symbol}USDT-1h-{year}-06.zip"
        if seal.sha(root / key) != files[key]["sha256"]:
            raise ValueError("Changed file " + key)
        with ZipFile(root / key) as z, z.open(key[:-4] + ".csv") as f:
            frame = pd.read_csv(f, header=None)
        if not (
            np.array_equal(frame[0], clocks)
            and np.array_equal(frame[6], clocks + 3600 * units - 1)
        ):
            raise ValueError("Changed grid")
        x = frame[[1, 4, 5]].to_numpy(float)
        if not np.isfinite(x).all() or x.min() <= 0:
            raise ValueError("Invalid input")
        out.append(x)
    return np.stack(out, axis=1)


def study(a):
    x = np.log(a[:, :, 1] / a[:, :, 0])
    returns = a[3:, :, 0] / a[2:-1, :, 0] - 1
    y = (returns > np.median(returns, axis=1, keepdims=True)).astype(int)

    def score(mean):
        feats = x[:, :, None] if mean is None else np.stack((x, x - mean), axis=-1)
        return brier(forecast(feats, y), y[TEST])

    mean = x.mean(axis=1, keepdims=True)
    full = score(mean)
    subsets = [
        score(x[:, c].mean(axis=1, keepdims=True)) for c in combinations(range(10), 3)
    ]
    return dict(
        raw=score(None),
        full=full,
        first=subsets[0],
        average=float(np.mean(subsets)),
        subset_count=len(subsets),
        subsets_better=sum(s < full for s in subsets),
        delayed=score(np.vstack([[[0.0]], mean[:-1]])),
        median=score(np.median(x, axis=1, keepdims=True)),
        others=score((10 * mean - x) / 9),
        subset_briers=subsets,
    )


def summary(rows):
    gain = {
        k: float(np.mean([r[k] - r["full"] for r in rows.values()]))
        for k in ["raw", "first", "average", "median", "delayed", "others"]
    }
    wins = sum(r["full"] < min(r["raw"], r["average"]) for r in rows.values())
    return dict(
        full_reductions=gain,
        months_both=wins,
        revisit=bool(wins >= 3 and min(gain["raw"], gain["average"]) > 0),
    )


def run(folder, sept):
    original = json.loads((HERE / "results.json").read_bytes())
    records = json.loads((HERE.parent / "factor/files.json").read_bytes())
    results = {}
    for month in ["June", "September"]:
        rows = {}
        for year in factor.YEARS:
            a = (
                june(folder, year)
                if month == "June"
                else factor.read(sept, records, year)
            )
            result = study(a)
            if month == "September":
                ref = original["months"][str(year)]["brier"]
                for key, prior in [
                    ("full", "full_peer"),
                    ("first", "partial_peer"),
                    ("raw", "raw"),
                ]:
                    if abs(result[key] - ref[prior]) > 1e-12:
                        raise ValueError("Mismatch against earlier replay")
            rows[str(year)] = result
        results[month] = dict(rows=rows, **summary(rows))
    return dict(
        protocol=seal.sha(HERE / "PEERS.md"),
        inputs=seal.sha(HERE / "june.json"),
        **results,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(seal.encode(run(*map(Path, sys.argv[1:]))).decode().strip())
