"""Audit per-source fixed lags on the previous eight local snapshot files."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import evaluate as panel
from ml_system.auto import visibility
from ml_system.auto.seal import sha

ROOT = Path(__file__).parent
DAY = 86_400_000_000
AGE = 300_000
STEP = 10_000_000
COLUMNS = ["timestamp", "local_timestamp", "bids[0].price", "asks[0].price"]


def reference(e, r, grid):
    index = np.minimum(e.searchsorted(grid), r.searchsorted(grid)) - 1
    return np.where((index >= 0) & (grid - e[index.clip(min=0)] <= AGE), index, -1)


def inspect(path, date, lags):
    frame = pd.read_csv(path, usecols=COLUMNS)
    e, r, bid, ask = (frame[k].to_numpy() for k in COLUMNS)
    if np.any(e[1:] < e[:-1]) or np.any(r[1:] < r[:-1]) or np.any(r < e):
        raise ValueError("This reference requires ordered clocks and nonnegative gaps")
    if not np.isfinite(bid + ask).all() or not (bid > 0).all() or not (ask > bid).all():
        raise ValueError("Bad prices")
    if lags is None:
        delay = np.sort(r - e)
        return {
            "zero": 0,
            "median": int(delay[(len(delay) - 1) // 2]),
            "p99": int(delay[(len(delay) * 99 - 1) // 100]),
        }
    first = int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000
    grid = np.arange(first, first + DAY, STEP, dtype=np.int64)
    stream = visibility.Stream(e, r, revision=np.arange(len(e), dtype=np.int64))
    measured = reference(e, r, grid)
    by_lag = {}
    for method, lag in lags.items():
        counts, actual, proxy = stream.compare(grid, delay=lag, max_age=AGE)
        np.testing.assert_array_equal(actual, measured)
        np.testing.assert_array_equal(proxy, reference(e, e + lag, grid))
        both = (actual >= 0) & (proxy >= 0)
        x, y = actual[both], proxy[both]
        counts["price_changed"] = int(((bid[x] != bid[y]) | (ask[x] != ask[y])).sum())
        by_lag[method] = counts
    return by_lag


def summarize(rows):
    expected = {s + "_" + d for s in panel.SYMBOLS for d in panel.DATES[1:]}
    if set(rows) != expected:
        raise ValueError("Missing or unexpected series")
    pooled = {}
    for method in ("zero", "median", "p99"):
        for record in rows.values():
            if set(record) != {"zero", "median", "p99"}:
                raise ValueError("Incomplete delay comparisons")
            row = record[method]
            groups = {"same", "different", "missed", "false_available", "both_absent"}
            if set(row) != groups | {"premature", "decisions", "price_changed"} or any(
                type(v) is not int or v < 0 for v in row.values()
            ):
                raise ValueError("Invalid counts")
            if sum(row[k] for k in groups) != row["decisions"] or row["decisions"] != DAY // STEP:
                raise ValueError("Missing decisions")
            if row["price_changed"] > row["different"] or not (
                row["false_available"]
                <= row["premature"]
                <= row["false_available"] + row["different"]
            ):
                raise ValueError("Inconsistent overlapping counts")
            for key, value in row.items():
                dest = pooled.setdefault(method, {})
                dest[key] = dest.get(key, 0) + value
    return pooled


def replay(folder):
    lags, rows = {}, {}
    for symbol, date, filename in panel.inputs(folder, download=False):
        result = inspect(folder / filename, date, lags.get(symbol))
        if date == panel.DATES[0]:
            lags[symbol] = result
        else:
            rows[symbol + "_" + date] = result
    return {"lag_us": lags, "files": rows, "pooled": summarize(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    files = [
        ROOT / "PROTOCOL.md",
        Path(__file__),
        Path(visibility.__file__),
        ROOT.parent / "files.sha256",
        Path(panel.__file__),
    ]
    source = {str(f.parent.name + "/" + f.name): sha(f) for f in files}
    if args.folder:
        print(json.dumps(dict(source=source, **replay(args.folder)), indent=2, sort_keys=True))
    else:
        saved = json.loads((ROOT / "results.json").read_text())
        if saved["source"] != source or summarize(saved["files"]) != saved["pooled"]:
            raise ValueError("Source or aggregate changed. Recompute from the original files.")
        print(json.dumps(saved["pooled"], indent=2))


if __name__ == "__main__":
    main()
