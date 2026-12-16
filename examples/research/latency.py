"""Separate changes in coverage, entry and exit for a frozen midpoint forecast.

Use quote_parts panels and a private Parquet of forecasts on ALL decisions
with obs and lag, including decisions for which outcomes are missing. Run
on one predeclared date range per call. No trades or policy selection.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from examples.research.paired_quotes import entries
from ml_system.auto.seal import sha

KEYS = ["start", "offset"]


def align(panel, predictions):
    eligible = panel.obs_age.notna() & panel.lag_age.notna()
    if panel.duplicated(KEYS).any() or panel[KEYS].isna().any().any():
        raise ValueError("Invalid decision keys")
    data = panel[eligible].merge(
        predictions, on=KEYS, how="outer", validate="one_to_one", indicator=True
    )
    if not data._merge.eq("both").all() or not np.isfinite(data.forecast).all():
        raise ValueError("Require one finite prediction for every eligible decision")
    return data


def daily(data, size):
    """Return additive sums. Future availability may only filter diagnostics."""
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Invalid size")
    p = data.forecast.to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Invalid prediction")
    books = {}
    for clock in ("in", "out", "slow_in", "slow_out"):
        age, bid, ask, bs, az = (
            data[f"{clock}_{k}"].to_numpy(dtype=float)
            for k in ("age", "b", "a", "bs", "az")
        )
        valid = (
            np.isfinite([age, bid, ask, bs, az]).all(axis=0)
            & (age >= 0)
            & (age <= 500)
            & (bid > 0)
            & (bid < ask)
            & (ask < 1)
            & (bs > 0)
            & (az > 0)
        )
        books[clock] = np.where(valid, (bid + ask) / 2, np.nan), bid, ask, bs, az

    a, b, c, d = (books[k][0] for k in ("in", "out", "slow_in", "slow_out"))
    fast = np.isfinite(b - a)
    slow = np.isfinite(d - c)
    both = fast & slow
    out = dict(
        eligible=len(p),
        fast=int(fast.sum()),
        slow=int(slow.sum()),
        common=int(both.sum()),
        neither=int((~(fast | slow)).sum()),
    )

    def gain(y, mask):
        return float((2 * p[mask] * y[mask] - p[mask] ** 2).sum())

    # Store only the two sums needed to fit or evaluate a zero-intercept slope.
    for prefix, mask in (("slow", slow), ("common", both)):
        out[prefix + "_xy"] = float((p[mask] * (d - c)[mask]).sum())
        out[prefix + "_xx"] = float((p[mask] ** 2).sum())
    out["fast_all_gain"] = gain(b - a, fast)
    out["slow_all_gain"] = gain(d - c, slow)
    out["fast_gain"] = gain(b - a, both)
    out["fixed_exit_gain"] = gain(b - c, both)
    out["slow_gain"] = gain(d - c, both)
    out["entry_loss"] = float((2 * p[both] * (c - a)[both]).sum())
    out["exit_loss"] = float((2 * p[both] * (b - d)[both]).sum())
    out["total_loss"] = out["fast_gain"] - out["slow_gain"]

    # Direction is fixed before checking any future price or quantity.
    buy = p > 0
    ok = both & (p != 0)
    prices = {}
    for clock, (_, bid, ask, bs, az) in books.items():
        take_ask = buy if clock.endswith("in") else ~buy
        ok &= np.where(take_ask, az, bs) >= size
        prices[clock] = np.where(take_ask, ask, bid)
    out["visible"] = int(ok.sum())
    side = np.sign(p[ok])
    for name, start, end in (
        ("fast", "in", "out"),
        ("fixed_exit", "slow_in", "out"),
        ("slow", "slow_in", "slow_out"),
    ):
        out[name + "_mid_move"] = float(
            (side * (books[end][0][ok] - books[start][0][ok])).sum()
        )
        out[name + "_quoted_move"] = float(
            (side * (prices[end][ok] - prices[start][ok])).sum()
        )
    return out


def summarize(days):
    rows = pd.DataFrame.from_records(list(days.values()))
    if rows.empty or not rows.common.sum():
        raise ValueError("No comparable quotes")
    counts = ["eligible", "fast", "slow", "common", "neither", "visible"]
    report = {key: int(rows[key].sum()) for key in counts}
    for key in rows.columns.difference(counts):
        if key.endswith(("_xx", "_xy")):
            continue
        n = (
            "visible"
            if key.endswith("_move")
            else key.split("_")[0]
            if key.endswith("_all_gain")
            else "common"
        )
        report[key] = float(rows[key].sum() / report[n]) if report[n] else None
    report["coverage_difference"] = (
        report["fast_all_gain"] - report["slow_all_gain"] - report["total_loss"]
    )
    subset = rows[rows.common > 0]
    report["days_with_pairs"] = len(subset)
    if len(subset) >= 2:
        n = subset.common.to_numpy()
        for key in ("entry_loss", "exit_loss", "total_loss"):
            x = subset[key].to_numpy()
            rng = np.random.default_rng(1160)
            draws = np.empty(10000)
            for batch in np.split(draws, 40):
                idx = rng.integers(len(subset), size=(len(batch), len(subset)))
                batch[:] = x[idx].sum(1) / n[idx].sum(1)
            loo = (x.sum() - x) / (n.sum() - n)
            report[key + "_by_day"] = dict(
                positive=int((x > 0).sum()),
                interval=np.quantile(draws, [0.025, 0.975]).tolist(),
                leave_one_out=[float(loo.min()), float(loo.max())],
            )
    return report


def calibrate(earlier, later):
    """Fit once on all available earlier slow labels. No access to later labels at fit."""
    if not earlier or not later or max(earlier) >= min(later):
        raise ValueError("Calibration must end before evaluation")
    xx = sum(day["slow_xx"] for day in earlier.values())
    if not np.isfinite(xx) or xx <= 0:
        raise ValueError("No usable forecast variation for calibration")
    beta = sum(day["slow_xy"] for day in earlier.values()) / xx
    out = dict(
        slope=beta,
        calibration_rows=sum(d["slow"] for d in earlier.values()),
        first=min(earlier),
        last=max(earlier),
        dates=sorted(earlier),
    )
    for group in ("common", "slow"):
        n = sum(day[group] for day in later.values())
        if not n:
            raise ValueError("No comparable outcomes")
        x = sum(day[group + "_xx"] for day in later.values())
        y = sum(day[group + "_xy"] for day in later.values())
        gain = (2 * beta * y - beta**2 * x) / n
        out[group] = dict(rows=n, gain=gain, improvement=gain - (2 * y - x) / n)
    return out


def run(manifest, forecasts, digest, column, first, last, size, calibrate_from=None):
    if sha(forecasts) != digest or column in KEYS:
        raise ValueError("Check frozen forecast digest and column")
    days = {}
    paths = entries(manifest)
    if first not in paths or last not in paths or first > last:
        raise ValueError("Require observed range endpoints in YYYYMMDD")
    start = first if calibrate_from is None else calibrate_from
    if calibrate_from is not None and (start not in paths or start >= first):
        raise ValueError("Choose an observed calibration start before evaluation")
    # Check for extra forecast dates even when the corresponding partition is missing.
    covered = set()
    for batch in pq.ParquetFile(forecasts).iter_batches(columns=["start", "offset"]):
        keys = batch.to_pandas()
        if keys.isna().any().any() or not all(
            pd.api.types.is_integer_dtype(keys[k]) for k in KEYS
        ):
            raise ValueError("Integer decision keys required")
        stamps = pd.to_datetime(keys.start.unique(), unit="s", utc=True).strftime(
            "%Y%m%d"
        )
        covered.update(day for day in stamps if start <= day <= last)
    if not covered.issubset(paths):
        raise ValueError("Forecast date without panel")
    earlier = {}
    for day, (file, expected) in sorted(paths.items()):
        if not start <= day <= last:
            continue
        if sha(file) != expected:
            raise ValueError("Panel digest mismatch")
        panel = pd.read_parquet(file)
        if (
            panel.empty
            or not pd.to_datetime(panel.start, unit="s", utc=True)
            .dt.strftime("%Y%m%d")
            .eq(day)
            .all()
        ):
            raise ValueError("Wrong day or empty partition")
        lo = int(pd.Timestamp(day, tz="UTC").timestamp())
        pred = pd.read_parquet(
            forecasts,
            columns=KEYS + [column],
            engine="pyarrow",
            filters=[("start", ">=", lo), ("start", "<", lo + 86400)],
        ).rename(columns={column: "forecast"})
        data = align(panel, pred)
        group = earlier if day < first else days
        group[day] = daily(data, size)
    result = dict(
        summary=summarize(days),
        daily_sums=days,
        forecasts=digest,
        size=size,
        manifest=sha(manifest),
        column=column,
    )
    if earlier:
        result["calibration"] = calibrate(earlier, days)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("forecasts", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--column", default="forecast")
    parser.add_argument("--first", required=True)
    parser.add_argument("--last", required=True)
    parser.add_argument("--calibrate-from")
    parser.add_argument("--size", type=float, default=5)
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
