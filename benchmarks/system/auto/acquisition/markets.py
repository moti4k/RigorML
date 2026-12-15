"""One-day point-in-time comparison on public Marketlens data. See MARKETS.md."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ml_system.auto.seal import load, save, sha


HERE = Path(__file__).parent
FILES = {
    "markets": "5bc119e26a3184968a518b624fb639e4e15d0c0d5f0a9b9ea714c6a4cf76dfd1",
    "snapshots": "df6614d7b958a2f0a7980c2547359c8ca5b5aa1b2986ba60ce9db46c5ac1a55d",
    "trades": "33f677d62398c688f8594e25c63efc352d44c36571bc8629d054c3bffa4edff1",
}


def stamp(raw):
    for name, digest in FILES.items():
        if sha(raw / (name + ".parquet")) != digest:
            raise ValueError(f"Unexpected {name} snapshot")
    return dict(data=FILES, program=sha(__file__), protocol=sha(HERE / "MARKETS.md"))


def contracts(raw):
    f = pd.read_parquet(
        raw / "markets.parquet",
        columns=["market_id", "open_time_ms", "close_time_ms", "outcome_names"],
    )
    f = f.sort_values("open_time_ms").set_index("market_id", verify_integrity=True)
    if (
        len(f) != 288
        or not np.all(np.diff(f.open_time_ms) == 300000)
        or not np.all(f.close_time_ms - f.open_time_ms == 300000)
        or any(list(names) != ["Up", "Down"] for names in f.outcome_names)
    ):
        raise ValueError("Check population, clock and settlement convention")
    return f


def tape(trades, end):
    selected = trades[
        (trades.platform_timestamp_ms > end - 10_000)
        & (trades.platform_timestamp_ms <= end)
        & (trades.collected_at_ms <= end)
        & trades.price.between(0, 1)
        & (trades["size"] > 0)
        & np.isfinite(trades["size"])
    ]
    if not len(selected):
        return None
    return float(np.average(selected.price, weights=selected["size"]))


def estimate(book, trades, end):
    subset = book[book.collected_at_ms.between(end - 65_000, end)]
    empty = dict(
        mid=0.5,
        depth=0.5,
        trade=0.5,
        blend=0.5,
        matched=0.5,
        quoted=False,
        active=False,
        aligned=False,
        age_ms=None,
    )
    if subset.empty:
        return empty
    row = subset.loc[subset.collected_at_ms.idxmax()]
    bid, ask = row.best_bid, row.best_ask
    if not (0 <= bid < ask <= 1):
        return empty
    mid = (bid + ask) / 2

    def size(levels, price):
        return sum(
            z["size"] for z in levels if round(z["price"], 4) == round(price, 4) and z["size"] > 0
        )

    b, a = size(row.bids, bid), size(row.asks, ask)
    depth = (bid * a + ask * b) / (a + b) if a + b > 0 else mid
    current = tape(trades, end)
    earlier = tape(trades, int(row.collected_at_ms))
    p = mid if current is None else current
    return dict(
        mid=float(mid),
        depth=float(depth),
        trade=float(p),
        blend=float((mid + p) / 2),
        matched=float(mid if earlier is None else (mid + earlier) / 2),
        quoted=True,
        active=current is not None,
        aligned=earlier is not None,
        age_ms=int(end - row.collected_at_ms),
    )


def freeze(raw, root):
    origin = stamp(raw)
    grid = contracts(raw)
    s = pd.read_parquet(raw / "snapshots.parquet").reset_index(drop=True)
    t = pd.read_parquet(
        raw / "trades.parquet",
        columns=["market_id", "collected_at_ms", "platform_timestamp_ms", "price", "size"],
    )
    sg, tg = s.groupby("market_id").indices, t.groupby("market_id").indices
    rows = []
    for market, start in grid.open_time_ms.items():
        book = s.iloc[sg.get(market, [])]
        trades = t.iloc[tg.get(market, [])]
        cutoff = int(start) + 148000
        rows.append(
            dict(base=estimate(book, trades, cutoff), stress=estimate(book, trades, cutoff - 30000))
        )
    if stamp(raw) != origin:
        raise ValueError("Changed inputs")
    root.mkdir(exist_ok=False, parents=True)
    return save(
        root / "frozen.json", dict(source=origin, forecasts=save(root / "predictions.json", rows))
    )


def scores(rows, y):
    if len(rows) != 144 or len(y) != 144:
        raise ValueError("Expected 144 consecutive contracts")
    out = {}
    for clock in ["base", "stress"]:
        f = pd.DataFrame([r[clock] for r in rows])
        loss = {
            k: np.square(f[k].to_numpy(float) - y)
            for k in ("mid", "depth", "trade", "blend", "matched")
        }
        if any(not np.isfinite(v).all() or np.max(v) > 1 for v in loss.values()):
            raise ValueError("Check probability bounds")
        gain = loss["mid"] - loss["blend"]
        rng = np.random.default_rng(2701)
        ix = (rng.integers(144, size=(5000, 12, 1)) + np.arange(12)) % 144
        values = gain[ix].mean(axis=(1, 2))
        out[clock] = dict(
            brier={k: float(v.mean()) for k, v in loss.items()},
            gain=float(gain.mean()),
            interval=np.quantile(values, [0.0125, 0.9875]).tolist(),
            counts={k: int(f[k].sum()) for k in ["quoted", "active", "aligned"]},
            median_age_ms=float(f.age_ms.median()) if f.quoted.any() else None,
        )
    return out


def assess(raw, root, expected):
    rec = load(root / "frozen.json", expected)
    if rec["source"] != stamp(raw):
        raise ValueError("Changed input or code")
    forecasts = load(root / "predictions.json", rec["forecasts"])
    y = (
        pd.read_parquet(raw / "markets.parquet", columns=["market_id", "winning_outcome"])
        .set_index("market_id")
        .loc[contracts(raw).index, "winning_outcome"]
    )
    if not y.isin(["Up", "Down"]).all() or len(forecasts) != 288:
        raise ValueError("Unresolved outcome or incomplete forecasts")
    y = y.eq("Up").to_numpy(float)
    return save(
        root / "market-results.json",
        dict(
            receipt=expected,
            **rec,
            rows=288,
            first=scores(forecasts[:144], y[:144]),
            last=scores(forecasts[144:], y[144:]),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "assess"))
    p.add_argument("raw", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--expect")
    args = p.parse_args()
    print(
        freeze(args.raw, args.root)
        if args.step == "freeze"
        else assess(args.raw, args.root, args.expect)
    )
