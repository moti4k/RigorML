"""Independent tabular count check and within-day clock sensitivity."""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from ml_system.auto.seal import sha

HERE = Path(__file__).parent


def tables(root):
    m = (
        pd.read_parquet(root / "markets.parquet")
        .sort_values("open_time_ms")
        .reset_index(drop=True)
    )
    m["part"] = np.arange(len(m)) // 144
    b = pd.read_parquet(root / "snapshots.parquet").rename(
        columns={"collected_at_ms": "seen"}
    )
    b = b.merge(
        m[["market_id", "part", "open_time_ms"]], on="market_id", validate="many_to_one"
    )
    b["age"] = b.seen - b.open_time_ms
    b = b.sort_values("seen")
    primary = b[b.age.between(90000, 150000)].drop_duplicates("market_id")
    other = b[
        b.age.between(20000, 270000)
        & (~b.is_reseed)
        & (~b.snapshot_id.isin(primary.snapshot_id))
    ]
    t = pd.read_parquet(
        root / "trades.parquet",
        columns=[
            "market_id",
            "price",
            "size",
            "side",
            "platform_timestamp_ms",
            "collected_at_ms",
        ],
    )
    t["qty"] = (100 * t["size"]).round().astype(int)
    t["px"] = (10000 * t.price).round().astype(int)

    def usable(x):
        x = x[(x.best_bid > 0) & (x.best_bid < x.best_ask) & (x.best_ask < 1)].copy()
        for side in ["bid", "ask"]:
            x[side] = (10000 * x["best_" + side]).round().astype(int)
            x[side + "_q"] = [
                sum(
                    round(level["size"] * 100)
                    for level in levels
                    if round(level["price"] * 10000) == p
                )
                for levels, p in zip(x[side + "s"], x[side], strict=True)
            ]
        return x[
            ["seen", "market_id", "part", "snapshot_id", "bid", "ask", "bid_q", "ask_q"]
        ]

    return usable(primary), usable(other), t


def verify(f, t, expected):
    z = t.merge(f, on="market_id", validate="many_to_one")
    count = 0
    for part in (0, 1):
        block = f[f.part == part]
        detail = expected[part]
        if len(block) != detail["valid"]:
            raise ValueError("Mismatched population")
        for scenario, table in detail["scenarios"].items():
            lag, q = map(int, scenario.split("ms-"))
            x = z[
                (z.part == part)
                & (z.platform_timestamp_ms - z.seen).between(lag + 1, lag + 10000)
            ]
            for clock, record in table.items():
                a = (
                    x
                    if clock == "event"
                    else x[x.collected_at_ms - x.seen <= lag + 10000]
                )
                if len(a) != record["prints"]:
                    raise ValueError("Mismatched trade count")
                for side, sign in [("bid", 1), ("ask", -1)]:
                    result = record[side]
                    reach = sign * (a.px - a[side])
                    hits = a[reach == 0]
                    if (
                        a[reach <= 0].market_id.nunique(),
                        hits.market_id.nunique(),
                    ) != (result["touch"], result["exact"]):
                        raise ValueError("Mismatched price count")
                    ahead = block.set_index("market_id")[side + "_q"]
                    for conv in ("aggressor", "resting"):
                        flag = (
                            "BUY"
                            if (side == "ask") == (conv == "aggressor")
                            else "SELL"
                        )
                        v = (
                            hits[hits.side == flag]
                            .groupby("market_id")
                            .qty.sum()
                            .reindex(ahead.index, fill_value=0)
                        )
                        residual = v - ahead
                        row = dict(
                            compatible=int((v > 0).sum()),
                            alone=int((v >= q * 100).sum()),
                            partial=int(((residual > 0) & (residual < q * 100)).sum()),
                            cleared=int((residual >= q * 100).sum()),
                        )
                        if row != result[conv]:
                            raise ValueError("Mismatched depth count")
                        count += 1
    return count


def matches(f, t, clock):
    # Some clocks overlap. Enumerate all applicable intervals before matching contracts.
    times = t.sort_values(clock)
    starts = times[clock].searchsorted(f.seen, side="right")
    stops = times[clock].searchsorted(f.seen + 1000, side="right")
    match = np.repeat(np.arange(len(f)), stops - starts)
    ii = np.concatenate([np.arange(i, j) for i, j in zip(starts, stops, strict=True)])
    lines = times.iloc[ii].reset_index(drop=True)
    windows = f.iloc[match].reset_index(drop=True)
    z = pd.concat([lines, windows.drop(columns="market_id")], axis=1)
    z = z[lines.market_id == windows.market_id]
    z = z[(z.px == z.bid) | (z.px == z.ask)].copy()
    z = z[z[clock] == z.groupby("snapshot_id")[clock].transform("min")]
    z["ambiguous"] = (
        z.groupby("snapshot_id")[["px", "side"]].transform("nunique").max(axis=1) > 1
    )
    z = z.drop_duplicates("snapshot_id").sort_values("seen")
    z["lag"] = z[clock] - z.seen
    z["is_buy"] = z.side == "BUY"
    z["at_ask"] = z.px == z.ask
    z["agree"] = z.is_buy == z.at_ask
    return z


def compare(z):
    if not len(z):
        raise ValueError("Empty comparison")
    u = z.drop_duplicates("market_id")
    return dict(
        observations=len(z),
        markets=len(u),
        stale=int((z.platform_timestamp_ms <= z.seen).sum()),
        equal_market_mean=float(z.groupby("market_id").agree.mean().mean()),
        first_match=float(u.agree.mean()),
        rotated=float(np.mean(u.at_ask.to_numpy() == np.roll(u.is_buy.to_numpy(), -1))),
    )


def run(path):
    report = json.loads((HERE / "results.json").read_bytes())
    for name, pin in report["inputs"].items():
        if sha(path / (name + ".parquet")) != pin:
            raise ValueError("Unexpected data")
    f, other, t = tables(path)
    checked = verify(f, t, report["halves"])
    if checked != 64:
        raise ValueError("Missing tests")
    base = matches(f, t, "platform_timestamp_ms")
    for i, desc in enumerate(report["halves"]):
        s = base[(base.part == i) & (base.lag <= 250)]
        if (
            len(s) != desc["valid"] - desc["first"].get("missing", 0)
            or s.ambiguous.sum() != desc["first"].get("ambiguous", 0)
            or (s.agree & ~s.ambiguous).sum() != desc["first"].get("aggressor", 0)
        ):
            raise ValueError("Different sign diagnostic")
    out = {}
    for clock in ["platform_timestamp_ms", "collected_at_ms"]:
        z = matches(other, t, clock)
        out[clock] = {
            str(ms): [
                compare(z[(z.part == i) & (~z.ambiguous) & (z.lag <= ms)])
                for i in [0, 1]
            ]
            for ms in (50, 250, 1000)
        }
    return dict(
        cells=checked,
        additional_snapshots=len(other),
        plan=sha(HERE / "SIGN.md"),
        results=out,
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
