"""Reproduce the registered event-book study, with a second pass for outcome contamination."""

from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import pandas as pd

from ml_system.auto.seal import sha
from ml_system.tape_audit import audit
from ..acquisition.markets import contracts, stamp

HERE = Path(__file__).parent
SCENARIOS = [(250, 5), (0, 5), (2000, 5), (250, 100)]


def scaled(number, scale):
    value = round(number * scale)
    if abs(number * scale - value) > 1e-6:
        raise ValueError("Check published precision")
    return value


def prepare(path):
    inputs = stamp(path)["data"]
    c = contracts(path)
    markets = (
        pd.read_parquet(path / "markets.parquet").set_index("market_id").loc[c.index]
    )
    books = pd.read_parquet(path / "snapshots.parquet")
    trades = pd.read_parquet(path / "trades.parquet")
    if (
        books.snapshot_id.duplicated().any()
        or trades.trade_id.duplicated().any()
        or set(trades.market_id) - set(c.index)
        or set(books.market_id) - set(c.index)
    ):
        raise ValueError("Check identity")
    if not (
        (markets.winning_outcome_index.isin([0, 1]))
        & (markets.winning_outcome_index.eq(0) == markets.winning_outcome.eq("Up"))
        & (markets.resolved_at_ms >= markets.close_time_ms)
    ).all():
        raise ValueError("Unknown settlement or clock")
    if not (trades.platform_timestamp_ms <= trades.collected_at_ms).all():
        raise ValueError("Incompatible clocks")
    t = trades.groupby("market_id").indices
    rows = []
    for i, (name, meta) in enumerate(markets.iterrows()):
        row = dict(
            index=i,
            outcome=int(meta.winning_outcome_index == 0),
            resolution=int(meta.resolved_at_ms),
        )
        rows.append(row)
        f = books[
            (books.market_id == name)
            & books.collected_at_ms.between(
                meta.open_time_ms + 90000, meta.open_time_ms + 150000
            )
        ].sort_values("collected_at_ms")
        if f.empty:
            row["skip"] = "missing"
            continue
        if sum(f.collected_at_ms == f.collected_at_ms.iloc[0]) != 1:
            raise ValueError("Ambiguous observation")
        s = f.iloc[0]
        if not (0 < s.best_bid < s.best_ask < 1):
            row["skip"] = "invalid"
            continue
        ts = int(s.collected_at_ms)

        def book(levels):
            return [[scaled(v["price"], 10000), scaled(v["size"], 100)] for v in levels]

        b, a = book(s.bids), book(s.asks)
        if max(b)[0] != scaled(s.best_bid, 10000) or min(a)[0] != scaled(
            s.best_ask, 10000
        ):
            raise ValueError("Incorrect best levels")
        g = trades.iloc[t.get(name, [])]
        g = g[(g.platform_timestamp_ms > ts) & (g.platform_timestamp_ms <= ts + 12000)]
        tape = [
            [
                name,
                r.trade_id,
                int(r.platform_timestamp_ms),
                int(r.collected_at_ms),
                scaled(r.price, 10000),
                scaled(r.size, 100),
                r.side,
            ]
            for r in g.itertuples()
        ]
        obj = dict(
            instrument=name,
            observed_ms=ts,
            close_ms=int(meta.close_time_ms),
            bids=b,
            asks=a,
            scale=10000,
            prints=tape,
        )
        row.update(book=obj, bid=max(b)[0] / 10000, ask=min(a)[0] / 10000, time=ts)
    if stamp(path)["data"] != inputs:
        raise ValueError("Changed inputs")
    return inputs, rows


def mean(items):
    return statistics.fmean(items) if items else None


def measure(rows, delay, size):
    records = []
    for row in rows:
        if "skip" in row:
            continue
        result = audit(
            dict(row["book"], delay_ms=delay, duration_ms=10000, quantity=size * 100)
        )
        records.append((row, result))
    return records


def volume(records):
    out = {}
    for clock in ("event", "received"):
        fields = dict(prints=sum(r[clock]["prints"] for _, r in records))
        for side in ["bid", "ask"]:
            seq = [r[clock][side] for _, r in records]
            fields[side] = {k: sum(r[k] for r in seq) for k in ("touch", "exact")}
            for label in ["resting", "aggressor"]:
                fields[side][label] = {
                    k: sum(r[label][k] for r in seq)
                    for k in ("compatible", "alone", "partial", "cleared")
                }
        out[clock] = fields
    return out


def immediate(records):
    out = {}
    for side in ["buy", "sell"]:
        seq = [r["snapshot"][side] for _, r in records]
        full = [r for r in seq if r["complete"]]
        out[side] = dict(
            complete=len(full),
            insufficient=len(seq) - len(full),
            multiple_levels=sum(abs(r["marginal"] - r["vwap"]) > 1e-10 for r in full),
            mean_abs_difference=mean([abs(r["marginal"] - r["vwap"]) for r in full]),
        )
    return out


def scores(records, rows):
    pairs = []
    for r, _ in records:
        idx = r["index"]
        p = (r["bid"] + r["ask"]) / 2
        eligible = bool(idx and rows[idx - 1]["resolution"] <= r["time"])
        alt = 0.9 * p + 0.1 * rows[idx - 1]["outcome"] if eligible else p
        pairs.append((p, alt, r["outcome"], eligible))
    bins = []
    for lo in range(5):
        bucket = [(p, y) for p, _, y, _ in pairs if lo / 5 <= p < (lo + 1) / 5]
        bins.append(
            dict(
                n=len(bucket),
                forecast=mean([p for p, y in bucket]),
                observed=mean([y for p, y in bucket]),
            )
        )
    return dict(
        bins=bins,
        eligible=sum(u for *_, u in pairs),
        midpoint=mean([(p - y) ** 2 for p, _, y, _ in pairs]),
        previous_tilt=mean([(a - y) ** 2 for _, a, y, _ in pairs]),
    )


def conditional(records):
    result = {}
    for side, sign in (("bid", 1), ("ask", -1)):

        def gap(r):
            return sign * (r["outcome"] - r[side])

        result[side] = dict(all=mean([gap(r) for r, _ in records]))
        for conv in ("resting", "aggressor"):
            result[side][conv] = mean(
                [gap(r) for r, d in records if d["event"][side][conv]["cleared"]]
            )
    return result


def summarize(rows, half):
    block = rows[144 * half : 144 * (half + 1)]
    rec = measure(block, 250, 5)
    skipped = Counter(r["skip"] for r in block if "skip" in r)
    first = Counter(d["first"] for _, d in rec)
    till = [(r["resolution"] - r["time"]) / 1000 for r, d in rec]
    close = [(r["book"]["close_ms"] - r["time"]) / 1000 for r, d in rec]
    report = dict(
        valid=len(rec),
        skipped=dict(skipped),
        first=dict(first),
        probability=scores(rec, rows),
        conditional_gap=conditional(rec),
        mean_close_s=mean(close),
        mean_resolution_s=mean(till),
        median_resolution_s=statistics.median(till),
        mean_time_cost_per_dollar=mean(till) * 0.05 / (365 * 86400),
        depth={},
        scenarios={},
    )
    for ms, q in SCENARIOS:
        trials = rec if (ms, q) == (250, 5) else measure(block, ms, q)
        report["scenarios"][f"{ms}ms-{q}"] = volume(trials)
        if ms == 250:
            report["depth"][str(q)] = immediate(trials)
    return report


def run(path):
    inputs, rows = prepare(path)
    halves = [summarize(rows, k) for k in range(2)]
    flip = [dict(r, outcome=1 - r["outcome"]) for r in rows]
    for k, h in enumerate(halves):
        other = summarize(flip, k)
        if any(
            other[key] != h[key]
            for key in h
            if key not in ("conditional_gap", "probability")
        ):
            raise ValueError("Settlement changed an input")
    return dict(protocol=sha(HERE / "PROTOCOL.md"), inputs=inputs, halves=halves)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
