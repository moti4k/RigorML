"""Refresh the same snapshot with linked changes. Exploratory, after the first comparison."""

import argparse
from hashlib import md5
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ml_system.auto.seal import load, save, sha
from . import markets

HERE = Path(__file__).parent


def stamp(raw):
    path = raw / "deltas.parquet"
    digest = md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != "1f05134b312105e6dbb2c7e75cae2e47":
        raise ValueError("Check published archive checksum")
    return dict(
        anchor=markets.stamp(raw),
        receipt=sha(HERE / "market-results.json"),
        updates=sha(path),
        code=sha(__file__),
        protocol=sha(HERE / "UPDATES.md"),
    )


def levels(anchor):
    return {
        (side, round(row["price"] * 10000)): round(row["size"] * 100)
        for side, field in (("BUY", "bids"), ("SELL", "asks"))
        for row in anchor[field]
        if row["size"] > 0
    }


def replay(anchor, changes, cutoff=None):
    state = levels(anchor)
    if cutoff is not None:
        changes = changes[
            (changes.platform_timestamp_ms <= cutoff) & (changes.collected_at_ms <= cutoff)
        ]
    for record in changes.sort_values(
        ["platform_timestamp_ms", "collected_at_ms", "stored"]
    ).itertuples():
        if (
            record.market_id != anchor.market_id
            or record.snapshot_id != anchor.snapshot_id
            or record.side not in ("BUY", "SELL")
            or not 0 <= record.price <= 1
            or not 0 <= record.size < np.inf
        ):
            raise ValueError("Invalid link or update")
        key = record.side, round(record.price * 10000)
        size = round(record.size * 100)
        if size:
            state[key] = size
        else:
            state.pop(key, None)
    return state, len(changes)


def refresh(state):
    bid = max((p for k, p in state if k == "BUY"), default=None)
    ask = min((p for k, p in state if k == "SELL"), default=None)
    if bid is None or ask is None:
        return None, "empty"
    if bid >= ask:
        return None, "crossed"
    return (bid + ask) / 20000, "valid"


def selected(raw):
    books = pd.read_parquet(raw / "snapshots.parquet").reset_index(drop=True)
    if not books.snapshot_id.is_unique:
        raise ValueError("Snapshot IDs must be unique")
    keep = {}
    for market, start in markets.contracts(raw).open_time_ms.items():
        end = int(start) + 148000
        all_rows = books[books.market_id == market].sort_values("collected_at_ms")
        visible = all_rows[all_rows.collected_at_ms.between(end - 65000, end)]
        if visible.empty:
            continue
        row = visible.iloc[-1]
        if not 0 <= row.best_bid < row.best_ask <= 1:
            continue
        keep[market] = (row, end)
    ids = pa.array([row.snapshot_id for row, _ in keep.values()])
    chunks = []
    for batch in pq.ParquetFile(raw / "deltas.parquet").iter_batches(
        batch_size=131072, use_threads=False
    ):
        mask = pc.is_in(batch.column("snapshot_id"), value_set=ids)
        picked = batch.filter(mask)
        if len(picked):
            chunks.append(picked.to_pandas())
    changes = pd.concat(chunks, ignore_index=True)
    changes["stored"] = np.arange(len(changes))
    groups = changes.groupby("snapshot_id").indices
    for market, (row, end) in keep.items():
        yield market, row, end, changes.iloc[groups.get(row.snapshot_id, [])]


def freeze(raw, root):
    source = stamp(raw)
    tape = pd.read_parquet(
        raw / "trades.parquet",
        columns=["market_id", "collected_at_ms", "platform_timestamp_ms", "price", "size"],
    )
    groups = tape.groupby("market_id").indices
    cases = {
        key: dict(original=0.5, updated=0.5, blend=0.5, status="missing", messages=0)
        for key in markets.contracts(raw).index
    }
    for market, row, end, changes in selected(raw):
        original = (row.best_bid + row.best_ask) / 2
        state, n = replay(row, changes, end)
        mid, status = refresh(state)
        price = markets.tape(tape.iloc[groups.get(market, [])], end)
        if mid is None:
            blend = mid = original
        else:
            blend = mid if price is None else (price + mid) / 2
        cases[market] = dict(
            original=float(original),
            updated=float(mid),
            blend=float(blend),
            status=status,
            messages=n,
        )
    if source != stamp(raw):
        raise ValueError("Changed inputs")
    root.mkdir(exist_ok=False, parents=True)
    return save(
        root / "frozen.json",
        dict(source=source, predictions=save(root / "predictions.json", list(cases.values()))),
    )


def quality(raw):
    """Check linked complete chains only AFTER scoring. Never select scored rows by agreement."""
    books = pd.read_parquet(raw / "snapshots.parquet")
    counts = dict(compared=0, exact=0, same_mid_or_status=0, reseed=0, no_next=0)
    for market, row, end, changes in selected(raw):
        later = books[(books.market_id == market) & (books.collected_at_ms > row.collected_at_ms)]
        if later.empty:
            counts["no_next"] += 1
            continue
        other = later.loc[later.collected_at_ms.idxmin()]
        if other.is_reseed:
            counts["reseed"] += 1
            continue
        expected = levels(other)
        state, _ = replay(row, changes)
        counts["compared"] += 1
        counts["exact"] += int(state == expected)
        counts["same_mid_or_status"] += int(refresh(state) == refresh(expected))
    return counts


def assess(raw, root, ticket):
    rec = load(root / "frozen.json", ticket)
    if rec["source"] != stamp(raw):
        raise ValueError("Changed input or code")
    forecasts = pd.DataFrame(load(root / "predictions.json", rec["predictions"]))
    y = (
        pd.read_parquet(raw / "markets.parquet", columns=["market_id", "winning_outcome"])
        .set_index("market_id")
        .loc[markets.contracts(raw).index, "winning_outcome"]
    )
    if not y.isin(["Up", "Down"]).all() or len(forecasts) != 288:
        raise ValueError("Check settlement")
    target = y.eq("Up").to_numpy(float)
    results = {}
    for phase, sl in [("first", slice(0, 144)), ("last", slice(144, None))]:
        part = forecasts.iloc[sl]
        scores = {
            k: float(np.mean((part[k].to_numpy() - target[sl]) ** 2))
            for k in ("original", "updated", "blend")
        }
        results[phase] = dict(
            brier=scores,
            status=part.status.value_counts().to_dict(),
            messages=int(part.messages.sum()),
        )
    diagnostic = quality(raw)
    return save(
        root / "updates.json", dict(receipt=ticket, **rec, results=results, chain_check=diagnostic)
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
