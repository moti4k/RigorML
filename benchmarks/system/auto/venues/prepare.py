"""Build ephemeral features and labels for one public archive pair at a time."""

from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from ml_system.auto import venue as v, excitation as h, seal

HERE = Path(__file__).parent
MONTHS = (9, 10, 11, 12)
ASSETS = ("BTCUSDT", "ETHUSDT")
VENUES = ("binance-futures", "bybit")
DELAYS = (250_000, 750_000)
P = 5 * v.SECOND


def filename(m, asset, venue, kind):
    return f"{m:02d}-{asset}-{venue}-{kind}.csv.gz"


def sources():
    files = {
        filename(m, a, b, k)
        for m in MONTHS
        for a in ASSETS
        for b in VENUES
        for k in ("quotes", "trades")
    }
    hashes = {
        name: d
        for d, name in [
            line.split() for line in (HERE / "files.sha256").read_text().splitlines()
        ]
    }
    if set(hashes) != files:
        raise ValueError("Incomplete file list")
    return hashes


def frame(raw, m, asset, venue, kind):
    name = filename(m, asset, venue, kind)
    path = raw / name
    if seal.sha(path) != sources()[name]:
        raise ValueError("Archive changed: " + name)
    rows = pd.read_csv(path, usecols=lambda k: k != "id")
    if set(rows.exchange.unique()) != {venue} or set(rows.symbol.unique()) != {asset}:
        raise ValueError("Mismatched market")
    return rows


def quality(q, start):
    e, t = q.timestamp.to_numpy(), q.local_timestamp.to_numpy()
    if (
        t.min() < start
        or t.max() >= start + 86400 * v.SECOND
        or max(abs(t - e)) > 3600 * v.SECOND
    ):
        raise ValueError("Check capture day and time unit")
    return dict(
        rows=len(q),
        negative=int((e > t).sum()),
        event_back=int((np.diff(e) < 0).sum()),
        receipt_back=int((np.diff(t) < 0).sum()),
        lag_us=np.quantile(t - e, [0.01, 0.5, 0.99]).tolist(),
        max_receipt_gap_us=int(np.diff(np.sort(t)).max()),
    )


def build(raw, month, asset, venue):
    start = int(datetime(2026, month, 1, tzinfo=timezone.utc).timestamp() * v.SECOND)
    q = frame(raw, month, asset, venue, "quotes")
    book = v.Book(
        *[
            q[k].to_numpy()
            for k in (
                "timestamp",
                "local_timestamp",
                "bid_price",
                "ask_price",
                "bid_amount",
                "ask_amount",
            )
        ]
    )
    qc = dict(quotes=quality(q, start), invalid=int((~book.valid).sum()))
    del q
    a = frame(raw, month, asset, venue, "trades")
    tape = v.Tape(
        a.timestamp,
        a.local_timestamp,
        a.price,
        a.amount,
        a.side.map({"buy": 1, "sell": -1}),
    )
    qc["trades"] = quality(a, start)
    del a
    grid = start + np.arange(0, 86400 * v.SECOND, P)
    counts = h.counts(tape.ready, start)
    state = h.kernels(counts)
    result = dict(counts=counts, state=state)
    for lag in (0, 500_000):
        view = v.observed(book, tape, grid - lag)
        bins = (grid - lag - start) // h.BIN
        features = np.column_stack((view.x, state[bins.clip(min=0)]))
        result[f"x{lag}"] = features
        qc[f"unavailable{lag}"] = int(view.unseen.sum())
        qc[f"eligible{lag}"] = int(view.ok.sum())
    # A conservative watermark for the hourly refit. Include the first event following
    # the price horizon and require all earlier exchange states to have arrived.
    future = book.t.searchsorted(grid + DELAYS[-1] + 2 * v.SECOND, side="right")
    result["ready"] = np.r_[np.maximum.accumulate(book.a), v.FAR][future] - start
    for delay in DELAYS:
        for name, arr in book.response(grid, delay).items():
            result[f"{name}{delay}"] = arr
        for side in (-1, 1):
            for name, arr in v.passive(book, tape, grid, side, delay).items():
                result[f"{name}_{side}_{delay}"] = arr
    return result, qc


def cache(root, m, asset, venue):
    stem = f"{m:02d}-{asset}-{venue}"
    out = root / (stem + ".npz")
    code = {
        Path(f).name: seal.sha(f)
        for f in (v.__file__, h.__file__, __file__, HERE / "files.sha256")
    }
    card = root / (stem + ".json")
    if not card.exists():
        values, data = build(root / "raw", m, asset, venue)
        np.savez(out, **values)
        seal.save(card, dict(code=code, sha=seal.sha(out), quality=data))
    info = json.loads(card.read_bytes())
    if code != info["code"] or seal.sha(out) != info["sha"]:
        raise ValueError("Rebuild in a fresh cache")
    with np.load(out, allow_pickle=False) as f:
        return dict(f), info["quality"]
