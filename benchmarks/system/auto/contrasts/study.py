"""Audit each code contrast as an observation, paired reconstruction or constructed counterexample."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto import seal
from ml_system.trading import library
from ..factor import study as factor, order
from ..factor.verify import verify
from ..event_depth import study as depth
from ..binary import verify as binary

HERE = Path(__file__).parent
DATA = HERE.parent
FIT = slice(0, 357)
TEST = slice(360, 717)


def state(x):
    z = np.zeros((len(x), x.shape[1], 5))
    for i, xi in enumerate(x):
        if i % 24 == 0:
            z[i] = xi[:, None]
        else:
            prev = z[i - 1]
            surprise = np.abs(xi - prev[:, -1]) / 0.005
            rate = np.column_stack(
                [np.full_like(xi, a) for a in [1 / (1 + i % 24), 0.5, 0.125, 0.03125]]
                + [0.05 + 0.9 * surprise / (1 + surprise)]
            )
            z[i] = prev + rate * (xi[:, None] - prev)
    return z


def forecast(x, y, seen=10):
    train = x[FIT, :seen].reshape(-1, x.shape[-1])
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(max_iter=1000).fit(
        scaler.transform(train), y[FIT, :seen].ravel()
    )
    return model.predict_proba(
        scaler.transform(x[TEST, seen if seen < 10 else 0 :].reshape(-1, x.shape[-1]))
    )[:, 1].reshape(357, -1)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def panel(a):
    x = np.log(a[:, :, 1] / a[:, :, 0])
    # t=0 uses opens 2 and 3. Last prediction is t=716, with return known at open 719.
    returns = a[3:, :, 0] / a[2:-1, :, 0] - 1
    y = (returns > np.median(returns, axis=1, keepdims=True)).astype(int)
    z = state(x)
    altered = x.copy()
    altered[360:] += 1
    if not np.array_equal(state(altered)[:360], z[:360]):
        raise ValueError("Future reached memory")

    def drift(s):
        def prefix(v):
            return (v[:357] - v[s].mean()) / v[s].std()

        return int(np.count_nonzero(prefix(x) != prefix(altered)))

    raw = x[:, :, None]

    def peer(n):
        return np.concatenate(
            [raw, raw - raw[:, :n].mean(axis=1, keepdims=True)], axis=2
        )

    def entity(n):
        rate = np.full(x.shape[1], y[FIT, :n].mean())
        rate[:n] = y[FIT, :n].mean(axis=0)
        return np.stack([x, np.broadcast_to(rate, x.shape)], axis=2)

    features = dict(
        raw=raw,
        daily=np.dstack([x, z[:, :, 0]]),
        fixed=np.dstack([x, z[:, :, 1:4]]),
        gate=np.dstack([x, z[:, :, 1:]]),
        full_peer=peer(10),
        partial_peer=peer(3),
        entity=entity(10),
    )
    predictions = {k: forecast(v, y) for k, v in features.items()}
    losses = {k: brier(v, y[TEST]) for k, v in predictions.items()}
    unknown = {
        k: brier(forecast(v, y, 8), y[TEST, 8:])
        for k, v in dict(raw=raw, entity=entity(8)).items()
    }
    p = predictions["raw"]
    neutral = np.zeros_like(p)
    for i, (scores, move) in enumerate(zip(p, x[TEST])):
        design = np.column_stack([np.ones(len(move)), move])
        neutral[i] = scores - design @ np.linalg.lstsq(design, scores, rcond=None)[0]
    corr = {
        k: float(factor.correlation(v, returns[TEST]).mean())
        for k, v in dict(raw=p, neutral=neutral).items()
    }
    return dict(
        brier=losses,
        unseen=unknown,
        future_changes=dict(fit=drift(FIT), invalid=drift(slice(None))),
        correlation=corr,
    )


def paired(months):
    out = {}
    for new, base in [
        ("daily", "raw"),
        ("fixed", "raw"),
        ("gate", "fixed"),
        ("full_peer", "partial_peer"),
        ("entity", "raw"),
    ]:
        changes = [r["brier"][base] - r["brier"][new] for r in months.values()]
        avg = float(np.mean(changes))
        out[new] = dict(
            base=base,
            reductions=changes,
            mean=avg,
            revisit=avg > 0 and sum(x > 0 for x in changes) >= 3,
        )
    return out


def duration(t, p):
    dt = np.diff(t)
    return float(np.average(p[:-1], weights=dt))


def quote(path):
    pins, rows = depth.prepare(path)
    books = pd.read_parquet(path / "snapshots.parquet").groupby("market_id")
    tape = pd.read_parquet(path / "trades.parquet")
    pages = pd.concat([tape, tape.iloc[:1000]]).drop_duplicates("trade_id")
    if len(pages) != len(tape):
        raise ValueError("Bad page identity")
    groups = pages.groupby("market_id")
    examples = []
    prices = []
    changed = 0
    for row in rows:
        if "book" not in row:
            continue
        name = row["book"]["instrument"]
        end = row["time"]
        y = row["outcome"]
        snap = books.get_group(name)
        snap = snap[snap.collected_at_ms.between(end - 60000, end)].sort_values(
            "collected_at_ms"
        )
        mid = (row["bid"] + row["ask"]) / 2
        prints = groups.get_group(name)
        prints = prints[
            (prints.collected_at_ms <= end) & (prints.platform_timestamp_ms <= end)
        ]
        if len(prints):
            last = prints[prints.collected_at_ms == prints.collected_at_ms.max()]
            if last.price.nunique() == 1:
                prices.append([y, mid, float(last.price.iloc[0])])
        if len(snap) < 2 or snap.collected_at_ms.duplicated().any():
            continue
        if not (
            (snap.best_bid > 0) & (snap.best_bid < snap.best_ask) & (snap.best_ask < 1)
        ).all():
            continue
        t = snap.collected_at_ms.to_numpy()
        p = ((snap.best_bid + snap.best_ask) / 2).to_numpy()
        j = int(np.argmax(np.diff(t)))
        augmented = np.insert(p, j + 1, p[j])
        ticks = np.insert(t.astype(float), j + 1, (t[j] + t[j + 1]) / 2)
        if abs(duration(ticks, augmented) - duration(t, p)) > 1e-12:
            raise ValueError("Repeat changed duration average")
        changed += int(abs(augmented.mean() - p.mean()) > 1e-12)
        examples.append([y, mid, p.mean(), duration(t, p)])
    if depth.stamp(path)["data"] != pins:
        raise ValueError("Changed book archive")

    def report(mat, names):
        values = np.asarray(mat)
        return dict(
            n=len(mat),
            brier={k: brier(v, values[:, 0]) for k, v in zip(names, values.T[1:])},
        )

    return dict(
        snapshots=report(examples, ["mid", "event", "duration"]),
        changed_event_mean=changed,
        changed_duration=0,
        duplicate_prints_removed=1000,
        prints=report(prices, ["mid", "last_received"]),
    )


def cases():
    # Deterministic counterexamples, no sampled or claimed fills.
    values = np.arange(98, 103, dtype=float)

    def thresholds(scale):
        h = values * scale
        return dict(
            mixed_units=bool(0.02 > h.std() / 100),
            standardized=bool(0.02 > h.std() / h.mean()),
        )

    return dict(
        imc=dict(
            product_limit=10,
            delta_budget=10,
            individual_only=max(8, 8),
            both_buy_delta=8 + 8,
            available_after_first_fill=10 - 8,
        ),
        rotman=dict(
            raw_gap=101 - (50 + 50),
            after_cost=101 - (50 + 50) - 1.2,
            missing_second_leg_exposure=50,
        ),
        quantconnect=dict(original=thresholds(1), scaled=thresholds(10)),
        defi=dict(
            volume=10**9 / 10**6,
            fixed_after_cost=1000 * 0.003 - 4,
            current_oracle_after_cost=1000 * 0.006 - 4,
            lagged_after_cost=1000 * 0.002 - 4,
        ),
    )


def run(a):
    checks = verify(a.sources)
    cards, signature = library()
    labels = {
        r["id"][9:]: len(r["contrast"]["files"]) for r in cards if "contrast" in r
    }
    records = json.loads((DATA / "factor/files.json").read_bytes())
    frozen = json.loads((DATA / "factor/summary.json").read_bytes())
    reversal = json.loads((DATA / "factor/order.json").read_bytes())
    months = {}
    for year in factor.YEARS:
        data = factor.read(a.raw, records, year)
        if (
            factor.evaluate(data) != frozen["months"][str(year)]
            or order.review(data) != reversal[str(year)]
        ):
            raise ValueError("Prior ranking changed")
        months[str(year)] = panel(data)
    if factor.summarize(list(frozen["months"].values())) != frozen["summary"]:
        raise ValueError("Changed summaries")
    report = json.loads((DATA / "binary/report.json").read_bytes())
    binary.verify(report)
    binary.check_raw(a.pair, report)
    old = json.loads((DATA / "event_depth/results.json").read_bytes())
    if depth.run(a.poly) != old:
        raise ValueError("Changed depth")
    return dict(
        protocol=seal.sha(HERE / "PROTOCOL.md"),
        library=signature,
        files=checks,
        locations=labels,
        months=months,
        paired=paired(months),
        execution=quote(a.poly),
        constructed=cases(),
        venue={k: report[k]["primary"] for k in ["kalshi", "polymarket"]},
        depth=sum(
            v["multiple_levels"]
            for r in old["halves"]
            for v in r["depth"]["100"].values()
        ),
        ranking=frozen["summary"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("sources", "raw", "poly", "pair"):
        p.add_argument(arg, type=Path)
    with threadpool_limits(limits=1):
        output = run(p.parse_args())
    print(seal.encode(output).decode().strip())
