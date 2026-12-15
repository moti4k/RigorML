"""One chronological fit per asset, with fixed late and side controls."""

from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto import passive, receipt_clock
from ml_system.auto.seal import sha, save

HERE = Path(__file__).parent
BOOK = HERE.parent / "receipt" / "files.sha256"
PRINTS = HERE / "prints.sha256"
DATES = [f"2026-{m:02d}-01" for m in range(5, 9)]
SIZES = {"BTCUSDT": 0.001, "ETHUSDT": 0.01}


def sources():
    files = (
        HERE / "PROTOCOL.md",
        HERE / "evaluate.py",
        BOOK,
        PRINTS,
        Path(passive.__file__),
        Path(receipt_clock.__file__),
    )
    return {f.name: sha(f) for f in files}


def check(directory, manifest, name):
    hashes = {
        file: digest
        for digest, file in (row.split() for row in manifest.read_text().splitlines())
    }
    path = directory / name
    if sha(path) != hashes[name]:
        raise ValueError(f"Unexpected data for {name}")
    return path


def replay(books, prints, symbol, date):
    start = pd.Timestamp(date, tz="UTC").value // 1000
    ref = check(books, BOOK, f"{symbol}_{date}.csv.gz")
    columns = ["symbol", "exchange", *receipt_clock.REQUIRED]
    frame = pd.read_csv(ref, usecols=columns)
    if not (
        frame.symbol.eq(symbol)
        & frame.exchange.eq("binance-futures")
        & frame.local_timestamp.between(start, start + 86_400_000_000 - 1)
    ).all():
        raise ValueError("Wrong snapshot time or instrument")
    book = receipt_clock.Replay(frame)
    del frame
    key = f"{symbol}-aggTrades-{date}"
    path = check(prints, PRINTS, key + ".zip")
    with zipfile.ZipFile(path) as archive:
        if (
            archive.namelist() != [key + ".csv"]
            or archive.infolist()[0].file_size > 700_000_000
        ):
            raise ValueError("Invalid archive")
        with archive.open(key + ".csv") as stream:
            tape = passive.Tape(pd.read_csv(stream, usecols=passive.PRINT_COLUMNS))
    if not start <= tape.clock[0] <= tape.clock[-1] < start + 86_400_000_000:
        raise ValueError("Wrong tape date")
    out = dict(prints=len(tape.clock), quotes=len(book.event), scenarios={})
    for side in ("signal", "opposite"):
        orders = passive.proposals(book, opposite=side == "opposite")
        for delay in (250, 750):
            rows = passive.label(book, tape, orders, SIZES[symbol], delay * 1000)
            out["scenarios"][f"{side}-{delay}"] = passive.describe(rows)
            if side == "signal" and delay == 250:
                primary = rows[["time", *passive.FEATURES, "hit"]].dropna(subset="hit")
    return out, primary


def metrics(y, p):
    groups = []
    for i in range(10):
        ids = np.minimum((10 * p).astype(int), 9) == i
        if ids.any():
            groups.append(
                dict(
                    decile=i,
                    n=int(ids.sum()),
                    rate=float(y[ids].mean()),
                    predicted=float(p[ids].mean()),
                )
            )
    return dict(
        brier=float(np.mean((y - p) ** 2)),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        rate=float(y.mean()),
        predicted=float(p.mean()),
        buckets=groups,
    )


def predict(fit, test):
    if fit.time.max() + 1_750_000 >= test.time.min():
        raise ValueError("Training labels must be available before testing")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    with threadpool_limits(1):
        model.fit(fit[passive.FEATURES], fit.hit)
        p = model.predict_proba(test[passive.FEATURES])[:, 1]
    result = {}
    for date, group in test.assign(prediction=p).groupby("date"):
        y = group.hit.to_numpy()
        result[date] = dict(
            n=len(y),
            rate=metrics(y, np.full(len(y), fit.hit.mean())),
            logistic=metrics(y, group.prediction.to_numpy()),
        )
    return dict(train=len(fit), prevalence=float(fit.hit.mean()), test=result)


def evaluate(books, prints):
    result = dict(schema="rigorml.volume/1", sources=sources(), assets={})
    for symbol in SIZES:
        days, rows = {}, []
        for date in DATES:
            days[date], table = replay(books, prints, symbol, date)
            rows.append(table.assign(date=date))
            print(symbol, date, len(table), flush=True)
        forecast = predict(pd.concat(rows[:2]), pd.concat(rows[2:]))
        result["assets"][symbol] = dict(days=days, forecast=forecast)
    if sources() != result["sources"]:
        raise ValueError("Evaluation changed")
    return result


if __name__ == "__main__":
    books, prints, target = map(Path, sys.argv[1:])
    if target.exists():
        raise FileExistsError(target)
    result = evaluate(books, prints)
    print(save(target, result))
