"""Evaluate the frozen transfer in TRANSFER.md on a continuous, local hourly grid."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.auto import augment
from ml_system.auto.seal import load, save, sha, source

HERE = Path(__file__).parent
BIKE = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def stamp(archive):
    if sha(archive) != BIKE:
        raise ValueError("Check the UCI snapshot")
    return dict(
        data=BIKE,
        program=sha(__file__),
        design=sha(HERE / "TRANSFER.md"),
        inventory=sha(HERE / "m5.json"),
        methods=sha(augment.__file__),
        engine=source(),
    )


def read(path):
    with ZipFile(path) as z, z.open("hour.csv") as f:
        return pd.read_csv(f, usecols=["dteday", "hr", "temp", "hum", "windspeed", "cnt"])


def prepare(frame):
    ix = pd.to_datetime(frame.dteday) + pd.to_timedelta(frame.hr, unit="h")
    grid = pd.date_range("2011-01-01", "2013-01-01", freq="h", inclusive="left")
    if not ix.is_unique or not ix.isin(grid).all():
        raise ValueError("Check the hourly calendar")
    df = frame.set_index(ix).reindex(grid)
    y = df.cnt
    t = np.arange(len(grid))
    angle = t * (2 * np.pi / (24 * 365.25))
    codes = grid.hour + 24 * (grid.dayofweek >= 5)
    x = np.column_stack(
        [np.eye(48)[codes], np.sin(angle), np.cos(angle), t, y.shift(1), y.shift(24), y.shift(168)]
    )
    weeks = pd.concat([y.shift(i * 168) for i in range(1, 5)], axis=1)
    a = weeks.median(axis=1).where(weeks.count(axis=1) >= 3)
    b = (y - a).shift(1)
    c = b * ((a + 10) / (a.shift(1) + 10)).clip(0.25, 4)
    w = df[["temp", "hum", "windspeed"]]
    live, old = w.shift(1), w.shift(24)
    stack = np.column_stack
    additions = dict(
        level=a,
        residual=b,
        transport=c,
        ab=stack([a, b]),
        abc=stack([a, b, c]),
        mask=stack([a, b, live.notna()]),
        weather=stack([a, b, live.notna(), live]),
        stale=stack([a, b, old.notna(), old]),
        joint=stack([a, b, c, live.notna(), live]),
    )
    return grid, y.to_numpy(), x, additions


def periods(grid):
    middle = grid.get_loc("2012-07-01 00:00")
    return {"check": (grid.get_loc("2012-01-01 00:00"), middle), "audit": (middle, len(grid))}


def freeze(path, root):
    origin = stamp(path)
    grid, y, x, features = prepare(read(path))
    root.mkdir(exist_ok=False, parents=True)
    records = {}
    for key, (a, b) in periods(grid).items():
        train = np.flatnonzero((np.arange(len(grid)) + 1 < a) & np.isfinite(y))
        bank = augment.predict(x, features, train, y[train], np.arange(a, b))
        out = root / f"{key}.npz"
        with out.open("xb") as f:
            np.savez(f, **bank)
        records[key] = dict(hash=sha(out), train=len(train), hours=b - a)
    if origin != stamp(path):
        raise ValueError("Inputs changed during fitting")
    return save(root / "frozen.json", dict(source=origin, files=records))


def assess(path, root, ticket):
    rec = load(root / "frozen.json", ticket)
    if rec["source"] != stamp(path):
        raise ValueError("Inputs changed")
    grid, y, _, _ = prepare(read(path))
    metrics = {}
    for key, (a, b) in periods(grid).items():
        out = root / f"{key}.npz"
        if sha(out) != rec["files"][key]["hash"]:
            raise ValueError("Forecasts changed")
        with np.load(out, allow_pickle=False) as bank:
            loss = {k: np.square(y[a:b] - bank[k])[:, None] for k in bank.files}
        metrics[key] = dict(
            rmse={k: float(np.sqrt(np.nanmean(v))) for k, v in loss.items()},
            transport=augment.paired(loss["ab"], loss["abc"], block=168, comparisons=4),
            weather=augment.paired(loss["mask"], loss["weather"], block=168, comparisons=4),
        )
    return save(root / "transfer.json", dict(panel=ticket, **rec, results=metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "assess"))
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--expect")
    args = p.parse_args()
    print(
        freeze(args.archive, args.root)
        if args.step == "freeze"
        else assess(args.archive, args.root, args.expect)
    )
