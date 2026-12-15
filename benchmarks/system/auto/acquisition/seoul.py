"""External location check for the seasonal correction. Only count and calendar enter."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.auto import augment, seasonal
from ml_system.auto.seal import load, save, sha, source

HERE = Path(__file__).parent
DATA = "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4"


def stamp(raw):
    if sha(raw) != DATA:
        raise ValueError("Check Seoul archive")
    return dict(
        data=DATA,
        engine=source(),
        code=sha(__file__),
        methods=sha(augment.__file__),
        features=sha(seasonal.__file__),
        plan=sha(HERE / "SEOUL.md"),
    )


def read(raw):
    with ZipFile(raw) as z, z.open("SeoulBikeData.csv") as f:
        d = pd.read_csv(f, encoding="latin1", usecols=["Date", "Hour", "Rented Bike Count"])
    ix = pd.to_datetime(d.Date, format="%d/%m/%Y") + pd.to_timedelta(d.Hour, unit="h")
    grid = pd.date_range("2017-12-01", "2018-12-01", freq="h", inclusive="left")
    if len(d) != len(grid) or not np.array_equal(grid, ix) or d["Rented Bike Count"].isna().any():
        raise ValueError("Unexpected local clock or outcome coverage")
    return grid, d["Rented Bike Count"]


def periods(grid):
    mid = grid.get_loc("2018-09-01 00:00")
    return dict(first=(grid.get_loc("2018-06-01 00:00"), mid), last=(mid, len(grid)))


def freeze(raw, root):
    origin = stamp(raw)
    grid, y = read(raw)
    t = np.arange(len(y))
    f = seasonal.transport(t, y, period=168)
    angle = t * (2 * np.pi / (24 * 365.25))
    codes = grid.hour + 24 * (grid.dayofweek >= 5)
    x = np.column_stack(
        [np.eye(48)[codes], np.sin(angle), np.cos(angle), t, y.shift(1), y.shift(24), y.shift(168)]
    )
    add = dict(ab=f[["level", "residual"]], abc=f[["level", "residual", "transport"]])
    files = {}
    root.mkdir(exist_ok=False, parents=True)
    for k, (a, b) in periods(grid).items():
        bank = augment.predict(x, add, t[: a - 1], y.iloc[: a - 1], t[a:b])
        path = root / (k + ".npz")
        with path.open("xb") as file:
            np.savez(file, **bank)
        files[k] = dict(hash=sha(path), train=a - 1, hours=b - a)
    if origin != stamp(raw):
        raise ValueError("Changed inputs")
    return save(root / "frozen.json", dict(source=origin, files=files))


def assess(raw, root, expected):
    rec = load(root / "frozen.json", expected)
    if rec["source"] != stamp(raw):
        raise ValueError("Changed inputs")
    grid, y = read(raw)
    results = {}
    for k, (a, b) in periods(grid).items():
        path = root / (k + ".npz")
        if sha(path) != rec["files"][k]["hash"]:
            raise ValueError("Changed forecasts")
        with np.load(path, allow_pickle=False) as f:
            losses = {
                name: np.square(y.iloc[a:b].to_numpy() - f[name])[:, None] for name in f.files
            }
        results[k] = dict(
            rmse={name: float(np.sqrt(v.mean())) for name, v in losses.items()},
            transport=augment.paired(losses["ab"], losses["abc"], block=168, comparisons=2),
        )
    return save(root / "seoul.json", dict(panel=expected, **rec, results=results))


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
