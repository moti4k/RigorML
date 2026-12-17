"""Read the pinned UCI snapshots and construct task-specific boundaries."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

ARCHIVES = Path(__file__).with_name("archives.json")
SOURCES = json.loads(ARCHIVES.read_bytes())
CLOCKS = dict(
    bike=("dteday", "%Y-%m-%d", "cnt", 1),
    solar=("date", "%Y-%m-%d %H:%M:%S", "Appliances", 144),
    steel=("date", "%d/%m/%Y %H:%M", "Usage_kWh", 96),
)
TASKS = tuple(k for k in SOURCES if k != "energy") + ("heating", "cooling")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    for name, item in SOURCES.items():
        dest = root / (name + ".zip")
        if dest.exists():
            if sha(dest.read_bytes()) != item["sha256"]:
                raise ValueError(f"Changed archive {name}")
            continue
        with urlopen(item["url"], timeout=45) as r:
            raw = r.read(32_000_000)
        if sha(raw) != item["sha256"]:
            raise ValueError(f"Unexpected download {name}")
        with dest.open("xb") as f:
            f.write(raw)


def sheet(z, name, cols):
    with ZipFile(BytesIO(z.read(name))) as wb:
        xml = ElementTree.fromstring(wb.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in xml.findall(".//{*}row")[1:]:
        cells = {c.attrib["r"][0]: c.findtext("{*}v") for c in r.findall("{*}c")}
        if cells.get(cols[0]) is not None:
            rows.append([float(cells[k]) for k in cols])
    return np.array(rows, float)


def history(name, d):
    col, fmt, target, day = CLOCKS[name]
    ts = pd.to_datetime(d[col], format=fmt)
    if name == "steel":
        # In this archive midnight is written at the end of the preceding date.
        ts = ts + pd.to_timedelta(
            (ts.dt.hour.eq(0) & ts.dt.minute.eq(0)).astype(int), unit="D"
        )
    if not ts.diff().iloc[1:].eq(pd.Timedelta(days=1) / day).all():
        raise ValueError("Non-contiguous clock")
    tick = ts.dt.hour * 60 + ts.dt.minute
    y = d[target].astype(float)
    cols = [
        ts.dt.dayofweek,
        np.sin(2 * np.pi * tick / 1440),
        np.cos(2 * np.pi * tick / 1440),
        np.sin(2 * np.pi * ts.dt.dayofyear / 365.25),
        np.cos(2 * np.pi * ts.dt.dayofyear / 365.25),
    ]
    for lag in sorted({1, 2, day, 7 * day}):
        cols.append(y.shift(lag))
    start = 7 * day
    return np.column_stack(cols)[start:], y.to_numpy()[start:], np.arange(start, len(y))


def data(root, task):
    name = "energy" if task in ("heating", "cooling") else task
    raw = (root / (name + ".zip")).read_bytes()
    if sha(raw) != SOURCES[name]["sha256"]:
        raise ValueError("Archive changed")
    with ZipFile(BytesIO(raw)) as z:
        if name in CLOCKS:
            member = dict(
                bike="day.csv",
                solar="energydata_complete.csv",
                steel="Steel_industry_data.csv",
            )[name]
            return history(name, pd.read_csv(z.open(member)))
        if name == "mpg":
            d = pd.read_csv(
                z.open("auto-mpg.data"),
                sep=r"\s+",
                header=None,
                usecols=range(8),
                na_values="?",
            ).dropna()
            return d.iloc[:, 1:].to_numpy(float), d[0].to_numpy(float), d[6].to_numpy()
        if name == "estate":
            a = sheet(z, "Real estate valuation data set.xlsx", "BCDEFGH")
            keys = np.floor(100 * a[:, 4:6])
        elif name == "energy":
            a = sheet(
                z, "ENB2012_data.xlsx", "ABCDEFGH" + ("I" if task == "heating" else "J")
            )
            keys = a[:, :5]
        else:
            if name == "power":
                a = sheet(z, "CCPP/Folds5x2_pp.xlsx", "ABCDE")
            elif name == "wine":
                a = pd.read_csv(z.open("winequality-red.csv"), sep=";").to_numpy(float)
            elif name == "abalone":
                d = pd.read_csv(z.open("abalone.data"), header=None)
                a = np.column_stack([pd.get_dummies(d[0], dtype=float), d.iloc[:, 1:]])
            else:
                raise ValueError("Unknown task")
            keys = a[:, :-1]
    return (
        a[:, :-1],
        a[:, -1],
        np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1),
    )


def split(task, g):
    if task in CLOCKS:
        edge = len(g) * 4 // 5
        fit, test = np.arange(edge - 1), np.arange(edge, len(g))
        folds = list(TimeSeriesSplit(4, gap=1).split(fit))
    elif task == "mpg":
        years = np.unique(g)
        fit, test = np.flatnonzero(g < years[-3]), np.flatnonzero(g >= years[-3])
        folds = [
            (np.flatnonzero(g[fit] < yr), np.flatnonzero(g[fit] == yr))
            for yr in years[-7:-3]
        ]
    else:
        if task in ("heating", "cooling"):
            fit, test = np.flatnonzero(g % 4 != 1), np.flatnonzero(g % 4 == 1)
        else:
            fit, test = next(GroupKFold(5).split(g, groups=g))
        folds = list(GroupKFold(4).split(fit, groups=g[fit]))
    for a, b in [(fit, test)] + [(fit[i], fit[j]) for i, j in folds]:
        if not len(a) or not len(b) or np.intersect1d(g[a], g[b]).size:
            raise ValueError("Empty split or unit overlap")
        if (task in CLOCKS or task == "mpg") and max(g[a]) >= min(g[b]):
            raise ValueError("Rows out of order")
    return fit, test, folds
