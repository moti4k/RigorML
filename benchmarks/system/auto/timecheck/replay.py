"""Reproduce the fixed panel using local archive files. Store aggregate scores only."""

from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
import pandas as pd

from ml_system.auto import timecheck, seal

FILES = {
    "ETTh1.csv": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2.csv": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "seoul.zip": "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
    "appliances.zip": "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
}


def load(path):
    if seal.sha(path) != FILES[path.name]:
        raise ValueError("Archive digest mismatch")
    d = pd.read_csv(path, encoding="latin1")
    if path.name == "seoul.zip":
        clock = pd.to_datetime(d.Date, format="%d/%m/%Y") + pd.to_timedelta(
            d.Hour, unit="h"
        )
        a, b, period = d["Temperature(°C)"], d["Rented Bike Count"], 24
    else:
        clock = pd.to_datetime(d.date)
        if path.name == "appliances.zip":
            a, b, period = d.T1, d.Appliances, 144
        else:
            a, b, period = d.HUFL, d.OT, 24
    if not (clock.diff().iloc[1:].dt.total_seconds() == 86400 // period).all():
        raise ValueError("Unexpected sampling interval")
    return np.arange(len(d)), a.to_numpy(), b.to_numpy(), period


def main():
    parser = ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports = {}
    for name in FILES:
        t, x, y, p = load(args.raw / name)
        result = timecheck.analyze(t, x, y, horizon=6, period=p)
        reports[name] = result
        print(name, result["transfer"], result["overrun"], flush=True)
    panel = timecheck.adjust_panel(reports)
    with args.output.open("xb") as f:
        f.write(seal.encode(dict(files=FILES, reports=reports, panel=panel)))
    print(json.dumps([row for row in panel if row["passes"]]))


if __name__ == "__main__":
    main()
