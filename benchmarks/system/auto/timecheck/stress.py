"""Sensitivity to a better seasonal control and a nonlinear fit. Uses the same later periods."""

from pathlib import Path
import sys
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto import time_controls, seal
from . import replay


def main():
    directory, output = map(Path, sys.argv[1:])
    reports = {}
    with threadpool_limits(limits=1):
        for name in [*replay.FILES, "beijing"]:
            if name == "beijing":
                d = pd.read_csv(directory / "full.csv")
                x, y, p = d.PRES.to_numpy(float), d.TEMP.to_numpy(float), 24
            else:
                _, x, y, p = replay.load(directory / name)
            reports[name] = time_controls.compare(x, y, p)
            print(name, flush=True)
    tests = time_controls.adjust(reports)
    with output.open("xb") as f:
        f.write(seal.encode(dict(reports=reports, tests=tests)))


if __name__ == "__main__":
    main()
