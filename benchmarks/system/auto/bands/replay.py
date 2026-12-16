"""Reproduce the two-city, four-origin retrospective interval study."""

import argparse
from datetime import timedelta
from pathlib import Path
import pandas as pd
from ml_system.auto import bands
from ml_system.auto.seal import sha, save
from ..acquisition import seoul, transfer


def forecasts(counts, origin):
    start = origin - timedelta(days=56)
    grid = pd.date_range(start, periods=147 * 24, freq="h")
    observed = counts.reindex(grid)
    point = counts.reindex(grid - timedelta(days=7))
    return [
        [i // 24, float(y), float(p)]
        for i, (y, p) in enumerate(zip(observed, point))
        if pd.notna(y) and pd.notna(p)
    ]


def replay(washington, korea):
    if sha(washington) != transfer.BIKE or sha(korea) != seoul.DATA:
        raise ValueError("Expected the two exact UCI archives")
    dc = transfer.read(washington)
    ix = pd.to_datetime(dc.dteday) + pd.to_timedelta(dc.hr, unit="h")
    grid, y = seoul.read(korea)
    cases = {}
    for city, year, counts in [
        ("dc", 2012, pd.Series(dc.cnt.to_numpy(), index=ix)),
        ("seoul", 2018, pd.Series(y.to_numpy(), index=grid)),
    ]:
        for month in (6, 9):
            origin = pd.Timestamp(year, month, 1)
            rows = forecasts(counts, origin)
            report = bands.audit(rows, start=56, window=28, block=7, comparisons=4)
            alternative = bands.audit(
                rows, start=56, window=28, block=7, comparisons=4, delay=2
            )
            cal = report["calibration"]["all"]["n"]
            check = report["check"]["all"]["n"]
            validity = report["score_reduction"]["percentiles"][0] > 0 and all(
                report["check"][g] and report["check"][g]["rolling"]["coverage"] >= 0.88
                for g in ("all", "high")
            )
            cases[f"{city}-{origin.date()}"] = dict(
                missing_calibration=56 * 24 - cal,
                missing_check=91 * 24 - check,
                follow_up=bands.audit(
                    rows, start=56, window=56, block=7, comparisons=4, condition=True
                ),
                primary=report,
                one_more_day=alternative,
                passes=bool(validity),
            )
    return dict(
        dc_sha256=transfer.BIKE,
        seoul_sha256=seoul.DATA,
        protocol=sha(Path(__file__).with_name("PROTOCOL.md")),
        follow_protocol=sha(Path(__file__).with_name("FOLLOWUP.md")),
        engine=sha(bands.__file__),
        replay=sha(__file__),
        cases=cases,
        recommend_replication=all(c["passes"] for c in cases.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("washington", "seoul", "report"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    print(save(args.report, replay(args.washington, args.seoul)))
