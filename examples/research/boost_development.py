"""Replay selected public development studies from local UCI exports."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system.auto import boost_study as b

STUDIES = (
    "275",
    "560",
    "374",
    "long275",
    "long560",
    "long374",
    "19",
    "186",
    "294",
    "597",
    "222",
    "2220",
    "frequent",
)


def hourly_series(d, n):
    """Build the same complete hourly grid for every issue-time experiment."""
    if n not in (275, 560, 374):
        raise ValueError("Expected a supported hourly series")
    if n == 275:
        t = pd.to_datetime(d.dteday) + pd.to_timedelta(d.hr, unit="h")
        y = pd.Series(d.cnt.to_numpy(), index=t).asfreq("h")
    if n == 560:
        t = pd.to_datetime(d.Date, dayfirst=True) + pd.to_timedelta(d.Hour, unit="h")
        y = pd.Series(d["Rented Bike Count"].to_numpy(), index=t).asfreq("h")
    if n == 374:
        t = pd.to_datetime(d.date, format="%Y-%m-%d%H:%M:%S")
        y = pd.Series(d.Appliances.to_numpy(), index=t).resample("h").sum(min_count=6)
        y = y.loc[y.index < y.index[-1].floor("D")]
    if y.index[-1].hour != 23 or not t.is_unique:
        raise ValueError("Check timestamps and the last day")
    return y


def go(
    folder,
    key,
    *,
    blend_delays=None,
    label_delay_hours=None,
    lead_lags=False,
    partial_fit=False,
):
    if (lead_lags or partial_fit) and label_delay_hours is None:
        raise ValueError("Declare the training delay for the clock experiment")
    if label_delay_hours is not None and (
        not key.startswith("long")
        or type(label_delay_hours) is not int
        or label_delay_hours < 0
    ):
        raise ValueError("Supply a nonnegative hourly delay on a long series")
    frequent = key == "frequent"
    long = key.startswith("long")
    n = 2220 if frequent else int(key.removeprefix("long"))
    path = folder / f"{222 if n==2220 else n}.csv"
    d = pd.read_csv(path)
    kw = dict(engines=list(b.ENGINES))
    if n in (275, 560, 374):
        y = hourly_series(d, n)
        result = b.run(
            pd.DataFrame({"timestamp": y.index, "value": y.to_numpy()}),
            dict(
                task="series",
                time="timestamp",
                step_seconds=3600,
                target="value",
                period=24,
                cycle=7,
                horizon=24,
                folds=64 if long else 8,
                stride=24 if long else 216,
                refresh=long and label_delay_hours is None,
                **(
                    {"delay": label_delay_hours}
                    if label_delay_hours is not None
                    else {}
                ),
                **({"lead_lags": True} if lead_lags else {}),
                **({"partial_fit": True} if partial_fit else {}),
                **({"blend_delays": blend_delays} if blend_delays is not None else {}),
                engines=["hist"] if long else kw["engines"],
            ),
        )
        result["start"] = str(y.index.min())
    else:
        target = {
            19: "class",
            186: "quality",
            294: "PE",
            597: "actual_productivity",
            222: "y",
            2220: "y",
        }[n]
        features = [c for c in d if c not in (target, "duration")]
        cats = d[features].select_dtypes(include="object").columns.tolist()
        if n == 19:
            cats = features
            kw.update(
                orders=dict(
                    buying=["low", "med", "high", "vhigh"],
                    maint=["low", "med", "high", "vhigh"],
                    doors=["2", "3", "4", "5more"],
                    persons=["2", "4", "more"],
                    lug_boot=["small", "med", "big"],
                    safety=["low", "med", "high"],
                )
            )
        if n == 597:
            d["date"] = pd.to_datetime(d.date, format="%m/%d/%Y")
            cats = ["quarter", "department", "day", "team"]
            features = cats + ["targeted_productivity", "smv"]
            kw.update(time="date")
        if n == 2220:
            d["sequence"] = np.arange(len(d))
            kw.update(time="sequence", recent_ticks=5652)
        result = b.run(
            d,
            dict(
                task="classification" if n in [19, 222, 2220] else "regression",
                target=target,
                features=features,
                categorical=cats,
                folds=16 if frequent else 4,
                **kw,
            ),
        )
    result["data_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("studies", choices=STUDIES, nargs="+")
    parser.add_argument("--blend-delays", type=int, nargs="+")
    parser.add_argument(
        "--label-delay-hours",
        type=int,
        help="Lag target observations in long studies. Explicit zero also skips early updates.",
    )
    parser.add_argument(
        "--lead-lags",
        action="store_true",
        help="Use the latest legal daily lags at each lead",
    )
    parser.add_argument(
        "--partial-fit",
        action="store_true",
        help="Train on the resolved part of a prior window",
    )
    args = parser.parse_args()
    if (args.lead_lags or args.partial_fit) and args.label_delay_hours is None:
        parser.error("Pass --label-delay-hours with the clock options")
    if args.label_delay_hours is not None and (
        args.label_delay_hours < 0
        or any(not name.startswith("long") for name in args.studies)
    ):
        parser.error("Use a nonnegative --label-delay-hours with long series only")
    if args.blend_delays and any(not name.startswith("long") for name in args.studies):
        parser.error("Use --blend-delays with long series only")
    args.output.mkdir(parents=True, exist_ok=True)
    for key in args.studies:
        dest = args.output / f"{key}.json"
        if dest.exists():
            raise FileExistsError(dest)
        result = go(
            args.folder,
            key,
            blend_delays=args.blend_delays,
            label_delay_hours=args.label_delay_hours,
            lead_lags=args.lead_lags,
            partial_fit=args.partial_fit,
        )
        with dest.open("x") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
        print(key, result["pooled"], flush=True)


if __name__ == "__main__":
    main()
