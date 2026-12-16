"""Public event stream diagnostics with two clocks and an independent later day."""

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import excitation as h, seal, venue

MODES = ("arrival", "visible", "floor", "event")
BURN = slice(h.TRIM, -h.TRIM)


def group(event, receipt, start):
    """Fixed units for the last three clocks. Only the exchange oracle ignores receipt."""
    event, ready = venue.clocks(event, receipt)
    ticks, index = np.unique(event, return_inverse=True)
    earliest = np.full(len(ticks), venue.FAR, np.int64)
    np.minimum.at(earliest, index, ready)
    values = {"arrival": h.counts(np.sort(ready), start)}
    for name, times in (
        ("visible", earliest),
        ("floor", np.maximum(earliest, ticks + 50_000)),
        ("event", ticks),
    ):
        bins = (times - start) // h.BIN
        values[name] = np.bincount(bins[(bins >= 0) & (bins < h.DAY)], minlength=h.DAY)
    return {k: x.astype(np.int32) for k, x in values.items()}


def load(path, start):
    df = pd.read_csv(path, usecols=["timestamp", "local_timestamp"])
    t, r = df.timestamp.to_numpy(), df.local_timestamp.to_numpy()
    if not len(t) or r.min() < start or r.max() >= start + 86400 * venue.SECOND:
        raise ValueError("Both inputs must cover the same declared UTC receipt day")
    if r.min() > start + 60 * venue.SECOND or r.max() < start + 86340 * venue.SECOND:
        raise ValueError(
            "Expected activity in the first and last minute of each daily feed"
        )
    return group(t, r, start)


def train(days):
    # Filter inside each day. Concatenating raw time lines would bridge disconnected sessions.
    x = np.concatenate(
        [np.column_stack((h.kernels(a), h.kernels(b)))[BURN] for a, b in days]
    )
    y = np.concatenate([a[BURN] for a, _ in days])
    return dict(local=h.fit(x[:, :2], y), cross=h.fit(x, y))


def score(a, b, params):
    y = a[BURN]
    own = h.kernels(a)[BURN]
    peer = h.kernels(b)[BURN]
    local = h.score(y, h.predict(params["local"], own))
    cross = h.score(y, h.predict(params["cross"], np.column_stack((own, peer))))
    return dict(
        local=float(local.mean()),
        cross=float(cross.mean()),
        difference=float((cross - local).mean()),
        hours_better=int(
            sum(
                z.mean() > 0
                for z in np.split(np.pad(cross - local, (h.TRIM, h.TRIM)), 24)
            )
        ),
        groups=int(y.sum()),
        zeros=int((y == 0).sum()),
    )


def analyze(days, query):
    result = {}
    for i, name in enumerate(("first", "second")):
        result[name] = {}
        for mode in MODES:
            params = train([(pair[i][mode], pair[1 - i][mode]) for pair in days])
            result[name][mode] = dict(
                weights=params,
                tests=[
                    score(pair[i][mode], pair[1 - i][mode], params) for pair in query
                ],
            )
    return result


def bind(cmds):
    p = cmds.add_parser(
        "intensity", help="Compare two public event streams on complete UTC days"
    )
    for group in ("fit", "test"):
        p.add_argument(
            "--" + group,
            nargs=3,
            action="append",
            metavar=("UTC_DATE", "FIRST", "SECOND"),
            required=True,
        )
    p.add_argument("--output", type=Path, required=True)


def main(args):
    units = 0
    inputs = []
    dates = [date.fromisoformat(t) for t, _, _ in args.fit + args.test]
    if dates != sorted(set(dates)):
        raise ValueError("Use unique increasing days. Keep all test days after fitting")
    days = []
    for d, (_, first, second) in zip(dates, args.fit + args.test):
        start = (d - date(1970, 1, 1)).days * 86400 * venue.SECOND
        ids = [seal.sha(p) for p in (first, second)]
        if ids[0] == ids[1]:
            raise ValueError("Duplicate feed on the same day")
        pair = [load(p, start) for p in (first, second)]
        if ids != [seal.sha(p) for p in (first, second)]:
            raise ValueError("Inputs changed during parsing")
        inputs.append(dict(day=d.isoformat(), sha256=ids))
        units += sum(int(feed["arrival"].sum()) for feed in pair)
        days.append(pair)
    n = len(args.fit)
    with threadpool_limits(limits=1):
        try:
            result = analyze(days[:n], days[n:])
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
    receipt = seal.save(
        args.output,
        dict(
            inputs=inputs,
            fit_days=n,
            results=result,
            code={
                Path(p).name: seal.sha(p)
                for p in (__file__, h.__file__, venue.__file__)
            },
            scope="Arrival-group log scores. Event time is an unavailable diagnostic. Check gaps and common shocks.",
        ),
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                groups=units,
                units="nats per 100 ms bin",
                output=str(args.output),
            )
        )
    )
