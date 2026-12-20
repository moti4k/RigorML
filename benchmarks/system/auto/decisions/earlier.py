"""Recheck a component hypothesis on earlier, already used training periods."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from math import sqrt


def collect(path, dataset, wait):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from examples.research.boost_development import hourly_series
    from ml_system.auto import boost_study as model

    data = hourly_series(pd.read_csv(path), dataset).to_numpy(dtype=float)
    signature = sha256(path.read_bytes()).hexdigest()
    result = dict(dataset=dataset, delay=wait, data_sha256=signature)
    with threadpool_limits(limits=1):
        for tag, span in (("earlier", range(96, 64, -1)), ("recent", range(56, 0, -1))):
            rows = []
            for remaining in span:
                t = len(data) - remaining * 24
                a, b = [
                    model.forecast(data[:t], period=24, delay=wait, lead_lags=use)
                    for use in (False, True)
                ]
                y = data[t : t + 24]
                valid = np.isfinite(y)
                if not valid.any():
                    raise ValueError(f"No labels at origin {t}")
                options = dict(
                    ridge=a["ridge"],
                    ridge_lead=b["ridge"],
                    hist=a["hist"],
                    hist_lead=b["hist"],
                    neither=(a["ridge"] + a["hist"]) / 2,
                    both=(b["ridge"] + b["hist"]) / 2,
                    ridge_only=(b["ridge"] + a["hist"]) / 2,
                    hist_only=(a["ridge"] + b["hist"]) / 2,
                )
                rows.append(
                    dict(
                        origin=t,
                        rows=int(valid.sum()),
                        sse={
                            name: float(((y[valid] - v[valid]) ** 2).sum())
                            for name, v in options.items()
                        },
                    )
                )
            result[tag] = rows
    return result


def summarize(report):
    result = {}
    for key in ("earlier", "recent"):
        rows = report[key]
        n = sum(r["rows"] for r in rows)
        result[key] = dict(
            rows=n,
            rmse={m: sqrt(sum(r["sse"][m] for r in rows) / n) for m in rows[0]["sse"]},
        )
    return result


def verify():
    """Check the return to the original period before using the earlier comparison."""
    from math import isclose
    from . import clocks

    results = {}
    for case in clocks.study.SERIES:
        ds = int(case[4:])
        raw = json.loads((clocks.HERE / "components" / f"{ds}.json").read_bytes())
        pack = json.loads((clocks.HERE / "clocks" / f"{case}.json").read_bytes())
        if [r["delay"] for r in raw] != [1, 12]:
            raise ValueError("Missing or repeated scenario")
        for rep in raw:
            if rep["data_sha256"] != pack["data_sha256"] or rep["dataset"] != ds:
                raise ValueError("Changed source")
            start = pack["mask"][0]["origin"]
            if [r["origin"] for r in rep["earlier"]] != list(
                range(start - 32 * 24, start, 24)
            ):
                raise ValueError("Earlier periods overlap or have gaps")
            lag = rep["delay"]
            for arm, cols in (
                ("control", dict(hist="hist", ridge="ridge", neither="linear_mean")),
                (
                    "lead",
                    dict(hist_lead="hist", ridge_lead="ridge", both="linear_mean"),
                ),
            ):
                check = clocks.unpack(pack, f"{lag}-{arm}")["folds"][8:]
                for row, expected in zip(rep["recent"], check, strict=True):
                    if any(row[k] != expected[k] for k in ("origin", "rows")):
                        raise ValueError("Mismatched observations")
                    for k, v in cols.items():
                        if not isclose(
                            sqrt(row["sse"][k] / row["rows"]),
                            expected["scores"][v],
                            rel_tol=1e-10,
                            abs_tol=1e-10,
                        ):
                            raise ValueError("Failed component parity")
            results[f"{case}-{lag}"] = summarize(rep)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Recompute the included comparisons offline",
    )
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("dataset", nargs="?", type=int, choices=(275, 374, 560))
    cli.add_argument("output", type=Path, nargs="?")
    args = cli.parse_args()
    if args.verify:
        if any((args.folder, args.dataset, args.output)):
            cli.error("Use --verify alone")
        print(json.dumps(verify(), allow_nan=False, indent=2))
        return
    if not all((args.folder, args.dataset, args.output)):
        cli.error("Supply the data folder, dataset and new output path or use --verify")
    reports = [
        collect(args.folder / f"{args.dataset}.csv", args.dataset, d) for d in (1, 12)
    ]
    with args.output.open("x") as f:
        json.dump(reports, f, allow_nan=False)
    print(json.dumps([summarize(r) for r in reports], allow_nan=False))


if __name__ == "__main__":
    main()
