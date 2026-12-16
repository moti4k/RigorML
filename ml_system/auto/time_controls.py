"""Matched controls for seasonal memory, extra input, filtering and delayed observations."""

from time import perf_counter
from hashlib import sha256
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from . import time_features as ft, time_eval as tc
from ..deep_eda.checks import holm


PAIRS = (("history", "source"), ("source", "state"), ("history", "delayed"))


def bank(x, y, p, h):
    t = np.arange(len(y))
    cols = [
        ft.control(y, p, True),
        *[ft.lag(y, k) for k in range(25) if k not in (0, 1, 2, 3, 6, 12)],
        *[ft.lag(y, i * p - h) for i in range(1, 8)],
        y - ft.lag(y, 6),
    ]
    for period in (p / 3, p / 4, p * 7):
        a = 2 * np.pi * t / period
        cols.extend((np.cos(a), np.sin(a)))
    result = {"history": np.column_stack(cols)}
    for delayed in (False, True):
        z = ft.lag(x, p) if delayed else x
        direct = np.column_stack(
            [
                result["history"],
                ft.mechanism("lags", z, y, p, True, p),
                z - ft.lag(z, 6),
            ]
        )
        if not delayed:
            result["source"] = direct
        result["delayed" if delayed else "state"] = np.column_stack(
            [direct, ft.local_linear(z, 7 * p)]
        )
    return result


def compare(x, y, p, h=6, seconds=2.0, seed=2701):
    start = perf_counter()
    designs = bank(x, y, p, h)
    setup = perf_counter() - start
    rows = {}
    for model in ("ridge", "boost"):
        folds = []
        for j, (train, test) in enumerate(tc.windows(len(y), p, h)[1:]):
            train = train[train >= 8 * p]
            costs = {}
            losses = {}
            hashes = {}
            for name, d in designs.items():
                start = perf_counter()
                if model == "ridge":
                    pred = tc.fit(d, y, train, test, h)
                else:
                    fit = HistGradientBoostingRegressor(
                        max_iter=64,
                        max_leaf_nodes=15,
                        l2_regularization=1,
                        learning_rate=0.1,
                        early_stopping=False,
                        random_state=seed,
                    )
                    fit.fit(d[train], y[train + h])
                    pred = fit.predict(d[test])
                costs[name] = perf_counter() - start
                hashes[name] = sha256(pred.astype("<f8").tobytes()).hexdigest()
                losses[name] = (y[test + h] - pred) ** 2
            comparisons = {
                b: tc.evidence(losses[a], losses[b], {}, max(4 * h, p), seed + 1 + j)
                for a, b in PAIRS
            }
            folds.append(
                dict(
                    prediction_sha256=hashes,
                    fit_rows=len(train),
                    rows=len(test),
                    costs=costs,
                    overrun=max(costs.values()) + setup > seconds,
                    rmse={k: tc.rmse(v) for k, v in losses.items()},
                    comparisons=comparisons,
                )
            )
        rows[model] = folds
    return dict(models=rows, setup=setup)


def adjust(reports):
    tests = []
    for name, r in reports.items():
        for model, folds in r["models"].items():
            for a, b in PAIRS:
                p = [v["p"] for f in folds for v in f["comparisons"][b]["tests"]]
                gain = [f["comparisons"][b]["gain"] for f in folds]
                tests.append(
                    dict(
                        series=name,
                        model=model,
                        reference=a,
                        change=b,
                        gain=gain,
                        p=None if None in p else max(p),
                    )
                )
    for test, p in zip(tests, holm([t["p"] for t in tests])):
        test["p_holm"] = p
        test["both_positive"] = min(test["gain"]) > 0
    return tests
