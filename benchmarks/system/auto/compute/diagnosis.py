"""Exploratory replay after seeing the panel. No model fits, borrowing or policy change."""

import argparse
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto import open_search, portfolio, stacking
from ml_system.auto.seal import load, save, sha
from . import replay, run


def rescale(values, y, units):
    """Multiply the original quadratic penalty by min(1, best checking log loss)."""
    losses = -np.log(values[np.arange(len(y)), y, :]).mean(axis=0)
    scale = float(np.clip(losses.min(), 1e-12, 1))
    # The solver receives the denominator of its penalty. Keep actual counts separate.
    weights, gap = stacking.solve(values, y, "log_loss", units / scale)
    return weights, scale, gap


def allocate(folder, row):
    arm = row["arms"]["hybrid"]
    if arm["timeout"] or "embedded" not in arm["outputs"]:
        raise ValueError("This diagnosis needs all five forecasts")
    p = folder / "hybrid"
    if (
        sha(p / "predictions.npz") != arm["sha256"]
        or sha(folder / "masked.csv") != row["masked"]
    ):
        raise ValueError("Changed inputs")
    card = load(folder / "card.json", row["card"])
    d = open_search.design(folder / "masked.csv", card)
    if run.layout(d) != row["layout"]:
        raise ValueError("Different query layout")
    bank = {}
    for key in ["native", *run.recipes.ORDER]:
        bank[key] = open_search.native(
            (key, Path(run.recipes.__file__), p / (key + ".csv")), d
        )[1]
    with np.load(p / "predictions.npz", allow_pickle=False) as arrays:
        bank["external"] = arrays["embedded"]
        for label in ("local", "stack"):
            original = arrays["hybrid" if label == "stack" else "local"]
            restored = portfolio.blend(bank, arm["info"][label]["weights"])
            if not np.allclose(original, restored, rtol=0, atol=1e-12):
                raise ValueError(
                    "Components no longer reproduce the registered allocation"
                )
    _, keep = stacking.partition(d)
    ix = d.check[keep]
    keys = sorted(bank)
    arr = np.stack([bank[k][keep] for k in keys], axis=-1)
    if len(keys) != arm["info"]["stack"]["distinct"]:
        raise ValueError("This diagnostic requires distinct models")
    units = len(np.unique(d.units[ix]))
    weights, scale, gap = rescale(arr, d.y[ix], units)
    w = dict(zip(keys, map(float, weights)))
    mixed = portfolio.blend(bank, {k: v for k, v in w.items() if v > 0})
    return (
        card,
        mixed[len(d.check) :],
        dict(weights=w, scale=scale, gap=gap, units=units),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = load(args.run / "scores.json", replay.ARCHIVE)
    replay.verify(report)
    records = {}
    for seed in run.SEEDS:
        rows = []
        for name in run.FILES:
            key = f"{name}-{seed}"
            row = report["runs"][key]
            with threadpool_limits(1):
                card, forecast, info = allocate(args.run / key, row)
            frame = pd.read_csv(StringIO(run.table(args.raw, name).to_csv(index=False)))
            d = run.Design(frame, run.contract(card))
            if run.layout(d) != row["layout"]:
                raise ValueError("Different audit layout")
            value = float(run.evaluate(d, "table", d.audit, forecast).mean())
            records[key] = dict(**info, loss=value)
            rows.append(dict(loss=dict(**row["loss"], scaled=value)))
        for ref in ("hybrid", "flaml"):
            print(seed, ref, run.paired(rows, ref, "scaled"))
    print(
        save(args.output, dict(exploratory=True, source=replay.ARCHIVE, runs=records))
    )


if __name__ == "__main__":
    main()
