"""One IID regression example. Only the evaluator needs to read the full table."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from ml_system.auto import open_search, seal, synthesis

NAMES = ("forest", "affine", "composed", "exchangeable")


def solver(exchange, out):
    info = json.loads((exchange / "schema.json").read_bytes())
    if (info["metric"], info["split"]) != ("rmse", "iid"):
        raise ValueError("This example is for the independent regression fixture")
    rows = pd.read_csv(exchange / "fit.csv")
    query = pd.read_csv(exchange / "query.csv", dtype={"token": str})
    y = rows.pop(info["target"])
    token = query.pop("token")
    fit, correction = np.split(
        np.random.default_rng(16).permutation(len(rows)), [len(rows) * 2 // 3]
    )
    base = ExtraTreesRegressor(n_estimators=64, n_jobs=1, random_state=33).fit(
        rows.iloc[fit], y.iloc[fit]
    )
    p = base.predict(query)
    stages = list(
        synthesis.derive(
            rows.iloc[correction],
            base.predict(rows.iloc[correction]),
            y.iloc[correction],
        )
    )
    # A custom symmetry challenge outside the grammar. Swap the first two
    # coordinates at prediction time. The synthetic fixture has this symmetry.
    swapped = query.copy()
    swapped[["a", "b"]] = query[["b", "a"]].to_numpy()
    values = (
        p,
        synthesis.predict(stages[0], query, p),
        synthesis.predict(stages[-1], query, p),
        (p + base.predict(swapped)) / 2,
    )
    out.mkdir(mode=0o700)
    seal.save(
        out / "proposals.json",
        dict(
            models=stages,
            solver=seal.sha(__file__),
            engine=seal.sha(synthesis.__file__),
        ),
    )
    for name, pred in zip(NAMES, values):
        pd.DataFrame(dict(token=token, prediction=pred)).to_csv(
            out / f"{name}.csv", index=False
        )


def evaluate(root):
    data = root / "input.csv"
    card = json.loads(Path(__file__).with_name("open.json").read_bytes())
    exchange = root / "exchange"
    open_search.export(exchange, data, card)
    with threadpool_limits(limits=1):
        for folder in ("first", "repeat"):
            solver(exchange, root / folder)
    files = ["proposals.json", *[f"{name}.csv" for name in NAMES]]
    if any(
        seal.sha(root / "first" / k) != seal.sha(root / "repeat" / k) for k in files
    ):
        raise ValueError("Independent refit changed")
    entries = [(name, Path(__file__), root / "first" / f"{name}.csv") for name in NAMES]
    key = open_search.freeze(
        root / "grade", data, card, entries, control="forest", builtin=False
    )
    return open_search.audit(root / "grade", data, key, entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    print(json.dumps(evaluate(cli.parse_args().root), indent=2))
