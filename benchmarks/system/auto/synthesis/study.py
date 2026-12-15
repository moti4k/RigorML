"""One split at a time. Export proposed corrections before accessing test targets."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from ml_system.auto import synthesis, seal

HERE = Path(__file__).parent
INPUTS = HERE / "inputs.json"
SIMPLE = ["boost", "trees", "mean"]
LINEAR = SIMPLE + ["shared_0", "custom_0"]
SHORT = LINEAR + ["shared_1", "custom_1"]
MENUS = dict(
    simple=SIMPLE,
    linear=LINEAR,
    generic=SIMPLE + ["shared_0", "shared_1", "shared_3"],
    short=SHORT,
    deep=SHORT + ["shared_3", "custom_3"],
)


def signals(name, x):
    if name == "airfoil":
        return dict(
            reduced=x.frequency * x["chord-length"] / x["free-stream-velocity"],
            relative_thickness=x["suction-side-displacement-thickness"]
            / x["chord-length"],
        )
    if name == "fiat":
        return dict(
            daily_use=x.km / np.maximum(1, x.age_in_days),
            depreciation=np.log1p(x.age_in_days / 365) * np.log1p(x.km / 1000),
        )
    if name == "concrete":
        binder = x.Cement + x.BlastFurnaceSlag + x.FlyAsh
        return dict(hydration=x.Water / binder, curing=np.log1p(x.Age))
    if name == "diamonds":
        volume = x.x * x.y * x.z
        return dict(
            mass_per_box=x.carat / volume.where(volume > 0, np.inf),
            shape=abs(x.x - x.y) / np.maximum(x.x + x.y, 1e-8),
        )
    if name == "superconductivity":
        return dict(
            shift=x.wtd_mean_atomic_mass - x.mean_atomic_mass,
            dispersion=x.std_atomic_mass / x.mean_atomic_mass,
        )
    if name == "wine":
        return dict(
            bound=x.total_sulfur_dioxide - x.free_sulfur_dioxide,
            acid=x.volatile_acidity / x.fixed_acidity,
        )
    raise ValueError(name)


def fetch(root, task):
    tid = task["task"]
    for ext, digest in task["sha256"].items():
        if seal.sha(root / f"{tid}.{ext}") != digest:
            raise ValueError("Unexpected data or split")
    data = pd.read_parquet(root / f"{tid}.pq")
    folds = pd.read_csv(
        root / f"{tid}.arff",
        skiprows=8,
        header=None,
        names=["side", "row", "repeat", "fold"],
    )
    return data, folds[folds.repeat == 0]


def indices(rows, fold, n):
    r = rows[rows.fold == fold]
    if not np.array_equal(np.sort(r.row), np.arange(n)) or set(r.side) != {
        "TRAIN",
        "TEST",
    }:
        raise ValueError("Invalid partition")
    train = r.row[r.side == "TRAIN"].to_numpy()
    test = r.row[r.side == "TEST"].to_numpy()
    a, b, c = np.split(
        np.random.default_rng(32000 + fold).permutation(train),
        [len(train) // 5, 2 * (len(train) // 5)],
    )
    return c, b, a, test


def prep(x, fit):
    num = x.select_dtypes(include="number")
    parts = [num.to_numpy(dtype=float)]
    cat = x.drop(columns=num.columns)
    if len(cat.columns):
        enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(
            cat.iloc[fit]
        )
        parts.append(enc.transform(cat))
    return np.column_stack(parts)


def train(x, train_y, derive_y, parts, name):
    f, d, v, t = parts
    tic = process_time()
    X = prep(x, f)
    q = np.r_[d, v, t]
    boost = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.08, early_stopping=False, random_state=32
    ).fit(X[f], train_y)
    trees = ExtraTreesRegressor(n_estimators=128, random_state=32, n_jobs=1).fit(
        X[f], train_y
    )
    a = boost.predict(X[q])
    members = np.array([tree.predict(X[q]) for tree in trees.estimators_])
    b = members.mean(0)
    base = (a + b) / 2
    shared = pd.DataFrame(dict(mean=base, delta=a - b, spread=members.std(0)))
    pred = dict(boost=a, trees=b, mean=base)
    costs = dict(simple=process_time() - tic)
    models = {}
    cut = len(d)
    for kind in ("shared", "custom"):
        tic = process_time()
        frame = shared
        if kind == "custom":
            frame = shared.assign(**signals(name, x.iloc[q].reset_index(drop=True)))
        for j, m in enumerate(synthesis.derive(frame.iloc[:cut], base[:cut], derive_y)):
            if j == 2:
                continue
            key = f"{kind}_{j}"
            models[key] = m
            pred[key] = synthesis.predict(m, frame, base)
            costs[key] = process_time() - tic
            tic = process_time()
    return pd.DataFrame(pred, index=q).loc[np.r_[v, t]], costs, models


def rmse(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2) ** 0.5)


def run(root, output):
    output.mkdir(mode=0o700)
    tasks = json.loads(INPUTS.read_bytes())
    all_rows = []
    for task in tasks:
        data, rows = fetch(root, task)
        y = data.pop(task["target"]).to_numpy(dtype=float)
        for fold in range(3):
            f, d, v, t = parts = indices(rows, fold, len(data))
            name = task["name"]
            p, cost, models = train(data, y[f], y[d], parts, name)
            if not np.isfinite(p.values).all():
                raise ValueError("Invalid predictions")
            dev = {k: rmse(p.loc[v, k], y[v]) for k in p}
            key = f"{name}-{fold}"
            np.savez(output / f"{key}.npz", **{k: p.loc[t, k].to_numpy() for k in p})
            report = dict(
                name=name,
                fold=fold,
                rows=list(map(len, parts)),
                check=dev,
                cpu=cost,
                selected={k: min(opts, key=dev.get) for k, opts in MENUS.items()},
                outputs=seal.sha(output / f"{key}.npz"),
                models=seal.save(output / f"{key}.json", models),
                terms={k: synthesis.describe(m) for k, m in models.items()},
                attempted={k: m["evaluated"] for k, m in models.items()},
            )
            print(key, report["selected"]["deep"], flush=True)
            all_rows.append(report)
    print(
        seal.save(output / "decisions.json", dict(files=fingerprints(), runs=all_rows))
    )


def fingerprints():
    return [seal.sha(p) for p in (INPUTS, __file__, synthesis.__file__)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.raw, args.out)
