"""Generate task-specific quadratic features from training residuals in an Auto export."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import seal

PLAIN = ("linear", "trees", "radial", "squares")
AXES = ("pca", "random")
LEARNED = ("residual", "bounded")


def directions(x, residual, count=4):
    """x has centered standardized columns. Directions are in those coordinates."""
    n, p = x.shape
    eigen, vectors = np.linalg.eigh(x.T @ x / n)
    whitening = (vectors / np.sqrt(np.maximum(eigen, 0) + 0.1)) @ vectors.T
    z = x @ whitening
    result = []
    for i, r in enumerate(residual.T):
        weight = r - r.mean()
        operator = (z.T * weight) @ z / n
        values, axes = np.linalg.eigh((operator + operator.T) * 0.5)
        for j in np.argsort(-abs(values), kind="stable")[:count]:
            w = whitening @ axes[:, j]
            w *= 1 if w[np.argmax(abs(w))] >= 0 else -1
            result.append(dict(response=i, moment=float(values[j]), weights=w.tolist()))
    return result


def propose(train, y, query, classes=1, *, seed=551, count=4):
    train, y, query = map(np.asarray, (train, y, query))
    if (
        train.ndim != 2
        or query.ndim != 2
        or not train.shape[1]
        or train.shape[1] != query.shape[1]
        or y.shape != (len(train),)
        or min(len(train), len(query)) < 1
        or type(count) is not int
        or count < 1
    ):
        raise ValueError("Check training dimensions, feature names and direction count")
    if any(not np.isfinite(v).all() or abs(v).max() > 1e30 for v in (train, query, y)):
        raise ValueError("Supply finite numeric inputs on a safe scale")
    if classes > 1 and not np.array_equal(np.unique(y), np.arange(classes)):
        raise ValueError("Expected all response labels in training")
    scale = StandardScaler().fit(train)
    n, p = train.shape
    x = scale.transform(train)
    both = np.vstack([x, scale.transform(query)])
    predictions = {}

    def fit(name, features, tree=False):
        if tree:
            model = (ExtraTreesClassifier if classes > 1 else ExtraTreesRegressor)(
                n_estimators=96, min_samples_leaf=2, random_state=seed, n_jobs=1
            )
        else:
            model = LogisticRegression(max_iter=1500) if classes > 1 else Ridge(alpha=1)
        model.fit(features[:n], y)
        if classes > 1:
            raw = model.predict_proba(features)
            raw = (raw + 0.5 / n) / (1 + classes * 0.5 / n)
        else:
            raw = model.predict(features)[:, None]
        predictions[name] = raw[n:]
        return raw[:n]

    base = fit("linear", both)
    residual = (
        (np.eye(classes)[y.astype(int)] - base)[:, :-1]
        if classes > 1
        else y[:, None] - base
    )
    fit("trees", both, True)
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(n, size=min(n, 256), replace=False)]

    def normalize(arr):
        return StandardScaler().fit(arr[:n]).transform(arr)

    fit("radial", normalize(rbf_kernel(both, centers, gamma=0.5 / p)))

    def augment(name, projection):
        fit(name, np.column_stack([both, normalize(projection**2)]))

    augment("squares", both)
    k = min(count, p) * residual.shape[1]
    # Repeat PCA axes only up to the number of distinct orthogonal directions.
    augment("pca", both @ np.linalg.eigh(x.T @ x)[1][:, ::-1][:, :k])
    augment("random", both @ rng.normal(size=(p, k)))
    report = dict(mean=scale.mean_.tolist(), scale=scale.scale_.tolist(), directions={})
    for name, r in (
        ("residual", residual),
        ("bounded", np.tanh(residual / np.maximum(residual.std(axis=0), 1e-12))),
    ):
        axes = directions(x, r, count)
        report["directions"][name] = axes
        augment(name, both @ np.array([a["weights"] for a in axes]).T)
    return predictions, report


def export(root, output, expected, seed, count):
    schema = seal.load(root / "schema.json", expected)

    def read(key):
        path = root / (key + ".csv")
        if seal.sha(path) != schema[key]:
            raise ValueError("Changed exchange data")
        return pd.read_csv(path, dtype={"token": str})

    fit = read("fit")
    query = read("query")
    tokens = query.pop("token")
    target = fit.pop(schema["target"])
    if (
        not fit.columns.equals(query.columns)
        or {"__unit", "__series"}.intersection(fit)
        or not tokens.is_unique
        or tokens.isna().any()
    ):
        raise ValueError("Use an iid numeric exchange with identical ordered columns")
    labels = schema["labels"]
    y = pd.Index(labels).get_indexer(target) if labels else target.to_numpy(float)
    with threadpool_limits(limits=1):
        forecasts, meta = propose(
            fit.to_numpy(float),
            y,
            query.to_numpy(float),
            len(labels) if labels else 1,
            seed=seed,
            count=count,
        )
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    hashes = {}
    for name, p in forecasts.items():
        frame = pd.DataFrame(p, columns=schema["columns"][1:])
        frame.insert(0, "token", tokens)
        path = output / (name + ".csv")
        frame.to_csv(path, index=False, mode="x")
        hashes[name] = seal.sha(path)
    return seal.save(
        output / "directions.json",
        dict(
            exchange=expected,
            source=seal.sha(__file__),
            seed=seed,
            count=count,
            columns=list(fit),
            labels=labels,
            forecasts=hashes,
            **meta,
        ),
    )


def bind(cmds):
    p = cmds.add_parser(
        "directions",
        help="Propose squared projections from numeric iid training residuals",
    )
    p.add_argument("exchange", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expect", required=True)
    p.add_argument("--seed", type=int, default=551)
    p.add_argument("--count", type=int, default=4)


def main(a):
    print(
        json.dumps(
            dict(receipt=export(a.exchange, a.output, a.expect, a.seed, a.count))
        )
    )
