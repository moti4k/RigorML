"""Development-only text profiles and identical tabular fits across readers."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.svm import SVC

HERE = Path(__file__).parent
SOURCES = (17, 27, 52, 94, 159, 176, 267, 45)
TARGETS = (43, 151, 372, 327, 144, 161, 545, 468)
MENU = {
    "linear": "Standardized logistic regression C=0.3",
    "pairs": "Degree 2 polynomial features then logistic regression C=0.03",
    "lda": "LDA with automatic covariance shrinkage",
    "local": "15 neighbors with inverse distance weights",
    "radial": "RBF SVC C=3 with probability calibration",
    "extra": "96 extremely randomized trees, min leaf 2",
    "forest": "96 bootstrapped random forest trees, min leaf 2",
    "boost": "80 histogram boosting iterations, 15 leaves and L2=1",
}


def save(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifest():
    rows = json.loads((HERE / "sources.json").read_bytes())
    if tuple(x["id"] for x in rows) != SOURCES + TARGETS or len(
        {x["sha256"] for x in rows}
    ) != len(rows):
        raise ValueError("Unexpected families or repeated inputs")
    return rows


def load(root, spec):
    i = spec["id"]
    path = Path(root) / f"{i}.csv"
    if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Different UCI snapshot for {i}")
    raw = pd.read_csv(path, na_values=["?"])
    fields = spec["features"]
    if spec["target"] in fields or len(fields) != len(set(fields)):
        raise ValueError("Invalid feature contract")
    idx = np.random.default_rng(3900 + i).permutation(len(raw))[:2400]
    x = raw.iloc[idx][fields].reset_index(drop=True)
    label = raw.iloc[idx][spec["target"]]
    if label.isna().any():
        raise ValueError("Missing label")
    y = (
        (label > 0).astype(int).to_numpy()
        if i == 45
        else pd.factorize(label, sort=True)[0]
    )
    if set(y) != {0, 1}:
        raise ValueError("Expected two classes")
    g = pd.util.hash_pandas_object(x, index=False).to_numpy()
    return x, y, g


def folds(data, n, seed):
    x, y, g = data
    splits = list(
        StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(x, y, g)
    )
    for a, b in splits:
        if (
            np.intersect1d(g[a], g[b]).size
            or min(len(np.unique(y[s])) for s in (a, b)) < 2
        ):
            raise ValueError("Invalid split")
    return splits


def subset(data, idx):
    x, y, g = data
    return x.iloc[idx], y[idx], g[idx]


def split(data):
    a, b = folds(data, 4, 3901)[0]
    return subset(data, a), subset(data, b)


def prep(x):
    numeric = list(x.select_dtypes(include=np.number))
    nominal = [k for k in x if k not in numeric]
    return ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric,
            ),
            (
                "nominal",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                nominal,
            ),
        ]
    )


def model(name):
    config = dict(n_estimators=96, min_samples_leaf=2, n_jobs=1, random_state=3904)
    return {
        "linear": LogisticRegression(C=0.3, max_iter=1500),
        "pairs": make_pipeline(
            PolynomialFeatures(2, include_bias=False),
            LogisticRegression(C=0.03, max_iter=1500),
        ),
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "local": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "radial": SVC(C=3, probability=True, random_state=3904),
        "extra": ExtraTreesClassifier(**config),
        "forest": RandomForestClassifier(**config),
        "boost": HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=15,
            l2_regularization=1,
            early_stopping=False,
            random_state=3904,
        ),
    }[name]


def predict(training, x, name):
    frame, y, _ = training
    m = make_pipeline(prep(frame), StandardScaler(), model(name))
    p = m.fit(frame, y).predict_proba(x)[:, 1]
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    return np.clip(p, 1e-6, 1 - 1e-6)


def evaluate(data, name, test=None):
    start = perf_counter()
    x, y, _ = data
    if test is None:
        p = np.full(len(y), np.nan)
        for a, b in folds(data, 3, 3902):
            p[b] = predict(subset(data, a), x.iloc[b], name)
    else:
        p = predict(data, test[0], name)
        y = test[1]
    return dict(
        loss=float(log_loss(y, p)),
        seconds=perf_counter() - start,
        prediction=sha256(p.astype("<f8").tobytes()).hexdigest(),
    )


def describe(data):
    x, y, g = data
    z = StandardScaler().fit_transform(prep(x).fit_transform(x))
    n, d = z.shape
    # Use distinct input groups to avoid counting exact copies as local structure.
    _, keep = np.unique(g, return_index=True)
    u = z[keep]
    nn = NearestNeighbors(n_neighbors=5).fit(u).kneighbors(return_distance=False)
    base = y[keep].mean()
    agreement = (y[keep][nn] == y[keep, None]).mean()
    minority = min(y.mean(), 1 - y.mean())
    separation = np.abs(z[y == 1].mean(axis=0) - z[y == 0].mean(axis=0)).max()
    corr = np.abs(z.T @ z / n)
    np.fill_diagonal(corr, 0)
    values = dict(
        rows=n,
        width=d,
        minority=minority,
        missing=x.isna().to_numpy().mean(),
        duplicates=1 - len(keep) / n,
        discrete=np.mean([len(np.unique(v)) <= 10 for v in z.T]),
        redundant=np.mean(corr.max(axis=0) > 0.8),
        separation=separation,
        local_excess=agreement - base**2 - (1 - base) ** 2,
        outliers=np.mean(np.abs(z) > 3),
    )
    limits = [
        (400, 1200),
        (8, 25),
        (0.15, 0.35),
        (1e-9, 0.01),
        (1e-9, 0.05),
        (0.15, 0.7),
        (0.1, 0.4),
        (0.5, 1.5),
        (0.08, 0.25),
        (0.003, 0.02),
    ]
    traits = [
        ("low", "medium", "high")[int(v >= a) + int(v >= b)] + "_" + k
        for (k, v), (a, b) in zip(values.items(), limits, strict=True)
    ]
    return dict(
        stats={k: round(float(v), 5) for k, v in values.items()},
        traits=traits,
        text=" ".join(traits).replace("_", " "),
    )
