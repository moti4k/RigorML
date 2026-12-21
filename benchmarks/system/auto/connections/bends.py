"""Measure additive numeric representations on the previously inspected development tasks."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from benchmarks.system.auto.shortlist import study
from ml_system.auto import seal

HERE = Path(__file__).parent


def design(x, fit, test):
    numeric = list(x.select_dtypes(include="number"))
    categories = [k for k in x if k not in numeric]
    prep = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                numeric,
            ),
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
        ],
        sparse_threshold=0,
    )
    a = prep.fit_transform(x.iloc[fit])
    b = prep.transform(x.iloc[test])
    # SimpleImputer drops all-null fit columns. Indicators follow the surviving values.
    kept = [k for k in numeric if x[k].iloc[fit].notna().any()]
    left, right = [], []
    eligible = outside = observed = 0
    for i, key in enumerate(kept):
        train = x[key].iloc[fit].dropna()
        if train.nunique() < 10:
            continue
        z = a[:, i]
        for knot in np.unique(np.quantile(z, [0.2, 0.4, 0.6, 0.8])):
            if z.min() < knot < z.max():
                left.append(z - knot)
                right.append(b[:, i] - knot)
        eligible += 1
        held = x[key].iloc[test].dropna()
        outside += int((~held.between(train.min(), train.max())).sum())
        observed += len(held)
    info = dict(
        eligible=eligible,
        added=len(left),
        outside=outside,
        observed=observed,
        fraction=outside / observed if observed else None,
    )
    return (
        (a, b),
        (
            np.column_stack(left) if left else a[:, :0],
            np.column_stack(right) if right else b[:, :0],
        ),
        info,
    )


def run(x, y, binary, ix, expected):
    train, test = np.concatenate(ix[:3]), ix[3]
    base, extra, info = design(x, train, test)
    scores, costs = {}, {}
    for key, transform in [
        ("linear", None),
        ("zero", np.zeros_like),
        ("hinges", lambda v: np.maximum(0, v)),
        ("steps", lambda v: v > 0),
    ]:
        a, b = (
            base
            if transform is None
            else [np.column_stack((u, transform(v))) for u, v in zip(base, extra)]
        )
        start = process_time()
        model = LogisticRegression(C=0.3, max_iter=1500) if binary else Ridge(alpha=4)
        model.fit(a, y[train])
        p = np.clip(model.predict_proba(b)[:, 1], 1e-6, 1 - 1e-6) if binary else model.predict(b)
        costs[key] = process_time() - start
        loss = np.mean(study.shortlist.losses(binary, y[test], p))
        scores[key] = float(loss if binary else np.sqrt(loss))
        if key == "linear":
            reference = p
            np.testing.assert_allclose(scores[key], expected, rtol=1e-8, atol=0)
        elif key == "zero":
            np.testing.assert_allclose(p, reference, rtol=1e-8, atol=1e-8)
    return dict(loss=scores, cpu=costs, profile=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    records = {}
    with threadpool_limits(limits=1):
        for letter in "ab":
            runs = json.loads(
                (HERE.parent / "shortlist" / "results" / f"{letter}-assess.json").read_bytes()
            )
            for key, item in runs["tasks"].items():
                x, y, binary, ordered, ix, *_ = study.table(args.folder, key, args.download)
                records[key] = run(x, y, binary, ix, item["outer"]["linear"])
    result = dict(
        protocol=seal.sha(HERE / "PROTOCOL.md"),
        code=seal.sha(__file__),
        study=seal.sha(study.__file__),
        versions=study.version({}),
        tasks=records,
    )
    print(seal.encode(result).decode(), end="")


if __name__ == "__main__":
    main()
