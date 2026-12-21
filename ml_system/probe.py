"""Evaluate registered tabular hypotheses on repeated development folds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from . import exploration, investigate
from .race import _valid


SEEDS = (271, 811)
RECIPES = {
    "regularization": "Multiply the L2 penalty by ten",
    "tail-scale": "Replace standard scaling with median and IQR on numeric fields",
    "missingness": "Append a missingness flag for each field",
    "category-pooling": "Pool categories with fewer than five training observations",
    "interactions": "Append all distinct pairs of standardized numeric fields multiplied together",
    "locality": "Use 11 distance-weighted neighbors",
    "partitions": "Use 64 extra trees with minimum leaf size two",
    "boosting": "Use 60 histogram boosting iterations with at most 15 leaves",
}


def pipeline(x, key, classify, seed):
    numeric = list(x.select_dtypes(include=np.number))
    categories = [k for k in x if k not in numeric]
    transforms = [SimpleImputer(strategy="median", keep_empty_features=True),
                  RobustScaler() if key == "tail-scale" else StandardScaler()]
    if key == "interactions":
        transforms.append(PolynomialFeatures(2, interaction_only=True, include_bias=False))
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore",
                            min_frequency=5 if key == "category-pooling" else None)
    steps = [("numeric", make_pipeline(*transforms), numeric),
             ("categories", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                                          encoder), categories)]
    if key == "missingness":
        steps.append(("flags", MissingIndicator(features="all"), list(x)))
    alpha = 10 if key == "regularization" else 1
    model = (LogisticRegression(C=1/alpha, max_iter=1000, random_state=seed) if classify
             else Ridge(alpha=alpha))
    if key == "locality":
        model = (KNeighborsClassifier if classify else KNeighborsRegressor)(11, weights="distance", n_jobs=1)
    if key == "partitions":
        model = (ExtraTreesClassifier if classify else ExtraTreesRegressor)(
            n_estimators=64, min_samples_leaf=2, random_state=seed, n_jobs=1)
    if key == "boosting":
        model = (HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor)(
            max_leaf_nodes=15, max_iter=60, early_stopping=False, random_state=seed)
    return make_pipeline(ColumnTransformer(steps), model)


def evaluate(x, y, folds, template, classify):
    pred = np.empty_like(y)
    if classify:
        labels = np.unique(y)
        prob = np.empty((len(x), len(labels)))
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always", ConvergenceWarning)
        for train, held in folds:
            model = clone(template).fit(x.iloc[train], y[train])
            pred[held] = model.predict(x.iloc[held])
            if classify:
                if not np.array_equal(model.classes_, labels):
                    raise ValueError("A training fold lacks a class")
                prob[held] = _valid(model.predict_proba(x.iloc[held]), len(held), len(labels))
    if classify:
        metrics = dict(accuracy=float(accuracy_score(y, pred)), log_loss=float(log_loss(y, prob, labels=labels)))
        raw = pred.astype("<i8").tobytes() + prob.astype("<f8").tobytes()
    else:
        metrics = dict(rmse=float(root_mean_squared_error(y, pred)), mae=float(mean_absolute_error(y, pred)))
        raw = pred.astype("<f8").tobytes()
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError("Nonfinite development score")
    return dict(metrics=metrics, prediction_sha256=sha256(raw).hexdigest(),
                warnings=sorted({w.category.__name__ for w in alerts}))


def prepare(report, frame, group):
    if (report.get("plan_sha256") != investigate.plan_digest(report)
            or report.get("data_sha256") != investigate.frame_digest(frame)):
        raise ValueError("The plan or CSV changed. Regenerate the investigation before fitting.")
    if report["time"] or report["group"] != group or report["status"] != "planned":
        raise ValueError("Use a cleared non-temporal plan with the original split role")
    target, ids = report["target"], report["identifiers"]
    classify = report["objective"] == "classification"
    metric = report["metric"].lower().replace(" ", "_").replace("logloss", "log_loss")
    if metric not in (("accuracy", "log_loss") if classify else ("mae", "rmse")):
        raise ValueError("Supported metrics are accuracy, log loss, RMSE and MAE")
    audit = exploration.describe(frame, target, task=report["objective"], group=group, ids=ids)
    if audit["blockers"]:
        raise ValueError("Unresolved development audit")
    # Keep folds and learned models stable when a CSV is merely reordered.
    row_hash = pd.util.hash_pandas_object(frame.drop(columns=target), index=False).to_numpy()
    order = np.lexsort((pd.util.hash_pandas_object(frame[target], index=False).to_numpy(), row_hash))
    frame = frame.iloc[order].reset_index(drop=True)
    x = frame.drop(columns=[target, *ids] + ([group] if group else []))
    units = pd.util.hash_pandas_object(x, index=False)
    if group:
        if (frame[group].groupby(units).nunique() > 1).any():
            raise ValueError("Unite groups that share identical feature vectors before splitting")
        units = frame[group]
    y = pd.factorize(frame[target], sort=True)[0] if classify else frame[target].to_numpy(dtype=float)
    if len(frame) > 15000 or units.nunique() < 3 or (classify and min(np.bincount(y)) < 3):
        raise ValueError("Use at most 15000 rows, three or more independent units and three rows per class")
    numeric = len(x.select_dtypes(include=np.number).columns)
    width = numeric + sum(c.nunique()+1 for _, c in x.select_dtypes(exclude=np.number).items())
    if len(x) * max(width, len(set(y)) if classify else 0) > 12_500_000:
        raise ValueError("Use a smaller development panel before dense fitting")
    return x, y, units, metric, classify, numeric, width, audit["warnings"]


def run(report, frame, group=None):
    """Use only allowlisted estimators. No submitted plan can supply executable code."""
    x, y, units, metric, classify, numeric, width, notes = prepare(report, frame, group)
    folds = {}
    for seed in SEEDS:
        split = (StratifiedGroupKFold if classify else GroupKFold)(3, shuffle=True, random_state=seed)
        parts = list(split.split(x, y, units))
        if (any(set(units.iloc[a]).intersection(units.iloc[b]) for a, b in parts)
                or sorted(int(i) for _, b in parts for i in b) != list(range(len(y)))):
            raise ValueError("Invalid grouped split")
        if classify and any(len(set(y[a])) != len(set(y)) for a, _ in parts):
            raise ValueError("Insufficient independent groups per class")
        folds[seed] = parts
    keys, skipped = [], {}
    for row in report["hypotheses"]:
        key = row["id"]
        extra = (numeric*(numeric-1)//2 if key == "interactions" else len(x.columns) if key == "missingness" else 0)
        if key not in RECIPES or row.get("requires_check"):
            skipped[key] = "Needs a separate protocol or an explicit prerequisite"
        elif (width + extra) * len(x) > 12_500_000:
            skipped[key] = "Exceeds the dense pilot size limit"
        elif key == "locality" and min(len(a) for parts in folds.values() for a, _ in parts) < 11:
            skipped[key] = "Fewer than 11 neighbors in at least one fit"
        elif key not in keys:
            keys.append(key)
    if not keys:
        raise ValueError(f"No supported tests for this plan. {skipped}")
    panels = []
    with threadpool_limits(limits=1):
        for seed, parts in folds.items():
            split = np.empty(len(y), dtype="u1")
            for j, (_, b) in enumerate(parts):
                split[b] = j
            controls = {}
            for key in ["baseline", *keys]:
                controls[key] = evaluate(x, y, parts, pipeline(x, key, classify, seed), classify)
            panels.append(dict(seed=seed, fold_sha256=sha256(pd.factorize(split)[0].astype("u1").tobytes()).hexdigest(),
                               held_rows=[len(b) for _, b in parts], results=controls))
    tests = []
    distinct = len({p["fold_sha256"] for p in panels}) == len(SEEDS)
    for key in keys:
        gains = {}
        for m in panels[0]["results"]["baseline"]["metrics"]:
            sign = 1 if m == "accuracy" else -1
            gains[m] = [sign * (p["results"][key]["metrics"][m] - p["results"]["baseline"]["metrics"][m])
                        for p in panels]
        gains_primary = gains[metric]
        verdict = ("positive_twice" if min(gains_primary) > 1e-12 else "negative_twice"
                   if max(gains_primary) < -1e-12 else "mixed_or_tied")
        if not distinct or any(p["results"][k]["warnings"] for p in panels for k in ("baseline", key)):
            verdict = "review_required"
        tests.append(dict(id=key, change=RECIPES[key], gains=gains, development=verdict))
    return dict(plan_sha256=report["plan_sha256"], data_sha256=report["data_sha256"], metric=metric,
                scope="Positive gain favors the change. Pooled development folds only. Confirm on new data.",
                control="Standardized logistic C=1" if classify else "Standardized ridge alpha=1",
                warnings=notes, distinct_partitions=distinct, tests=tests, skipped=skipped, panels=panels,
                fits=6*(1+len(keys)), shared_control_fits_saved=6*(len(keys)-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--html", type=Path, help="Write a new combined investigation and results report")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--group", help="Repeat the source key used for investigation")
    mode.add_argument("--iid", action="store_true", help="Confirm independence apart from equal inputs")
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_bytes())
        result = run(plan, pd.read_csv(args.csv), args.group)
        if args.html:
            with args.html.open("x", encoding="utf-8") as out:
                out.write(investigate.html(plan, result))
        from .studio.session import publish
        publish(evaluated=len(result["tests"]), skipped=len(result["skipped"]), fits=result["fits"])
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
