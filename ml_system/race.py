"""Two-stage, fit-budgeted development screening for grouped classification."""
from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.metrics import accuracy_score


def estimator(frame, code, seed):
    num = list(frame.select_dtypes(include=np.number))
    cat = list(frame.select_dtypes(exclude=np.number))
    encoder = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(sparse_output=False, handle_unknown="ignore")), cat)])
    linear = LogisticRegression(C=.1 if code == "A" else 1., max_iter=1000, random_state=seed)
    if code == "B":
        return make_pipeline(encoder, PolynomialFeatures(2, interaction_only=True, include_bias=False), linear)
    clf = {"0": linear, "A": linear, "C": SVC(C=3, gamma="scale", probability=True, random_state=seed),
           "D": KNeighborsClassifier(11, weights="distance", n_jobs=1),
           "E": ExtraTreesClassifier(n_estimators=64, min_samples_leaf=2, random_state=seed, n_jobs=1),
           "F": HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=60,
                                                early_stopping=False, random_state=seed)}[code]
    return make_pipeline(encoder, clf)


@dataclass
class Selection:
    models: dict
    winner: tuple
    classes: np.ndarray
    trace: dict

    def predict_proba(self, x, keys=None):
        keys = self.winner if keys is None else keys
        return _valid(np.mean([self.models[key].predict_proba(x) for key in keys], axis=0),
                      len(x), len(self.classes))

    def predict(self, x, keys=None):
        keys = self.winner if keys is None else keys
        if len(keys) == 1:
            return self.models[keys[0]].predict(x)
        return self.classes[self.predict_proba(x, keys).argmax(axis=1)]


def _valid(p, rows, classes):
    if (p.shape != (rows, classes) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Invalid probabilities")
    return p


def screen(x, labels, groups, folds, candidates, *, min_gain=.001):
    """Use only development rows. The caller owns an untouched outer evaluation."""
    y, unit = np.asarray(labels), np.asarray(groups)
    n = len(x)
    if (len(candidates) != 4 or len(folds) != 3 or not 0 <= min_gain <= 1
            or unit.shape != (n,) or y.shape != (n,) or len(np.unique(y)) < 2):
        raise ValueError("Expected four classifiers and three aligned grouped folds")
    classes = np.unique(y)
    covered = []
    for a, b in folds:
        if any(np.asarray(v).ndim != 1 or np.asarray(v).dtype.kind not in "iu" or not len(v) for v in (a, b)):
            raise ValueError("Invalid indices")
        if (not np.array_equal(np.sort(np.r_[a, b]), np.arange(n)) or set(unit[a]) & set(unit[b])
                or not np.array_equal(np.unique(y[a]), classes)):
            raise ValueError("Invalid grouped partition or incomplete training support")
        covered.extend(b)
    if sorted(covered) != list(range(n)):
        raise ValueError("Every development row needs one held prediction")
    fits = 0

    def train(name, positions):
        nonlocal fits
        model = clone(candidates[name]).fit(x.iloc[positions], y[positions])
        fits += 1
        if not np.array_equal(model.classes_, classes):
            raise ValueError("Class order changed")
        return model

    pred = {name: np.empty_like(y) for name in candidates}
    prob = {name: np.empty((n, len(classes))) for name in candidates}
    shortlist = sorted(candidates)
    for i, (a, b) in enumerate(folds):
        for name in shortlist:
            model = train(name, a)
            pred[name][b] = model.predict(x.iloc[b])
            prob[name][b] = _valid(model.predict_proba(x.iloc[b]), len(b), len(classes))
        if i == 0:
            initial = {key: float(accuracy_score(y[b], pred[key][b])) for key in shortlist}
            shortlist = sorted(initial, key=lambda key: (-initial[key], key))[:2]
    pooled = {key: float(accuracy_score(y, pred[key])) for key in shortlist}
    ordered = tuple(sorted(pooled, key=lambda key: (-pooled[key], key)))
    single = ordered[0]
    blend = (prob[single] + prob[ordered[1]]) * .5
    average = float(accuracy_score(y, classes[blend.argmax(axis=1)]))
    winner = ordered if average > pooled[single] and average - pooled[single] >= min_gain else (single,)
    models = {k: train(k, np.arange(n)) for k in ordered}
    return Selection(models, winner, classes, dict(first=initial, pooled=pooled, mean=average,
                                                    selected=list(winner), single=single, fits=fits))


def pilot(frame, target, *, group=None, ids=(), seed=271):
    """Run an optional ten-fit classification screen. No assessment rows are accepted."""
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    from threadpoolctl import threadpool_limits

    from .exploration import describe
    audit = describe(frame, target, ids=ids, group=group)
    if audit["blockers"]:
        raise ValueError("Resolve the development audit first. " + " ".join(audit["blockers"]))
    x = frame.drop(columns=[target, *ids] + ([group] if group else []))
    units = pd.util.hash_pandas_object(x, index=False)
    if group:
        if (frame[group].groupby(units).nunique() > 1).any():
            raise ValueError("Equal feature vectors span different groups. Unite sources before screening.")
        units = frame[group]
    if units.nunique() < 3 or audit["target"]["min_class"] < 3:
        raise ValueError("At least three units and three rows per class are needed")
    width = x.select_dtypes(include=np.number).shape[1] + sum(
        x[c].nunique() for c in x.select_dtypes(exclude=np.number))
    if len(frame) * width > 12_500_000 or len(x) > 15000:
        raise ValueError("This small dense pilot is too large. Use a representative development subset.")
    y = frame[target].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(splitter.split(x, y, units))
    models = {key: estimator(x, key, seed) for key in "0CEF"}
    with threadpool_limits(limits=1):
        fit = screen(x, y, units, folds, models)
    return fit, list(x), audit


def main():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path, required=True, help="Labeled development rows, no holdout")
    cli.add_argument("--target", required=True)
    split = cli.add_mutually_exclusive_group(required=True)
    split.add_argument("--iid", action="store_true", help="Independent examples with equal inputs grouped")
    split.add_argument("--group", help="Column for source-disjoint evaluation")
    cli.add_argument("--id", action="append", default=[])
    cli.add_argument("--seed", type=int, default=271)
    cli.add_argument("--predict", type=Path, help="Optional unlabeled CSV with identical predictor columns")
    cli.add_argument("--out", type=Path, help="New CSV for predictions in input order")
    args = cli.parse_args()
    if bool(args.predict) != bool(args.out):
        cli.error("Supply both --predict and --out to export predictions")
    try:
        fit, features, audit = pilot(pd.read_csv(args.csv), args.target, group=args.group,
                                     ids=args.id, seed=args.seed)
        if args.predict:
            predict = pd.read_csv(args.predict).drop(columns=[*args.id] + ([args.group] if args.group else []),
                                                      errors="ignore")
            if set(features) != set(predict.columns):
                raise ValueError("Prediction input must contain the same predictors without the target")
            pd.DataFrame({args.target: fit.predict(predict[features])}).to_csv(args.out, index=False, mode="x")
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    print(json.dumps(dict(scope="Development selection only. Evaluate the entire race on untouched data.",
                          metric="accuracy", seed=args.seed, warnings=audit["warnings"],
                          menu={"0": "standardized logistic", "C": "RBF SVM", "E": "extra trees",
                                "F": "histogram boosting"}, **fit.trace), indent=2))


if __name__ == "__main__":
    main()
