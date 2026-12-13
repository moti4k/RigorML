"""Codex's first C109 pipeline. This file does not depend on the SuperML recipe bank."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def fit(x, y, *, metric, seed):
    if list(x) == ["message"]:
        text = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        features = ColumnTransformer([("words", text, "message")])
        head = LogisticRegression(C=3, class_weight="balanced", max_iter=500, random_state=seed)
    else:
        cols = list(x.select_dtypes(include=np.number))
        cats = [c for c in x if c not in cols]
        features = ColumnTransformer([
            ("numbers", SimpleImputer(strategy="median", add_indicator=True), cols),
            ("categories", OneHotEncoder(handle_unknown="ignore"), cats),
        ])
        regression = metric in {"rmse", "rmsle", "log_rmse"}
        trees = ExtraTreesRegressor if regression else ExtraTreesClassifier
        head = trees(n_estimators=128, min_samples_leaf=2, random_state=seed, n_jobs=1)
        if metric == "rmsle":
            head = TransformedTargetRegressor(regressor=head, func=np.log1p, inverse_func=np.expm1)
    return make_pipeline(features, head).fit(x, y)
