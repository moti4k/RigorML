"""C109 alternatives. Each branch is a single fit on information available in its fold."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


class LogCountRatio(TransformerMixin, BaseEstimator):
    """Wang and Manning's binary occurrence transform with a logistic head."""

    def fit(self, x, y):
        a, b = np.unique(y)

        def distribution(label):
            counts = 1.0 + np.asarray(x[y == label].sum(axis=0)).ravel()
            return counts / counts.sum()

        self.ratio_ = np.log(distribution(b) / distribution(a))
        return self

    def transform(self, x):
        return x.multiply(self.ratio_).tocsr()


def profiles(x):
    hour = x["hr" if "hr" in x else "Hour"].astype(str)
    day = x["weekday"].astype(str)
    season = x["season" if "season" in x else "Seasons"].astype(str)
    work = x["workingday"].astype(str) if "workingday" in x else (
        (x["weekday"] < 5) & (x["Holiday"] == "No Holiday")).astype(str)
    return x.astype(str).assign(hour_day=hour+"_"+day, hour_work=hour+"_"+work,
                                hour_season=hour+"_"+season, work_season=work+"_"+season)


def fit(x, y, *, metric, seed):
    if list(x) == ["message"]:
        words = CountVectorizer(ngram_range=(1, 2), binary=True, token_pattern=r"(?u)\b\w+\b")
        return make_pipeline(ColumnTransformer([("words", words, "message")], sparse_threshold=1.),
                             LogCountRatio(), LogisticRegression(C=1., max_iter=500, random_state=seed)).fit(x, y)
    if "weekday" in x:
        model = make_pipeline(FunctionTransformer(profiles), OneHotEncoder(handle_unknown="ignore"),
                              Ridge(alpha=5., solver="lsqr"))
        if metric == "rmsle":
            model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
        return model.fit(x, y)
    basis = Nystroem(kernel="rbf", gamma=1 / x.shape[1], n_components=min(len(x), 256), random_state=seed)
    head = (Ridge(alpha=.05) if metric == "rmse"
            else LogisticRegression(C=10., max_iter=500, random_state=seed))
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), basis, head).fit(x, y)
