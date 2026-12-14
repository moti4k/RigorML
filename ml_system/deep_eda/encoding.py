"""Supervised checks and preprocessing estimated exclusively on the indicated fit rows."""
from collections import Counter
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge

from ..structure import correlation


def codes(z, fit, bins=5):
    """Reserve zero for missing entries. Cut repeated small discrete values exactly."""
    train = z[fit]
    train = train[np.isfinite(train)]
    unique = np.unique(train)
    if len(unique) <= bins:
        cuts = unique[:-1]
    else:
        cuts = np.unique(np.quantile(train, np.arange(1, bins)/bins))
        cuts = cuts[cuts < unique[-1]]
    return np.where(np.isfinite(z), np.searchsorted(cuts, z)+1, 0).astype(np.int32)


def onehot(code):
    # Recode in the caller's fit scope so unseen levels do not allocate fit coefficients.
    return sparse.csr_matrix((np.ones(len(code)), (np.arange(len(code)), code)),
                             shape=(len(code), int(code.max())+1))


class Field:
    def __init__(self, name, series, fit, y):
        self.name = name
        train = series.iloc[fit]
        n, distinct = len(train), int(train.nunique())
        self.missing = series.isna().to_numpy()
        self.numeric = pd.api.types.is_numeric_dtype(series)
        self.kind = "numeric" if self.numeric else "categorical"
        self.flags = []
        self.reason = None
        self.novel = None
        if not self.numeric:
            lengths = train.str.len().dropna()
            if len(lengths) and (float(lengths.median()) >= 48 or train.dropna().str.count(r"\S+").median() >= 5):
                self.kind = "text_length"
                self.numeric = True
                series = series.str.len().astype(float)
                train = series.iloc[fit]
                distinct = int(train.nunique())
        self.unique = distinct
        if distinct == 0 or (distinct == 1 and not self.missing[fit].any()):
            self.reason = "constant"
        if distinct >= .95*n and (self.kind == "categorical" or
                                  re.search(r"(^id$|^index$|(^|_)(id|uuid|serial)$)", name, re.I)):
            self.reason = "possible_identifier"
        if self.numeric:
            z = series.to_numpy(float)
            zfit = z[fit]
            observed = zfit[np.isfinite(zfit)]
            self.code = codes(z, fit)
            if len(observed):
                scale = float(np.max(np.abs(observed))) or 1.
                ref = observed/scale
                sd = float(ref.std()) or 1.
                with np.errstate(over="ignore"):
                    self.z = np.where(self.missing, np.median(ref), z/scale)
                    self.z = np.clip((self.z-ref.mean())/sd, -12., 12.)
                if len(observed) > 10:
                    low, high = np.quantile(ref, [.25, .75])
                    spread = high-low
                    if spread and np.mean((ref < low-3*spread) | (ref > high+3*spread)) > .02:
                        self.flags.append("extreme_tails")
            else:
                self.z = np.zeros(len(z))
        else:
            top = train.value_counts().index[:12]
            # Code one pools infrequent or previously unseen levels. Level values never leave the process.
            self.code = np.where(self.missing, 0, top.get_indexer(series)+2).astype(np.int32)
            self.novel = (~series.isin(train.dropna().unique())).to_numpy() & ~self.missing
        if not self.reason and not self.missing[fit].any() and len(np.unique(y)) > 1:
            if self.numeric and (np.array_equal(train.to_numpy(dtype=float), y)
                                 or abs(correlation(self.z[fit], y) or 0.) > .9999999):
                self.reason = "target_proxy"
            if 1 < distinct <= min(64, n//4):
                mapping = pd.Series(y).groupby(train.reset_index(drop=True), sort=False).nunique()
                if len(mapping) and mapping.max() == 1:
                    self.reason = "target_proxy"

    def block(self):
        return sparse.csr_matrix(self.z.reshape(-1, 1)) if self.numeric else onehot(self.code)


class Encoding:
    def __init__(self, design, fit):
        self.all = {k: Field(k, design.x[k], fit, design.y[fit]) for k in design.x}
        self.fields = {k: f for k, f in self.all.items() if not f.reason}
        self.numeric = [k for k, f in self.fields.items() if f.numeric]
        parts = [f.block() for f in self.fields.values()]
        self.x = sparse.hstack(parts, format="csr") if parts else sparse.csr_matrix((len(design.x), 1))
        self.quarantine = {k: f.reason for k, f in self.all.items() if f.reason}


def predict(d, encoding, fit, test, extra=None):
    """Use a fixed linear reference and the same learner when adding a single input block."""
    matrix = encoding.x if extra is None else sparse.hstack((encoding.x, extra), format="csr")
    if d.width == 1:
        model = Ridge(alpha=2., solver="lsqr", tol=1e-6, max_iter=500)
        return model.fit(matrix[fit], d.y[fit]).predict(matrix[test]).reshape(-1, 1)
    model = LogisticRegression(C=1., max_iter=800, random_state=d.spec.seed)
    model.fit(matrix[fit], d.y[fit])
    probabilities = np.zeros((len(test), d.width))
    probabilities[:, model.classes_] = model.predict_proba(matrix[test])
    return probabilities


def oof(d):
    counts = Counter()
    preds = np.empty((len(d.val), d.width))
    for j, (fit, test) in enumerate(d.folds):
        enc = Encoding(d, fit)
        counts.update(enc.quarantine.keys())
        preds[d.fold_id == j] = predict(d, enc, fit, test)
    return preds, dict(counts)


def losses(d, ix, pred):
    if not np.all(np.isfinite(pred)):
        raise ValueError("Reference returned nonfinite predictions")
    metric = d.spec.measure
    if metric == "accuracy":
        return (pred.argmax(axis=1) != d.y[ix]).astype(float)
    if metric == "log_loss":
        return -np.log(np.clip(pred[np.arange(len(ix)), d.y[ix]], 1e-15, 1.))
    error = pred - d.response[ix]
    if metric == "mae":
        return np.abs(error[:, 0])
    return np.sum(error**2, axis=1)


def score(d, loss):
    mean = float(np.mean(loss))
    return float(np.sqrt(mean)) if d.spec.measure == "rmse" else 1.-mean if d.spec.measure == "accuracy" else mean


def relative_gain(d, control, candidate):
    """Relative loss reduction, using RMSE for regression and error rate for accuracy."""
    root = d.spec.measure == "rmse"
    a, b = [float(np.sqrt(v.mean()) if root else v.mean()) for v in (control, candidate)]
    return float(1-b/a) if a > 1e-14 else None
