"""Fold-local numerical operators. The agent can select a recipe ID, never supply executable code."""
from dataclasses import dataclass
from math import isqrt

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import ndcg_score

from ..deep_eda.encoding import Encoding, losses, predict
from ..deep_eda.search import Blocks, Term
from ..deep_eda.signals import EventClock, describe

DOMAINS = ("table", "forecast", "text", "image", "waveform", "ranking")


@dataclass(frozen=True)
class Recipe:
    model: str
    operator: str = "raw"
    fields: tuple = ()
    lag: int = 0

    @property
    def key(self):
        return f"{self.model}.{self.operator}"


def validate(d, domain, period):
    if domain not in DOMAINS or type(period) is not int or not 1 <= period <= 4096:
        raise ValueError("Check domain and period in ticks")
    if domain == "forecast" and not d.timed:
        raise ValueError("Forecasting requires a time split")
    if domain == "ranking":
        if d.spec.split != "group" or d.width != 1 or d.spec.measure != "mae":
            raise ValueError("Ranking needs group, regression and metric mae as the pointwise surrogate")
        if min(d.y[d.search]) < 0:
            raise ValueError("Use nonnegative numeric relevance")
    if domain in ("waveform", "image"):
        n = len(d.x.columns)
        if n < 4 or (domain == "image" and isqrt(n)**2 != n) or any(
                not pd.api.types.is_numeric_dtype(d.x[k]) for k in d.x):
            raise ValueError("Use numeric columns in lexical order, square raster for images")
    if domain == "text" and not any(not pd.api.types.is_numeric_dtype(d.x[k]) for k in d.x):
        raise ValueError("Supply a document column for text")


def evaluate(d, domain, rows, out):
    if out.shape != (len(rows), d.width) or not np.isfinite(out).all():
        raise ValueError("Invalid prediction shape or value")
    if d.width > 1 and (np.min(out) < 0 or np.max(out) > 1+1e-10 or
                        not np.allclose(out.sum(1), 1., atol=1e-7, rtol=0)):
        raise ValueError("Invalid class probabilities")
    if domain != "ranking":
        return losses(d, rows, out)
    # Broadcast the group loss with equal mass per slate. Resample whole slates.
    if min(d.y[rows]) < 0:
        raise ValueError("Negative relevance")
    groups, ix, counts = np.unique(d.units[rows], return_inverse=True, return_counts=True)
    values = np.empty(len(rows))
    for j, count in enumerate(counts):
        take = ix == j
        y = d.y[rows[take]]
        if count < 2:
            raise ValueError("Each ranking slate needs at least two items")
        value = ndcg_score(y[None, :], out[take, 0][None, :], k=10) if y.max() else 0.
        values[take] = max(0., 1.-value)*len(rows)/(len(groups)*count)
    return values


def dense(x):
    if x.shape[0]*x.shape[1] > 16_000_000:
        raise ValueError("Dense transform exceeds 16M cells. Reduce the input or use Lab")
    return x.toarray().astype(np.float32)


def local_matrix(d, enc, fit, domain, period, op):
    if domain == "text":
        cols = [k for k in d.x if not pd.api.types.is_numeric_dtype(d.x[k]) and
                enc.all[k].reason not in ("target_proxy", "constant")]
        if not cols:
            return enc.x
        docs = d.x[cols].fillna("").agg(" ".join, axis=1)
        if docs.iloc[fit].str.len().sum() > 25_000_000:
            raise ValueError("Text control handles up to 25M training characters")
        views = []
        for kind, span in [("char_wb", (3, 5)), ("word", (1, 2))]:
            if (op == "word" and kind != "word") or (op == "char" and kind == "word"):
                continue
            vec = TfidfVectorizer(analyzer=kind, ngram_range=span, sublinear_tf=True, max_features=16000)
            try:
                views.append(vec.fit(docs.iloc[fit]).transform(docs))
            except ValueError as exc:
                if "empty vocabulary" not in str(exc):
                    raise
        return sparse.hstack(views, format="csr") if views else enc.x
    if domain in ("waveform", "image"):
        # Keep feature positions, including constant and quarantined pixels. Never bridge two rows.
        x = np.column_stack([enc.fields[k].z if k in enc.fields else np.zeros(len(d.x)) for k in d.x])
        if domain == "image":
            side = isqrt(x.shape[1])
            z = x.reshape(len(x), side, side)
            dx, dy = np.gradient(z, axis=(1, 2))
            pool = z[:, 1:, 1:]+z[:, :-1, :-1]+z[:, 1:, :-1]+z[:, :-1, 1:]
            views = [pool[:, ::2, ::2]/4, np.hypot(dx, dy)] if op == "local" else [dx, dy]
        elif op == "local":
            views = [np.diff(x, axis=1), *[x[:, i:]-x[:, :-i] for i in (2, 4, 8) if i < x.shape[1]]]
            views += [np.maximum(v, 0).mean(1) for v in views]
        else:
            views = [np.abs(np.fft.rfft(x, axis=1))/np.sqrt(x.shape[1])]
        return sparse.csr_matrix(np.column_stack([v.reshape(len(x), -1) for v in [x, *views]]))
    if domain == "forecast":
        clock = EventClock(d)
        phase = d.units*2*np.pi/period
        cols = [np.sin(phase), np.cos(phase)]
        for k in enc.numeric[:12]:
            value = enc.fields[k].z
            for p in ([1, period] if op == "local" else [2, 4, 8]):
                prior = clock.lag(value, p)
                cols.extend([np.nan_to_num(prior), np.isnan(prior), np.nan_to_num(value-prior)])
        return sparse.hstack([enc.x, np.column_stack(cols)], format="csr")
    if domain == "ranking":
        x = pd.DataFrame(dense(enc.x))
        g = x.groupby(d.units)
        return sparse.hstack([enc.x, (x-g.transform("mean") if op == "local" else
                                      g.rank(pct=True)).to_numpy()], format="csr")
    raise ValueError(domain)


class Fold:
    def __init__(self, d, fit, rows, domain, period, control=None):
        self.d, self.fit, self.rows = d, fit, rows
        self.domain, self.period, self.control = domain, period, control
        self.enc = Encoding(d, fit)
        self.blocks = None

    def features(self, r):
        e, x, op = self.enc, self.enc.x, r.operator
        if op.startswith("geometry:"):
            from .expansion import features
            return features(x, self.fit, op, self.d.spec.seed)
        if op == "raw":
            return x
        if op in ("local", "contrast", "word", "char"):
            return local_matrix(self.d, e, self.fit, self.domain, self.period, op)
        if op == "wave":
            part = RBFSampler(gamma=1/max(1, x.shape[1]), n_components=96,
                              random_state=self.d.spec.seed).fit(x[self.fit]).transform(x)
        elif op == "gain":
            norm = np.sqrt(np.asarray(x.power(2).mean(axis=1)).ravel()+.05)
            part = x.multiply((1/norm)[:, None])
        elif op == "signed":
            part = x.copy()
            part.data = np.sign(part.data)*np.sqrt(np.abs(part.data))
        elif op in ("interaction", "marginals", "missing", "curve", "lag", "regime"):
            if not set(r.fields) <= set(e.fields):
                return x  # A field quarantined in one fold cannot contribute there.
            if self.blocks is None:
                self.blocks = Blocks(self.d, e, None)
            if op == "regime" and self.blocks.clusters is None:
                if not np.array_equal(self.fit, self.d.search):
                    raise ValueError("Regimes must be fitted on the requested fit rows")
                self.blocks.clusters = describe(self.d, e)[1]
                if self.blocks.clusters is None:
                    return x
            term = Term("interaction" if op == "marginals" else op, tuple(r.fields), r.lag)
            part = self.blocks.matrix(term, additive=op == "marginals")
        else:
            raise ValueError("Unknown transformation")
        return sparse.hstack((x, part), format="csr")

    def predict(self, r):
        d, fit, rows = self.d, self.fit, self.rows
        if r == Recipe("specialist"):
            from .specialist import specialist
            return specialist(self)
        if r == Recipe("linear"):
            return predict(d, self.enc, fit, rows)
        x = self.features(r)
        # Fix the feature count to the training support even if a future batch adds unseen codes.
        live = np.asarray(x[fit].getnnz(axis=0)).ravel() > 0 if r.model in ("user", "forest", "deep_forest") else np.ones(x.shape[1], dtype=bool)
        if not live.all():
            x = x[:, live] if live.any() else sparse.csr_matrix((x.shape[0], 1))
        clf, seed = d.width > 1, d.spec.seed
        if r.model == "slow_boost":
            estimator = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
                max_iter=160, learning_rate=.045, max_leaf_nodes=31, min_samples_leaf=12,
                l2_regularization=1.5, early_stopping=False, random_state=seed)
            x = dense(x)
        elif r.model == "deep_forest":
            estimator = (ExtraTreesClassifier if clf else ExtraTreesRegressor)(
                n_estimators=256, min_samples_leaf=1, max_features="sqrt", random_state=seed, n_jobs=1)
        elif r.model == "boost":
            x = dense(x)
            estimator = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
                max_iter=64, learning_rate=.1, max_leaf_nodes=15, min_samples_leaf=8,
                l2_regularization=1., early_stopping=False, random_state=seed)
        elif r.model == "forest":
            estimator = (ExtraTreesClassifier if clf else ExtraTreesRegressor)(
                n_estimators=96, min_samples_leaf=2, random_state=seed, n_jobs=1)
        elif r.model == "user" and self.control is not None:
            estimator = clone(self.control)
        elif r.model == "linear":
            estimator = (LogisticRegression(C=1., max_iter=800, random_state=seed) if clf else
                         Ridge(alpha=2., solver="lsqr", tol=1e-6, max_iter=500))
        else:
            raise ValueError("Unknown estimator or missing user model")
        estimator.fit(x[fit], d.y[fit])
        if not clf:
            return np.asarray(estimator.predict(x[rows]), dtype=float).reshape(-1, 1)
        out = np.zeros((len(rows), d.width))
        out[:, np.asarray(estimator.classes_, dtype=int)] = estimator.predict_proba(x[rows])
        return out
