import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


_EVENT = ('buy_share_4', 'buy_share_16', 'buy_share_64', 'buy_share_256')
_TIME = ('buy_share_300s', 'buy_share_3600s', 'buy_share_86400s')
_ACTIVITY = ('activity_300s', 'activity_3600s', 'activity_86400s')
_COLUMNS = _EVENT + _TIME + ('previous', 'frequency', 'seconds_since', 'total') + _ACTIVITY


class CrossClockHistory(TransformerMixin, BaseEstimator):
    def __init__(self, adaptive=True):
        self.adaptive = adaptive

    def _read(self, x):
        a = x.loc[:, list(_COLUMNS)].to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
        a[~np.isfinite(a)] = np.nan
        return a

    @staticmethod
    def _pool(values, available):
        weights = available.astype(np.float64)
        count = np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
        level = (values * weights).sum(axis=1, keepdims=True) / count
        residual = (values - level) * weights
        energy = (residual ** 2).sum(axis=1, keepdims=True) / count
        return level, residual, energy

    def _parts(self, x):
        a = self._read(x)
        valid = np.isfinite(a)
        a = np.where(valid, a, self.fill_)
        p = np.clip(a[:, :7], 0.0, 1.0)
        odds = np.log((p + 0.02) / (1.02 - p))
        event_ok = valid[:, :4]
        time_ok = valid[:, 4:7] & valid[:, 11:14] & (a[:, 11:14] > 0)
        em, er, ev = self._pool(odds[:, :4], event_ok)
        tm, tr, tv = self._pool(odds[:, 4:7], time_ok)
        tm = np.where(time_ok.any(axis=1, keepdims=True), tm, em)
        context = np.column_stack((a[:, 7:9], np.log1p(np.maximum(a[:, 9:14], 0.0))))
        coverage = np.column_stack((event_ok.sum(axis=1), time_ok.sum(axis=1)))
        energy = np.hstack((ev, tv))
        return em, er, tm, tr, energy, context, coverage

    def fit(self, x, y=None):
        a = self._read(x)
        empty = np.all(np.isnan(a), axis=0)
        a[:, empty] = 0.0
        self.fill_ = np.nanmedian(a, axis=0)
        _, _, _, _, energy, context, _ = self._parts(x)
        self.mean_energy_ = energy.mean(axis=0)
        self.scale2_ = self.mean_energy_ + 0.25 ** 2
        self.context_scaler_ = StandardScaler().fit(context)
        pressure = np.max(energy / self.scale2_, axis=1)
        self.cut_ = float(np.quantile(pressure, 0.75))
        self.design_scaler_ = StandardScaler().fit(self._design(x))
        self.n_features_in_ = x.shape[1]
        self.feature_names_in_ = np.asarray(x.columns, dtype=object)
        return self

    def pressure(self, x):
        check_is_fitted(self, 'scale2_')
        energy = self._parts(x)[4]
        return np.max(energy / self.scale2_, axis=1)

    def _design(self, x):
        em, er, tm, tr, energy, context, coverage = self._parts(x)
        z = np.clip(self.context_scaler_.transform(context), -4.0, 4.0)
        if self.adaptive:
            control = energy
        else:
            control = np.broadcast_to(self.mean_energy_, energy.shape)
        gain = 1.0 / np.sqrt(1.0 + control / self.scale2_)
        event_contrast = er * gain[:, 1:2]
        time_contrast = tr * gain[:, 0:1]
        level = 0.5 * (em + tm)
        gap = em - tm
        previous = z[:, 0:1]
        age = z[:, 2:3]
        recent_activity = z[:, 4:5]
        dispersion = np.sqrt(energy)
        interactions = np.hstack((previous * age,
                                  previous * recent_activity,
                                  previous * np.abs(level),
                                  previous * dispersion,
                                  level * age,
                                  level * recent_activity))
        return np.hstack((z, coverage, level, gap, np.tanh(level / 2.0),
                          dispersion, event_contrast, time_contrast,
                          interactions))

    def transform(self, x):
        check_is_fitted(self, 'design_scaler_')
        design = self.design_scaler_.transform(self._design(x))
        return csr_matrix(np.clip(design, -6.0, 6.0))


def _fit_model(x, y, metric, seed, adaptive):
    if metric != 'log_loss':
        raise ValueError('This model is designed for log_loss')
    target = np.asarray(y)
    if target.ndim != 1 or len(target) != len(x):
        raise ValueError('Expected one target per feature row')
    model = Pipeline([
        ('history', CrossClockHistory(adaptive=adaptive)),
        ('classifier', LogisticRegression(
            solver='liblinear', penalty='l2', C=0.06,
            intercept_scaling=5.0, max_iter=1000,
            tol=1e-7, random_state=seed
        ))
    ])
    return model.fit(x, target)


def fit(x, y, *, metric, seed):
    return _fit_model(x, y, metric, seed, True)


def fit_static(x, y, *, metric, seed):
    return _fit_model(x, y, metric, seed, False)
