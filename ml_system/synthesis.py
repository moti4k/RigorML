"""Small, interpretable numerical feature maps. All statistics belong to one fit."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_is_fitted

from .recipes import build, numeric_columns
from .runner import RECIPES

CONTROLS = {"ramps": "linear_onehot", "products": "linear_onehot", "oblique": "hist_ordinal"}
BASE = ["linear_onehot", "extra_trees_ordinal", "hist_ordinal"]


def pairs(z, limit=32):
    """Cover both aligned columns and pairs outside the largest correlation cluster."""
    population = list(combinations(range(z.shape[1]), 2))
    if len(population) <= limit:
        return population
    correlation = np.abs(np.corrcoef(z, rowvar=False))
    population.sort(key=lambda pair: (-correlation[pair], pair))
    chosen = population[:limit//2]
    uses = np.bincount(np.ravel(chosen), minlength=z.shape[1])
    remaining = population[limit//2:]
    while len(chosen) < limit:
        i, j = min(remaining, key=lambda p: (max(uses[p[0]], uses[p[1]]), uses[p[0]] + uses[p[1]], p))
        chosen.append((i, j))
        uses[i] += 1
        uses[j] += 1
        remaining.remove((i, j))
    return chosen


class NumericMap(TransformerMixin, BaseEstimator):
    """Append bounded training-quantile ramps or two-variable projections to a DataFrame."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, x, y=None):
        if self.kind not in CONTROLS:
            raise ValueError("Unknown feature map")
        if not x.columns.is_unique or any(str(c).startswith("__superml_") for c in x):
            raise ValueError("Use unique input names outside the reserved __superml_ prefix")
        self.feature_names_in_ = np.asarray(list(x.columns), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        counts = x[numeric_columns(x)].nunique()
        cols = sorted((k for k in counts.index if counts[k] > 1), key=lambda k: (-counts[k], k))
        self.columns_ = cols[:32 if self.kind == "ramps" else 64]
        self.specs_ = []
        if not self.columns_:
            return self
        values = x[self.columns_].to_numpy(dtype=float, na_value=np.nan)
        self.median_ = np.nanmedian(values, axis=0)
        if self.kind == "ramps":
            knots = np.nanquantile(values, [0., .2, .4, .6, .8, 1.], axis=0)
            for i, edges in enumerate(knots.T):
                if counts[self.columns_[i]] <= 2:
                    continue
                edges = np.unique(edges)
                for lo, hi in zip(edges, edges[1:]):
                    self.specs_.append(dict(op="ramp", left=i, low=float(lo), high=float(hi)))
        elif len(self.columns_) > 1:
            dense = np.where(np.isnan(values), self.median_, values)
            self.center_ = dense.mean(axis=0)
            self.scale_ = dense.std(axis=0)
            if not np.all(np.isfinite(self.scale_) & (self.scale_ > 0)):
                raise ValueError("Degenerate numeric scale")
            for i, j in pairs((dense - self.center_) / self.scale_):
                for op in (["product"] if self.kind == "products" else ["sum", "difference"]):
                    self.specs_.append(dict(op=op, left=i, right=j))
        return self

    def describe(self):
        check_is_fitted(self, "specs_")
        fields = []
        for idx, spec in enumerate(self.specs_):
            item = dict(spec, name=f"__superml_{self.kind}_{idx}")
            for key in ("left", "right"):
                if key in item:
                    item[key] = self.columns_[item[key]]
            fields.append(item)
        return fields

    def transform(self, x):
        check_is_fitted(self, "specs_")
        if not x.columns.is_unique or set(x.columns) != set(self.feature_names_in_):
            raise ValueError("Different input schema for the fitted feature map")
        raw = x.loc[:, self.feature_names_in_]
        if not self.specs_:
            return raw
        values = raw[self.columns_].to_numpy(dtype=float, na_value=np.nan)
        dense = np.where(np.isnan(values), self.median_, values)
        if self.kind != "ramps":
            dense = np.clip((dense - self.center_) / self.scale_, -5, 5)
        extra = {}
        for idx, spec in enumerate(self.specs_):
            first = dense[:, spec["left"]]
            op = spec["op"]
            if op == "ramp":
                lo, hi = spec["low"], spec["high"]
                value = np.clip((first - lo) / (hi - lo), 0., 1.)
            else:
                second = dense[:, spec["right"]]
                fn = {"sum": np.add, "difference": np.subtract, "product": np.multiply}[op]
                value = fn(first, second)
            if not np.isfinite(value).all():
                raise ValueError("Feature map produced invalid values")
            extra[f"__superml_{self.kind}_{idx}"] = value
        return pd.concat([raw, pd.DataFrame(extra, index=raw.index)], axis=1)


def candidate(task, kind, seed):
    return make_pipeline(NumericMap(kind), build(task, RECIPES[CONTROLS[kind]], seed))
