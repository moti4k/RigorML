"""One label-blind layout shared by exploration, baseline errors and final checks."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from ..exploration import time_key

METRICS = {"classification": ("log_loss", "brier", "accuracy"), "regression": ("rmse", "mae")}
SECTIONS = ("search", "check", "audit")


@dataclass(frozen=True)
class Contract:
    target: str
    task: str
    split: str
    metric: str | None = None
    group: str | None = None
    time: str | None = None
    series: str | None = None
    gap: int = 0
    drop: tuple = ()
    categorical: tuple = ()
    seed: int = 150
    margin: float = .005
    permutations: int = 499

    @property
    def classification(self):
        return self.task == "classification"

    @property
    def measure(self):
        return self.metric or METRICS[self.task][0]

    def predictors(self, frame):
        if self.task not in METRICS or self.measure not in METRICS[self.task]:
            raise ValueError("Check task and metric. Use log_loss, brier or accuracy for classes, rmse or mae for numbers")
        if self.split not in ("iid", "group", "time"):
            raise ValueError("Declare the split unit explicitly")
        if ((self.group is not None) != (self.split == "group")
                or (self.time is not None) != (self.split == "time")
                or (self.split != "time" and (self.series or self.gap))):
            raise ValueError("Use group with a group split, time and optional series and gap with a time split")
        if (type(self.gap) is not int or self.gap < 0 or type(self.seed) is not int or not 0 <= self.seed < 2**31
                or not 0 <= self.margin < 1 or type(self.permutations) is not int
                or not 199 <= self.permutations <= 4999):
            raise ValueError("Check seed, gap, relative margin and permutation count (199–4999)")
        if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError("Supply unique columns")
        if any(not isinstance(c, str) or not c.strip() or len(c) > 160 or not c.isprintable() for c in frame):
            raise ValueError("Use short, distinct printable column names")
        roles = [self.target, *[x for x in (self.group, self.time, self.series) if x is not None]]
        reserved = [*roles, *self.drop, *self.categorical]
        if len(set(reserved)) != len(reserved) or set(reserved) - set(frame):
            raise ValueError("Missing or repeated key, category, drop or target column")
        if frame[roles].isna().any(axis=None):
            raise ValueError("Provide complete targets and split keys")
        keys = sorted(set(frame)-set(roles)-set(self.drop))
        if not 1 <= len(keys) <= 256 or not 60 <= len(frame) <= 150000 or len(frame)*len(keys) > 6_000_000:
            raise ValueError("Use 60–150000 development rows with 1–256 features, up to 6M input cells")
        return keys


def digest(frame):
    h = sha256(json.dumps(list(zip(frame.columns, map(str, frame.dtypes)))).encode())
    h.update(pd.util.hash_pandas_object(frame, index=False).to_numpy("<u8").tobytes())
    return h.hexdigest()


class Design:
    def __init__(self, data, spec):
        self.spec = spec
        keys = spec.predictors(data)
        df = data.reset_index(drop=True)
        self.x = df[keys].copy()
        self.target = df[spec.target]
        for col in keys:
            if col in spec.categorical or not pd.api.types.is_numeric_dtype(self.x[col]):
                self.x[col] = self.x[col].astype("string")
            else:
                self.x[col] = self.x[col].astype(float).replace([np.inf, -np.inf], np.nan)
        # Canonicalize signed zero so equivalent numeric rows cannot be separated.
        for col in keys:
            if pd.api.types.is_numeric_dtype(self.x[col]):
                self.x.loc[self.x[col] == 0., col] = 0.
        self.signature = pd.util.hash_pandas_object(self.x, index=False).to_numpy()
        self.series = pd.factorize(df[spec.series])[0] if spec.series else np.zeros(len(df), dtype=int)
        self.clock = time_key(df[spec.time]) if spec.time else None
        self.timed = spec.split == "time"
        if self.timed:
            if self.clock.isna().any():
                raise ValueError("All timestamps must be valid")
            units = pd.factorize(self.clock, sort=True)[0]
        elif spec.group:
            units = pd.factorize(df[spec.group])[0]
        else:
            units = pd.factorize(self.signature)[0]
        m = int(units.max())+1
        if not self.timed:
            units = np.random.default_rng(spec.seed).permutation(m)[units]
        self.units = units
        gap = spec.gap
        cut1, cut2 = int(.6*m), int(.8*m)
        if m < 20 or cut1-gap < 12 or cut2-gap-cut1 < 4:
            raise ValueError("Too few distinct units after purging the gap. Supply more development units")
        loc = np.flatnonzero
        self.search = loc(units < cut1-gap)
        self.check = loc((units >= cut1) & (units < cut2-gap))
        self.audit = loc(units >= cut2)
        # Every forward test uses strictly earlier timestamps, omitting the declared number of ticks.
        self.folds = []
        chunks = np.array_split(np.arange(cut1-gap), 4 if self.timed else 3)
        for part in chunks[1:] if self.timed else chunks:
            v = np.isin(units, part)
            fit = loc(units < part[0]-gap) if self.timed else self.search[~v[self.search]]
            if len(fit) < 6:
                raise ValueError("Gap or short prefix leaves too few fit rows for forward errors")
            self.folds.append((fit, loc(v)))
        self.val = np.concatenate([test for _, test in self.folds])
        self.held = np.r_[self.val, self.check, self.audit]
        self.fold_id = np.concatenate([np.full(len(test), j) for j, (_, test) in enumerate(self.folds)])
        self.fingerprint = digest(df)
        self.roles = {}
        for role, indices in zip(SECTIONS, (self.search, self.check, self.audit)):
            self.roles[role] = dict(rows=len(indices), units=int(len(np.unique(units[indices]))))
        self.roles.update(gap_rows=len(df)-sum(d["rows"] for d in self.roles.values()),
                          error_rows=len(self.val), warmup=len(self.search)-len(self.val),
                          simultaneous=int(pd.DataFrame({"unit": units, "series": self.series}).duplicated().sum())
                          if self.timed else None)
        self.labels = None
        if spec.classification:
            if pd.api.types.is_numeric_dtype(self.target) and not np.isfinite(self.target.to_numpy(float)).all():
                raise ValueError("Provide finite classification labels")
            self.labels = pd.Index(self.target.iloc[self.search].unique()).sort_values()
            if not 2 <= len(self.labels) <= 32:
                raise ValueError("Classification requires 2–32 classes in search")
            self.y = self.labels.get_indexer(self.target)
            if np.any(self.y[self.held] < 0):
                raise ValueError("Later data contain a class missing from search. Revise the task contract")
            if any(len(np.unique(self.y[fit])) < 2 for fit, _ in self.folds):
                raise ValueError("A fit fold contains only one class")
            self.width = len(self.labels)
            self.response = np.eye(self.width)[self.y]
        else:
            self.y = self.target.to_numpy(float)
            if not np.isfinite(self.y).all() or np.max(np.abs(self.y)) > 1e100 or np.ptp(self.y[self.search]) == 0:
                raise ValueError("Provide varying finite regression targets on a safe numerical scale")
            self.width = 1
            self.response = self.y[:, None]

    def layout(self):
        """Tokens bind forecasts to the exact input order and layout. Never include a raw ID or target."""
        table = pd.DataFrame({"position": np.arange(len(self.x)), "phase": "unused", "fold": -1})
        for i, (fit, val) in enumerate(self.folds):
            table.loc[val, ["phase", "fold"]] = ["search", i]
            table[f"fit_{i}"] = np.isin(table.position, fit).astype(int)
        for name, fit, val in [("check", self.search, self.check), ("audit", self.search, self.audit)]:
            table.loc[val, "phase"] = name
            table["fit_"+name] = np.isin(table.position, fit).astype(int)
        spec = self.spec
        binding = [spec.target, spec.task, spec.split, spec.group, spec.time, spec.series, spec.gap,
                   spec.seed, list(spec.drop), list(spec.categorical)]
        key = self.fingerprint + digest(table) + json.dumps(binding)
        table["token"] = [sha256(f"{key}/{i}".encode()).hexdigest() for i in range(len(table))]
        return table

    def align(self, predictions):
        fields = ["prediction"] if self.width == 1 else [f"p{i}" for i in range(self.width)]
        layout = self.layout().iloc[self.held]
        if list(predictions) != ["token", *fields] or not predictions.token.is_unique or set(predictions.token) != set(layout.token):
            raise ValueError("Supply token and predictions for exactly the requested rows in this layout")
        values = predictions.set_index("token").loc[layout.token, fields].to_numpy(float)
        if not np.isfinite(values).all() or np.abs(values).max() > 1e100:
            raise ValueError("Invalid prediction")
        if self.width > 1 and (values.min() < 0 or values.max() > 1 or not np.allclose(values.sum(1), 1, atol=1e-6, rtol=0)):
            raise ValueError("Expected probability rows in sorted class order")
        result = np.full((len(self.x), self.width), np.nan)
        result[self.held] = values
        return result
