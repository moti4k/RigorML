"""A portable recipe bundle. Replay uses original fit data and verified source, never a downloaded pickle."""
from copy import copy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from ..deep_eda.design import Contract, Design
from ..exploration import time_key
from .discovery import masked
from .models import Fold, Recipe

HERE = Path(__file__).parent


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def implementation():
    paths = [HERE/"report.html", HERE.parent/"auto"/"stacking.py", HERE.parent/"deep_eda"/"report.css", *HERE.glob("*.py"), *(HERE.parent/"deep_eda").glob("*.py"),
             *(HERE.parent/file for file in ("lab_agents.py", "idea_memory.py", "exploration.py", "structure.py"))]
    return dict(files={str(p.relative_to(HERE.parent)): sha(p) for p in paths},
                versions={key: version(key) for key in ("scikit-learn", "scipy", "numpy", "pandas", "threadpoolctl", "joblib")})


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True, indent=2, ensure_ascii=False)
        f.write("\n")


def contract(config):
    spec = config["contract"].copy()
    if config["domain"] == "ranking":
        if spec.get("metric") != "ndcg10" or spec.get("task") != "regression":
            raise ValueError("For ranking use task regression, metric ndcg10, split group")
        spec["metric"] = "mae"
    for field in ("goal", "unit", "known_at", "data_origin", "failure_cost"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"Declare {field} in the run card")
    return Contract(**spec)


def supplied(d, config):
    if config is None:
        return None
    opts = config.copy()
    kind = opts.pop("kind")
    if kind == "forest":
        if set(opts)-{"n_estimators", "max_depth", "min_samples_leaf", "max_features"}:
            raise ValueError("Unknown random forest setting")
        cls = RandomForestClassifier if d.width > 1 else RandomForestRegressor
        return cls(random_state=d.spec.seed, n_jobs=1, **opts)
    if kind == "linear":
        if set(opts)-({"C"} if d.width > 1 else {"alpha"}):
            raise ValueError("Unknown linear setting")
        return (LogisticRegression(max_iter=800, random_state=d.spec.seed, **opts) if d.width > 1 else
                Ridge(solver="lsqr", tol=1e-6, max_iter=500, **opts))
    raise ValueError("Use a forest or linear control, or pass a cloneable model to the Python API")


def extend(d, data, query, domain):
    if query is None:
        return d
    expected = set(d.x)
    keys = [k for k in (d.spec.time, d.spec.series, d.spec.group) if k]
    if (not len(query) or query.columns.has_duplicates or set(query) != expected.union(keys)
            or query[keys].isna().any(axis=None) or len(query)+len(d.x) > 160000):
        raise ValueError("Supply all and only predictors and split keys, with complete keys")
    q = query.reset_index(drop=True).copy()
    out = copy(d)
    for k in d.x:
        if pd.api.types.is_numeric_dtype(d.x[k]):
            q[k] = pd.to_numeric(q[k], errors="raise").astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            q[k] = q[k].astype("string")
    out.x = pd.concat([d.x, q[list(d.x)]], ignore_index=True)
    spec = d.spec
    if d.timed:
        timestamps = time_key(pd.concat([data[spec.time], q[spec.time]], ignore_index=True))
        if timestamps.iloc[len(data):].min() <= d.clock.max():
            raise ValueError("Forecast inputs must be strictly later than reference history")
        out.clock = timestamps
        out.units = pd.factorize(timestamps, sort=True)[0]
        out.series = (pd.factorize(pd.concat([data[spec.series], q[spec.series]], ignore_index=True))[0]
                      if spec.series else np.zeros(len(out.x), dtype=int))
    elif d.spec.group:
        if q[spec.group].isin(data[spec.group]).any():
            raise ValueError("Provide complete unseen groups")
        if domain == "ranking" and q[spec.group].value_counts().min() < 2:
            raise ValueError("Ranking needs complete new slates")
        out.units = np.r_[d.units, d.units.max()+1+pd.factorize(q[spec.group])[0]]
    return out


def forecast(d, data, config, bundle, query=None, control=None):
    """Refit on the frozen search rows, check parity on the original audit rows even for new queries."""
    history = masked(d, d.search)
    full = extend(history, data, query, config["domain"])
    rows = np.r_[d.audit, np.arange(len(data), len(full.x), dtype=int)]
    out = np.zeros((len(rows), d.width))
    with threadpool_limits(1):
        fold = Fold(full, d.search, rows, config["domain"], config.get("period", 12), control)
        for part in bundle:
            spec = part.copy()
            weight = spec.pop("weight")
            spec["fields"] = tuple(spec.get("fields", ()))
            out += weight*fold.predict(Recipe(**spec))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite replay")
    return out


def load(root, csv, expect):
    if sha(root/"decision.json") != expect:
        raise ValueError("Unexpected decision receipt")
    row = json.loads((root/"decision.json").read_text())
    if row["source"] != implementation():
        raise ValueError("Changed source or dependency versions")
    for k, v in row["artifacts"].items():
        if Path(k).name != k or sha(root/k) != v:
            raise ValueError("Changed run artifact")
    data = pd.read_csv(csv)
    cfg = row["config"]
    d = Design(data, contract(cfg))
    if d.fingerprint != row["dataset"]:
        raise ValueError("Input data changed")
    return row, data, d


def replay(root, csv, expect, query=None, backup=False):
    row, data, d = load(root, csv, expect)
    cfg = row["config"]
    registry = ["backup" if backup else "selected"] if query is not None else ["selected", "backup", "strong"]
    outputs = {}
    with np.load(root/"forecasts.npz", allow_pickle=False) as archive:
        for name in registry:
            bundle = row["decision"]["recipes" if name == "selected" else name+"_recipes"]
            out = forecast(d, data, cfg, bundle, query, supplied(d, cfg.get("control")))
            if not np.allclose(out[:len(d.audit)], archive[name], atol=1e-8, rtol=1e-7):
                raise ValueError("Refit parity failed. Check dependencies, data order and deterministic estimator settings")
            outputs[name] = out
    if query is None:
        return row, d, outputs
    fields = ["prediction"] if d.width == 1 else [f"p{i}" for i in range(d.width)]
    return pd.DataFrame(outputs[registry[0]][len(d.audit):], columns=fields)
