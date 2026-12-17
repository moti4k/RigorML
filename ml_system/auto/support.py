"""Development-only diagnostics for regression with repeated entities."""

import csv
import json
from pathlib import Path

import numpy as np


def models(x, y, groups, q):
    """The within-group slope is estimated using fit labels only."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    def trees(target):
        return (
            ExtraTreesRegressor(n_estimators=100, random_state=75, n_jobs=1)
            .fit(x, target)
            .predict(q)
        )

    scale = StandardScaler().fit(x)
    z, test = scale.transform(x), scale.transform(q)
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    data = np.column_stack((z, y))
    sums = np.zeros((len(counts), data.shape[1]))
    np.add.at(sums, inv, data)
    centered = data - (sums / counts[:, None])[inv]
    slope = Ridge(alpha=1, fit_intercept=False).fit(centered[:, :-1], centered[:, -1])
    return dict(
        trees=trees(y),
        ridge=Ridge(alpha=1).fit(z, y).predict(test),
        within=trees(y - slope.predict(z)) + slope.predict(test),
    )


def scores(loss):
    return {k: float(np.sqrt(np.mean(v))) for k, v in loss.items()}


def winner(metrics):
    return min(metrics, key=lambda k: (metrics[k], k))


def bootstrap(loss, groups, draws=1000):
    """Paired group resampling of fixed OOF errors. Share credit for exact ties."""
    names = sorted(loss)
    _, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.zeros((len(n), len(names)))
    np.add.at(totals, inv, np.column_stack([loss[k] for k in names]))
    rng = np.random.default_rng(75)
    estimates = []
    for _ in range(draws):
        sample = rng.integers(len(n), size=len(n))
        estimates.append(np.sqrt(totals[sample].sum(axis=0) / n[sample].sum()))
    errors = np.array(estimates)
    best = errors == errors.min(axis=1, keepdims=True)
    shares = (best / best.sum(axis=1, keepdims=True)).mean(axis=0)
    inc = names.index(winner(scores(loss)))
    baseline = names.index("trees")
    delta = errors[:, inc] - errors[:, baseline]
    return dict(
        win_share=dict(zip(names, shares.tolist())),
        strict_switch=float(1 - best[:, inc].mean()),
        leader_minus_trees=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def compare(x, y, groups, extra=None):
    """Compare complete matched OOF vectors, never average per-fold RMSE."""
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    if (
        x.ndim != 2
        or not x.shape[1]
        or y.shape != (len(x),)
        or groups.shape != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or groups.dtype.kind not in "iufUS"
        or (groups.dtype.kind == "f" and not np.isfinite(groups).all())
        or any(not str(g).strip() for g in groups)
        or len(np.unique(groups)) < 4
    ):
        raise ValueError(
            "Need finite X, y and at least four distinct non-empty group IDs"
        )
    labels, inv = np.unique(x, axis=0, return_inverse=True)
    _, inv_g, n_g = np.unique(groups, return_inverse=True, return_counts=True)
    _, seen = np.unique(
        np.column_stack((inv, inv_g)), axis=0, return_counts=False, return_index=True
    )
    spans = np.bincount(inv[seen])
    info = dict(
        rows=len(x),
        groups=len(np.unique(groups)),
        features=x.shape[1],
        rank=int(np.linalg.matrix_rank(x - x.mean(axis=0))),
        redundant_rows=len(x) - len(labels),
        repeated_patterns_across_groups=int((spans > 1).sum()),
    )
    panels, diagnostics = {}, {}
    for kind, splitter in [
        ("rows", KFold(4, shuffle=True, random_state=75).split(x)),
        ("groups", GroupKFold(4).split(x, groups=groups)),
    ]:
        loss = {}
        distance = np.empty(len(y))
        tail = np.zeros(len(y), bool)
        covered = np.zeros(len(y), int)
        overlaps = []
        for fit, val in splitter:
            common = np.intersect1d(groups[fit], groups[val]).size
            if (kind == "groups" and common) or np.intersect1d(fit, val).size:
                raise ValueError("Validation overlap")
            covered[val] += 1
            overlaps.append(common)
            scaler = StandardScaler().fit(x[fit])
            near = NearestNeighbors(n_neighbors=1).fit(scaler.transform(x[fit]))
            d = near.kneighbors(scaler.transform(x[val]))[0][:, 0]
            distance[val] = d
            tail[val] = d >= np.quantile(d, 0.75)
            inputs = x[fit], y[fit], groups[fit], x[val]
            pred = models(*inputs)
            if extra is not None:
                pred["surfaces"] = extra(*inputs)
            for k, p in pred.items():
                if np.shape(p) != val.shape or not np.isfinite(p).all():
                    raise ValueError("Invalid prediction vector")
                if k not in loss:
                    loss[k] = np.full(len(y), np.nan)
                loss[k][val] = np.square(y[val] - p)
        if not (covered == 1).all() or not all(
            np.isfinite(v).all() for v in loss.values()
        ):
            raise ValueError("Invalid OOF coverage or loss")
        panels[kind] = scores(loss)
        details = diagnostics[kind] = dict(
            overlapping_groups=overlaps,
            distance_quantiles=np.quantile(distance, [0.5, 0.75, 0.95]).tolist(),
            far_rows=int(tail.sum()),
            far_rmse=scores({k: v[tail] for k, v in loss.items()}),
            **bootstrap(loss, groups)
        )
        if kind == "groups":
            panels["far"] = details["far_rmse"]
            details["worst_group_rmse"] = {
                k: float(np.sqrt(np.max(np.bincount(inv_g, weights=v) / n_g)))
                for k, v in loss.items()
            }
    regret = {
        k: max(
            (p[k] - min(p.values())) / max(1e-12, min(p.values()))
            for p in panels.values()
        )
        for k in panels["rows"]
    }
    choices = {k: winner(p) for k, p in panels.items()}
    choices["minimax"] = winner(regret)
    choices["cautious_new_groups"] = (
        choices["groups"]
        if diagnostics["groups"]["leader_minus_trees"][1] < 0
        else "trees"
    )
    return dict(
        profile=info,
        rmse=panels,
        diagnostics=diagnostics,
        worst_relative_regret=regret,
        choices=choices,
        scope="Development only. Match the split to deployment. No time guarantees.",
    )


def bind(cmds):
    p = cmds.add_parser(
        "support", help="Stress-test regression on new groups using development CSV"
    )
    p.add_argument("csv", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--features", nargs="+", required=True)


def main(a):
    keys = [a.group, a.target, *a.features]
    with a.csv.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        cols = reader.fieldnames or []
        if len(set(keys)) != len(keys) or any(cols.count(k) != 1 for k in keys):
            raise ValueError("Use distinct, unique group, target and feature columns")
        rows = list(reader)
    if any(None in r or any(not (r[k] or "").strip() for k in keys) for r in rows):
        raise ValueError("Missing or malformed CSV row")
    print(
        json.dumps(
            compare(
                [[r[k] for k in a.features] for r in rows],
                [r[a.target] for r in rows],
                [r[a.group].strip() for r in rows],
            ),
            indent=2,
            allow_nan=False,
        )
    )
