"""Separate changes in model disagreement from local errors in feature space."""

import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path
import numpy as np


def grid(width):
    # Every weak composition of four votes. Break ties toward evenly spread votes.
    counts = [
        np.bincount(j, minlength=width)
        for j in combinations_with_replacement(range(width), 4)
    ]
    return np.array(sorted(counts, key=lambda a: (a @ a, tuple(-a))), float) / 4


def _fit(p, y, weights):
    errors = p - y[:, None]
    gram = errors.T @ errors / len(y)
    loss = np.einsum("ij,ij->i", weights @ gram, weights)
    if not np.isfinite(loss).all():
        raise ValueError("Rescale the responses and predictions")
    return weights[loss.argmin()]


def _panel(p, y, q):
    p, y, q = (np.asarray(a, float) for a in (p, y, q))
    if (
        p.ndim != 2
        or q.ndim != 2
        or not 2 <= p.shape[1] <= 8
        or len(p) < 4
        or q.shape[1] != p.shape[1]
        or not len(q)
        or y.shape != (len(p),)
        or not all(np.isfinite(a).all() for a in (p, y, q))
    ):
        raise ValueError(
            "Supply finite aligned predictions for 2–8 models, 4+ development rows and a query"
        )
    return p, y, q


def predict(p, y, q, *, placebo=False):
    """Fit on OOF rows only. Query rows never change another row's forecast."""
    p, y, q = _panel(p, y, q)
    spread = np.ptp(p, axis=1)
    # Split on raw spread. Normalizing both sides by a common positive mean is equivalent.
    threshold = float(np.median(spread))
    dev = spread > threshold
    test = np.ptp(q, axis=1) > threshold
    if placebo:
        rng = np.random.default_rng(76)
        dev = rng.permutation(dev)
        test = rng.random(len(test)) < dev.mean()
    weights = grid(p.shape[1])
    common = _fit(p, y, weights)
    summary = dict(threshold=threshold, global_weights=common.tolist(), strata=[])
    predictions = np.empty(len(q))
    for high in (False, True):
        idx = dev == high
        query = test == high
        fitted = _fit(p[idx], y[idx], weights) if idx.any() else common
        local = (fitted + common) / 2
        predictions[query] = q[query] @ local
        summary["strata"].append(
            dict(
                high=high,
                development=int(idx.sum()),
                query=int(query.sum()),
                weights=local.tolist(),
                best_column=(
                    int(np.argmin(np.mean((p[idx] - y[idx, None]) ** 2, axis=0)))
                    if idx.any()
                    else None
                ),
                changed_rows=(
                    int(query.sum()) if not np.array_equal(local, common) else 0
                ),
            )
        )
    return predictions, summary


def neighbor(p, y, q, x, query):
    """Local recommendation from other rows' OOF errors. Only for permissible inputs."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors

    p, y, q = _panel(p, y, q)
    x, query = np.asarray(x, float), np.asarray(query, float)
    if (
        x.ndim != 2
        or len(x) != len(p)
        or not x.shape[1]
        or query.shape != (len(q), x.shape[1])
        or not np.isfinite(x).all()
        or not np.isfinite(query).all()
    ):
        raise ValueError("Require aligned finite numeric features")
    scaler = StandardScaler().fit(x)
    knn = NearestNeighbors(n_neighbors=min(len(x), 32), n_jobs=1).fit(
        scaler.transform(x)
    )
    dist, ix = knn.kneighbors(scaler.transform(query))
    risk = (p - y[:, None]) ** 2
    cost = np.sum(risk[ix] / (1 + dist[:, :, None]), axis=1)
    best = cost.argmin(axis=1)
    return q[np.arange(len(q)), best]


def bind(cmds):
    p = cmds.add_parser(
        "regimes", help="Compare pooled and disagreement-based squared-loss blends"
    )
    p.add_argument("oof", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--models", nargs="+", required=True)


def _rows(path, cols):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        r = csv.DictReader(stream)
        if sorted(r.fieldnames or []) != sorted(cols) or len(set(cols)) != len(cols):
            raise ValueError(
                "Use exact columns and distinct roles. Query must omit the target."
            )
        rows = list(r)
    if not rows or any(
        None in row or not all((v or "").strip() for v in row.values()) for row in rows
    ):
        raise ValueError("Malformed, empty or incomplete data")
    return rows


def main(args):
    roles = [args.id, *args.models]
    dev = _rows(args.oof, [*roles, args.target])
    query = _rows(args.query, roles)
    if args.id in ("pooled", "conditional"):
        raise ValueError("Choose a distinct ID column")
    if len({r[args.id].strip() for r in dev + query}) != len(dev) + len(query):
        raise ValueError("Duplicate or overlapping row IDs")

    def matrix(rows):
        return np.array([[r[k] for k in args.models] for r in rows], float)

    q = matrix(query)
    values, report = predict(matrix(dev), [r[args.target] for r in dev], q)
    pooled = q @ report["global_weights"]
    if not np.isfinite(values).all() or not np.isfinite(pooled).all():
        raise ValueError("Invalid forecasts")
    with args.output.open("x", encoding="utf-8", newline="") as dst:
        w = csv.writer(dst)
        w.writerow([args.id, "pooled", "conditional"])
        w.writerows((r[args.id], a, b) for r, a, b in zip(query, pooled, values))
    print(
        json.dumps(
            dict(
                **report,
                models=args.models,
                scope="Development proposal. Verify OOF provenance and confirm both on untouched units."
            ),
            indent=2,
            allow_nan=False,
        )
    )
