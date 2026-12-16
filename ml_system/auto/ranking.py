"""Experimental, opt-in mixing for binary ROC AUC with many related probability models."""

from hashlib import sha256
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def targets(y):
    y = np.asarray(y)
    if (
        y.ndim != 1
        or y.dtype.kind not in "biuf"
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("Provide a binary vector containing both 0 and 1")
    return y.astype(bool)


def checked(values, rows):
    a = np.asarray(values)
    if (
        a.ndim != 2
        or not a.shape[0]
        or a.shape[1] != rows
        or a.dtype.kind not in "biuf"
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("Expected finite class-1 probabilities, shape (models, rows)")
    return a


def auc(y, values):
    """One AUC per row of forecasts. Exact ties earn half a point."""
    pos = targets(y)
    a = checked(values, len(pos))
    n = int(pos.sum())
    chunks = []
    for i in range(0, len(a), 64):
        ranks = rankdata(a[i : i + 64], axis=1)
        chunks.append(
            (ranks[:, pos].sum(axis=1) - n * (n + 1) / 2) / (n * (len(pos) - n))
        )
    return np.concatenate(chunks)


def moments(y, values):
    """Moments of a uniform positive-minus-negative pair, without making the pairs."""
    pos = targets(y)
    p = checked(values, len(pos)).astype(float)
    a, b = p[:, pos], p[:, ~pos]
    left, right = a.mean(1), b.mean(1)
    delta = left - right
    a -= left[:, None]
    b -= right[:, None]
    gram = a @ a.T / a.shape[1] + b @ b.T / b.shape[1] + np.outer(delta, delta)
    return gram, delta, min(a.shape[1], b.shape[1])


def solve(y, values):
    """Simplex least squares on pairs with shrinkage toward equal family weights."""
    gram, delta, rare = moments(y, values)
    k = len(delta)
    gram += np.eye(k) / rare

    def loss(w):
        g = gram @ w - delta
        return float(w @ (g - delta) + 1), 2 * g

    w = np.full(k, 1 / k)
    if k > 1:
        result = minimize(
            loss,
            w,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * k,
            constraints={
                "type": "eq",
                "fun": lambda v: v.sum() - 1,
                "jac": lambda v: np.ones_like(v),
            },
            options={"ftol": 1e-13, "maxiter": 500},
        )
        w = np.clip(result.x, 0, 1)
        if not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("Failed rank fit. Keep the existing forecast.")
        w /= w.sum()
    grad = loss(w)[1]
    gap = float(w @ grad - grad.min())
    if not np.isfinite(gap) or gap > 1e-6:
        raise ValueError("Uncertified rank fit. Keep the existing forecast.")
    return w, gap


def fit(y, values, names, families, *, per_family=5):
    """Fit on aligned out-of-fold predictions only. Never pass held outcomes here."""
    pos = targets(y)
    p = checked(values, len(pos))
    if (
        len(names) != len(p)
        or len(families) != len(p)
        or any(not isinstance(s, str) or not s.strip() for s in [*names, *families])
        or len(set(names)) != len(names)
        or type(per_family) is not int
        or per_family < 1
    ):
        raise ValueError(
            "Supply unique names, one family per model and a positive shortlist size"
        )
    scores = auc(pos, p)
    by_family, seen = {}, set()
    for i in sorted(range(len(p)), key=lambda j: (-scores[j], names[j])):
        key = families[i]
        group = by_family.setdefault(key, [])
        if len(group) < per_family:
            raw = np.asarray(p[i], dtype="<f8") + 0.0
            signature = (key, sha256(raw.tobytes()).digest())
            if signature not in seen:
                group.append(i)
                seen.add(signature)
    groups = [by_family[f] for f in sorted(by_family)]
    pooled = np.stack([p[group].mean(axis=0, dtype=float) for group in groups])
    w, gap = solve(pos, pooled)
    weights = {
        names[i]: float(v / len(g)) for v, g in zip(w, groups) for i in g if v > 0
    }
    return dict(
        weights=weights, shortlists=[[names[i] for i in g] for g in groups], gap=gap
    )


def apply(weights, forecasts):
    """Combine new probability vectors by name. Output is a ranking score."""
    total = None
    if (
        not weights
        or any(not np.isfinite(v) or v < 0 for v in weights.values())
        or abs(sum(weights.values()) - 1) > 1e-8
    ):
        raise ValueError("Expected unit-sum nonnegative weights")
    for name in sorted(weights):
        if name not in forecasts:
            raise ValueError(f"Missing forecast {name}")
        p = np.asarray(forecasts[name])
        if p.ndim != 1 or not p.size:
            raise ValueError("Expected nonempty probability vectors")
        if total is None:
            total = np.zeros(len(p))
        checked(p[None, :], len(total))
        total += weights[name] * p.astype(float)
    return total.clip(0, 1)
