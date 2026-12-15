"""Convex stacking on a designated development sample, with no audit outcomes."""

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

METRICS = ("log_loss", "brier", "rmse")


def partition(d):
    """Indices into the check view. Keep related rows together and honor time gaps."""
    unit = d.units[d.check]
    groups = np.unique(unit)
    gap = d.spec.gap if d.timed else 0
    cut = (len(groups) - gap) // 2
    if cut < 12:
        raise ValueError("Need at least 12 distinct units per side after purging")
    tune = np.flatnonzero(np.isin(unit, groups[:cut]))
    weight = np.flatnonzero(np.isin(unit, groups[cut + gap :]))
    return tune, weight


def objective(predictions, target, metric, units):
    """A validation row has unit mass. The quadratic penalty scales by group count."""
    if metric not in METRICS or units < 1:
        raise ValueError("Choose log_loss, brier or rmse with nonempty units")
    if metric == "log_loss":
        mat = np.clip(predictions[np.arange(len(target)), target], 1e-15, 1)

        def risk(w):
            p = mat @ w
            return -np.log(p).mean(), -(mat.T @ (1 / p)) / len(p)
    else:
        if metric == "rmse":
            # Use a dimensionless objective, including when all targets are identical.
            residual = predictions[:, 0, :] - target[:, None]
            typical = max(target.std(), np.median(np.abs(residual)))
            residual = residual / (typical or 1.0)
        else:
            residual = (
                predictions - np.eye(predictions.shape[1])[target, :, None]
            ).reshape(-1, predictions.shape[2])
        gram = (residual.T @ residual) / len(target)

        def risk(w):
            g = gram @ w
            return w @ g, 2 * g

    def penalized(w):
        value, gradient = risk(w)
        return float(value + (w @ w) / (2 * units)), gradient + w / units

    return penalized


def solve(values, y, metric, units):
    """Find a nonnegative, unit-sum mixture. Check a convex optimality certificate."""
    count = values.shape[2]
    func = objective(values, y, metric, units)
    w = np.full(count, 1 / count, dtype=float)
    if count > 1:
        result = minimize(
            func,
            w,
            method="SLSQP",
            jac=True,
            constraints=dict(
                type="eq", fun=lambda p: p.sum() - 1, jac=lambda p: np.ones_like(p)
            ),
            bounds=[(0.0, 1.0)] * count,
            options={"ftol": 1e-13, "maxiter": 300},
        )
        w = np.clip(result.x, 0, 1)
        if not np.isfinite(w).all() or w.sum() == 0:
            raise ValueError("Invalid optimizer result")
        w = w / w.sum()
    # The duality gap bounds excess risk at a feasible point. Refine steep cases
    # (e.g. zero-probability classes) along a mass transfer with exact line search.
    for _ in range(256):
        val, grad = func(w)
        gap = float(w @ grad - grad.min())
        if not np.isfinite([val, gap]).all():
            raise ValueError("Nonfinite stacking objective")
        if gap <= 1e-6:
            return w, gap
        donor = int(np.argmax(np.where(w > 0, grad, -np.inf)))
        receiver = int(np.argmin(grad))
        delta = np.zeros(count)
        delta[donor] = -1.0
        delta[receiver] = 1.0
        lo, hi = 0.0, w[donor]
        for _ in range(48):
            step = (lo + hi) / 2
            if func(w + step * delta)[1] @ delta < 0:
                lo = step
            else:
                hi = step
        w += hi * delta
    raise ValueError("Stacking did not converge. Keep the existing prediction.")


def allocate(d, card, bank, *, reserve=False):
    """Consume only checking forecasts. In reserved mode tune on partition(d)[0]."""
    metric = d.spec.measure
    if (
        metric not in METRICS
        or card["contract"]["metric"] != metric
        or card["domain"] in ("ranking", "market")
        or not bank
    ):
        raise ValueError("Stacking supports log_loss, brier and rmse")
    keep = partition(d)[1] if reserve else np.arange(len(d.check))
    ix = d.check[keep]
    groups = len(np.unique(d.units[ix]))
    if groups < 12:
        raise ValueError("Need 12 check units for stacking")
    arrays = []
    names = []
    for name in sorted(bank):
        a = np.asarray(bank[name], dtype=np.float64)
        if a.shape != (len(d.check), d.width) or not np.isfinite(a).all():
            raise ValueError("Expected finite check forecasts only")
        if d.width > 1 and (
            a.min() < 0
            or a.max() > 1
            or not np.allclose(a.sum(1), 1, atol=1e-7, rtol=0)
        ):
            raise ValueError("Invalid probabilities")
        a = a[keep]
        for i, arr in enumerate(arrays):
            if np.array_equal(a, arr):
                names[i].append(name)
                break
        else:
            arrays.append(a)
            names.append([name])
    with threadpool_limits(1):
        w, gap = solve(np.stack(arrays, axis=-1), d.y[ix], metric, groups)
    weights = {
        name: float(v / len(keys))
        for keys, v in zip(names, w)
        if v > 0
        for name in keys
    }
    return dict(
        weights=weights, units=groups, rows=len(ix), distinct=len(names), gap=gap
    )
