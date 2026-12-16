"""Small-panel forecasts with separate origin blocks for fitting and choosing a mixture."""

import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import seal

NAMES = (
    "last",
    "repeat",
    "local",
    "damped",
    "surprise",
    "trend",
    "log_damped",
    "log_trend",
    "cycle_drift",
)
FIXED = ("local", "damped", "surprise", "trend", "log_damped", "log_trend")


def errors(actual, pred):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite observation or forecast")
    den = np.abs(y) + np.abs(p)
    return 200 * np.divide(np.abs(y - p), den, out=np.zeros_like(den), where=den > 0)


def seasonal(x, period):
    """Estimate a phase contrast with a within-history noise correction."""
    n = len(x)
    if period == 1 or n < 2 * period:
        return np.zeros(n)
    radius = period // 2
    kernel = np.ones(2 * radius + 1) / period
    if period % 2 == 0:
        kernel[[0, -1]] *= 0.5
    trend = np.convolve(x, kernel, mode="valid")
    deviations = x[radius : n - radius] - trend
    phases = np.arange(radius, n - radius) % period
    counts = np.bincount(phases, minlength=period)
    offsets = np.bincount(phases, weights=deviations, minlength=period) / counts
    offsets -= offsets.mean()
    within = np.mean((deviations - offsets[phases]) ** 2)
    power = np.mean(offsets**2)
    shrink = power / (power + within / max(1.0, counts.mean() - 1) + 1e-14)
    return (
        offsets[np.arange(n) % period] * shrink * min(1.0, (n - period) / (2 * period))
    )


def paths(x, m, h):
    phase = seasonal(x, m)
    flat = x - phase
    extra = np.resize(phase[-m:], h)
    t = np.arange(1, h + 1)
    ix = np.arange(len(flat), dtype=float)
    ix -= ix.mean()
    slope = float(ix @ flat / (ix @ ix))
    recent = np.diff(flat)
    size = max(float(np.median(np.abs(recent))), abs(slope), 1e-9)
    level = adaptive = flat[0]
    speed = 0.0
    for y in flat[1:]:
        error = y - level
        level += 0.55 * error
        speed = 0.8 * speed + 0.2 * error * 0.55
        change = y - adaptive
        adaptive += (0.23 + 0.62 * abs(change) / (size + abs(change))) * change
    rate = np.clip((speed + slope) * 0.5, -size, size)
    # Opposite local and global directions shorten the extrapolation.
    discount = 0.74 if slope * speed < 0 else 0.9
    damp = rate * np.cumsum(discount**t)
    return np.stack(
        [
            level + extra,
            level + extra + damp,
            adaptive + extra,
            level + extra + 0.62 * slope * t,
        ],
        axis=1,
    )


def candidates(x, m, h, additional=None):
    if (
        type(h) is not int
        or h <= 0
        or type(m) is not int
        or m <= 0
        or x.ndim != 1
        or len(x) < 2
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1e30
    ):
        raise ValueError(
            "Expected finite nonnegative univariate histories and positive integer periods and horizons"
        )
    p = min(m, len(x))
    last = np.repeat(x[-1], h)
    repeat = np.resize(x[-p:], h)
    level = max(x.mean(), 1e-12)
    z = x / level
    base = paths(z, p, h) * level
    log = paths(np.log(z + 0.05), p, h)
    lifted = (np.exp(np.clip(log[:, [1, 3]], -40, 20)) - 0.05) * level
    drift = np.mean(x[-p:]) - np.mean(x[-2 * p : -p]) if len(x) >= 2 * p else 0
    cycle = repeat + drift * np.cumsum(0.9 ** np.arange(1, h + 1)) / p
    values = np.maximum(0, np.column_stack([last, repeat, base, lifted, cycle]))
    if additional:
        extra = []
        for fn in additional.values():
            v = np.asarray(fn(x.copy(), m, h), float)
            if v.shape != (h,) or not np.isfinite(v).all() or v.min() < 0:
                raise ValueError("Invalid external path")
            extra.append(v)
        values = np.column_stack([values, *extra])
    return values


def mixture(blocks, prior):
    if not blocks:
        return prior.copy()
    # Each series gets the same aggregate mass across its available origins.
    counts = {}
    for uid, _, _ in blocks:
        counts[uid] = counts.get(uid, 0) + 1
    mass = np.concatenate(
        [
            np.full(len(y), 1 / (len(counts) * counts[uid] * len(y)))
            for uid, y, _ in blocks
        ]
    )
    y = np.concatenate([y for _, y, _ in blocks])
    x = np.vstack([b for _, _, b in blocks])
    scale = np.maximum(np.maximum(y, x.mean(axis=1)), 1e-12)
    x = x / scale[:, None]
    y = y / scale

    def objective(w):
        p = x @ w
        residual = np.hypot(p - y, 1e-4)
        den = p + y + 1e-4
        smooth = residual - 1e-4
        grad = ((p - y) / residual - smooth / den) / den
        return float(mass @ (smooth / den) + 0.001 * np.sum((w - prior) ** 2)), x.T @ (
            mass * grad
        ) + 0.002 * (w - prior)

    sol = minimize(
        objective,
        prior,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * len(prior),
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))
        ],
        options={"ftol": 1e-10, "maxiter": 120},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise ValueError("Mixture optimization failed " + str(sol.message))
    w = np.maximum(0.0, sol.x)
    return w / w.sum()


def solve(rows, additional=None):
    if not rows:
        raise ValueError("Empty panel")
    names = (*NAMES, *(additional or ()))
    all_names = (*names, "fixed", "learned", "selected")
    if len(set(all_names)) != len(all_names):
        raise ValueError("Use unique predictor names")
    prior = np.array([float(k in FIXED) / len(FIXED) for k in names])
    groups = {}
    ids = set()
    for r in rows:
        if (
            set(r) != {"id", "group", "period", "horizon", "values"}
            or any(not isinstance(r[k], str) or not r[k] for k in ("id", "group"))
            or r["id"] in ids
        ):
            raise ValueError("Expected unique ids and only observed history fields")
        ids.add(r["id"])
        groups.setdefault(r["group"], []).append(r)
    decisions = {}
    out = {}
    for group, items in groups.items():
        fit, check = [], []
        tests = {}
        for r in items:
            uid, m, h = r["id"], r["period"], r["horizon"]
            x = np.asarray(r["values"], float)
            tests[uid] = candidates(x, m, h, additional)
            for block in (1, 2, 3, 4):
                end = len(x) - h * block
                if end < max(m, 4):
                    break
                trial = (uid, x[end : end + h], candidates(x[:end], m, h, additional))
                (check if block == 1 else fit).append(trial)
        early = mixture(fit, prior)
        scores = {}
        choice = "fixed"
        if check:
            losses = np.array(
                [
                    errors(y[:, None], np.column_stack([p, p @ prior, p @ early])).mean(
                        axis=0
                    )
                    for _, y, p in check
                ]
            )
            scores = dict(zip(all_names[:-1], map(float, losses.mean(axis=0))))
            choice = min(scores, key=scores.get)
        weights = mixture(fit + check, prior)
        decisions[group] = dict(
            selected=choice,
            fit_blocks=len(fit),
            check_series=len(check),
            total=len(items),
            check=scores,
            early=early.tolist(),
            final=weights.tolist(),
        )
        for uid, p in tests.items():
            bank = dict(zip(names, p.T))
            bank.update(fixed=p @ prior, learned=p @ weights)
            bank["selected"] = bank[choice]
            out[uid] = {k: v.tolist() for k, v in bank.items()}
    return dict(models=list(names), decisions=decisions, forecasts=out)


def freeze(source, dest, expected):
    start, wall = process_time(), monotonic()
    rows = seal.load(source, expected)
    code = seal.sha(__file__)
    with threadpool_limits(limits=1):
        out = solve(rows)
    if seal.sha(source) != expected or code != seal.sha(__file__):
        raise ValueError("Inputs changed")
    result = dict(history=expected, solver=code, **out)
    head = seal.save(dest, result)
    return dict(
        receipt=head,
        decisions=out["decisions"],
        cpu=process_time() - start,
        elapsed=monotonic() - wall,
    )


def bind(cmds):
    p = cmds.add_parser(
        "panel-forecast",
        help="Choose forecasts for nonnegative series on earlier time blocks",
    )
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expect", required=True)


def main(a):
    print(json.dumps(freeze(a.history, a.output, a.expect), indent=2))
