"""Reduce selection variance by averaging decisions under a Bayesian bootstrap."""

import numpy as np

from . import decision, library
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .sealed import read
from .stacking import checked_splits


def metric_draws(task, y, labels, output, weights):
    """Match the runner's metric on every draw. Each row of weights sums to one."""
    if task.classification:
        if task.metric == "accuracy":
            return weights @ (labels[output.argmax(1)] == y).astype(float)
        if task.metric == "log_loss":
            col = np.searchsorted(labels, y)
            eps = np.finfo(output.dtype).eps
            return weights @ -np.log(np.clip(output[np.arange(len(y)), col], eps, 1-eps))
        positive = y == labels[1]
        if task.metric == "f1":
            pred = output.argmax(1) == 1
            return (2 * (weights @ (positive & pred))) / (weights @ (positive.astype(float) + pred))
        # Ties enter a PR or ROC curve at once, irrespective of the input order.
        order = np.argsort(-output[:, 1], kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(output[order, 1])) + 1]
        mass = weights[:, order]
        pos = np.add.reduceat(mass * positive[order], starts, axis=1)
        neg = np.add.reduceat(mass * ~positive[order], starts, axis=1)
        tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
        if task.metric == "auc":
            return np.sum(neg * (tp - pos / 2), axis=1) / (tp[:, -1] * fp[:, -1])
        if task.metric == "average_precision":
            # A paired bootstrap can omit the entire highest score bucket.
            mass = tp + fp
            area = np.divide(pos * tp, mass, out=np.zeros_like(pos), where=mass > 0)
            return area.sum(axis=1) / tp[:, -1]
        raise ValueError("Unsupported classification metric")
    err = space(task, y) - space(task, output)
    return np.sqrt(weights @ np.square(err.reshape(len(y), -1))).mean(axis=1)


def space(task, p):
    if task.metric == "log_rmse":
        return np.log(np.maximum(p, np.finfo(float).tiny))
    if task.metric == "rmsle":
        return np.log1p(np.maximum(p, 0))
    return p


def choose(task, y, labels, units, forecasts, options, *, seed, draws=128):
    """Use one positive multiplier per exchangeable unit, never refit on the holdout."""
    _, inverse = np.unique(units, return_inverse=True)
    count = int(inverse.max()) + 1
    if count < 2 or len(units) != len(y) or len(forecasts) != 3 or draws <= 0:
        raise ValueError("Need aligned OOF rows and at least two resampling units")
    rng = np.random.default_rng(seed)
    scores = np.empty((draws, len(options)))
    # Bound temporary matrix size. Deterministic draw order also works in small batches.
    batch = max(1, 500_000 // len(y))
    for start in range(0, draws, batch):
        block = scores[start:start + batch]
        weights = rng.exponential(size=(len(block), count))[:, inverse]
        weights /= weights.sum(1, keepdims=True)
        for col, rule in enumerate(options):
            output = decision.for_metric(decision.combine(task, forecasts, rule), rule)
            block[:, col] = metric_draws(task, y, labels, output, weights)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score on a resampled panel")
    quality = scores if task.higher else -scores
    tie = quality >= quality.max(axis=1, keepdims=True) - 1e-12
    shares = (tie / tie.sum(axis=1, keepdims=True)).mean(axis=0)
    mixture = [dict(weight=float(w), rule=r) for w, r in zip(shares, options, strict=True) if w > 0]
    rule = dict(mixture=mixture)
    if task.metric == "f1":
        rule["threshold"] = sum(row["weight"] * row["rule"].get("threshold", .5) for row in mixture)
    return dict(rule=rule, seed=seed, draws=draws, units=count, effective_options=float(1 / (shares @ shares)))


def combine(task, values, rule):
    if "mixture" not in rule:
        return decision.combine(task, values, rule)
    # Averaging in error space minimizes squared deviations from the selected log predictions.
    parts = rule["mixture"]
    if (not np.isclose(sum(row["weight"] for row in parts), 1, atol=1e-12, rtol=0)
            or any(row["weight"] <= 0 for row in parts)):
        raise ValueError("Invalid rule mixture")
    values = list(values)
    result = sum(row["weight"] * space(task, decision.combine(task, values, row["rule"])) for row in parts)
    if task.metric == "log_rmse":
        result = np.exp(result)
    if task.metric == "rmsle":
        result = np.expm1(result)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite averaged predictions")
    return result


def active(rule):
    if "mixture" in rule:
        return [any(row["rule"]["parts"][i] for row in rule["mixture"]) for i in range(3)]
    return [bool(w) for w in rule["parts"]]


def sampling_units(task, train, rows, folds):
    """Preserve group boundaries and resample whole windows for short timelines."""
    if task.split == "time":
        times = train[task.time].to_numpy()[rows]
        units = np.searchsorted(np.unique(times), times) // 7
        if len(np.unique(units)) < 2:
            return np.repeat(np.arange(len(folds)), [len(val) for _, val in folds])
        return units
    if task.split == "group":
        return train[task.group].to_numpy()[rows]
    return rows


def fit(location, task, train, table, seed, *, stack=False, calibrate=False, consensus=False):
    """Rebind the forecasts to the exact OOF rows verified by decision.audit."""
    splits = read(location / "public/development-splits.json")
    folds, rows = checked_splits(task, train, splits)
    units = sampling_units(task, train, rows, folds)
    directory = location / "search/attempts"
    ledger = FitBudget(directory, read(location / "search/plan.json")["max_fits"])
    data = [r for r in ledger.records() if r["phase"] == "development"]
    if digest(data) != table["development_sha256"]:
        raise ValueError("Changed development ledger")
    cache = {}
    for r in data:
        if r["status"] != "ok":
            continue
        path = directory / r["artifact"]
        if path.resolve().parent != directory.resolve() or sha(path) != r["artifact_sha256"]:
            raise ValueError("Changed OOF predictions")
        cache[r["recipe"], r["fold"]] = np.load(path, allow_pickle=False)
    forecasts = [np.concatenate([cache[n, i] for i in range(len(folds))]) for n in table["recipes"]]
    y = task.target_values(train)
    labels = np.unique(y) if task.classification else None
    result = choose(task, y[rows], labels, units, forecasts, [o["rule"] for o in table["options"]], seed=seed)
    if stack:
        result["stack"] = library.fit(task, y[rows], labels, forecasts, table["recipes"])
        if consensus:
            from . import fold_temperature
            result["consensus"] = fold_temperature.fit(task, y[rows], labels, forecasts, result["stack"],
                                                       [len(val) for _, val in folds])
        if calibrate:
            result["calibration"] = library.calibrate(task, y[rows], labels, forecasts, result["stack"])
    return result
