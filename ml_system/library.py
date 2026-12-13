"""Greedy stacking on aligned out-of-fold predictions, with replacement."""

import numpy as np

from . import decision
from .task import score


def fit(task, y, labels, forecasts, names):
    """Choose one more vote at a time. Never discard a learner by its individual score."""
    y = np.asarray(y)
    if (len(names) != len(forecasts) or len(names) < 2 or len(set(names)) != len(names)
            or not len(y) or any(len(p) != len(y) for p in forecasts)):
        raise ValueError("Require aligned forecasts with unique names")
    if task.classification:
        if labels is None or y.ndim != 1 or not np.array_equal(np.unique(y), labels):
            raise ValueError("Expected complete class order")
        if any(p.shape != (len(y), len(labels)) or not np.isfinite(p).all()
               or np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-7, rtol=0) for p in forecasts):
            raise ValueError("Invalid probability forecasts")
        pos = np.searchsorted(labels, y)
        values = [np.asarray(p[np.arange(len(y)), pos], dtype=np.float64) for p in forecasts]
        objective = "log_loss"

        def loss(proposed):
            return -np.log(np.clip(proposed, np.finfo(float).eps, 1.)).mean()
    else:
        if any(y.shape != p.shape or not np.isfinite(p).all() for p in forecasts):
            raise ValueError("Invalid regression forecasts")
        objective = task.metric
        if task.metric == "log_rmse":
            def transform(p):
                return np.log(np.maximum(p, np.finfo(float).tiny))
        elif task.metric == "rmsle":
            def transform(p):
                return np.log1p(np.maximum(p, 0))
        else:
            def transform(p):
                return p
        values = [transform(p) - transform(y) for p in forecasts]

        def loss(proposed):
            return np.sqrt(np.square(proposed).mean(axis=0)).mean()
    total = np.zeros_like(values[0], dtype=np.float64)
    sequence = []
    for count in range(1, 33):
        costs = [loss((total + x) / count) for x in values]
        if not np.isfinite(costs).all():
            raise ValueError("Invalid stacking loss")
        index = int(np.argmin(costs))
        total += values[index]
        sequence.append(index)
    rule = dict(parts=np.bincount(sequence, minlength=len(names)).tolist())
    if task.metric in {"log_rmse", "rmsle"}:
        rule["log_space"] = True
    prediction = decision.combine(task, forecasts, rule)
    if task.metric == "f1":
        # The runner uses a strict threshold on the second sorted label.
        rule["threshold"] = max((.5, .35, .65, .2), key=lambda t: score(
            task, y, decision.for_metric(prediction, {"threshold": t}), labels))
    value = score(task, y, decision.for_metric(prediction, rule), labels)
    return dict(models=names, objective=objective, sequence=sequence, rule=rule, development_score=value)


def calibrate(task, y, labels, forecasts, stack):
    """Fit one inverse temperature after averaging. Keep the vote counts fixed."""
    from scipy.optimize import minimize_scalar

    if task.metric != "log_loss":
        raise ValueError("Temperature fitting requires log_loss")
    rule = stack["rule"]
    if set(rule) != {"parts"}:
        raise ValueError("Expected unscaled stack probabilities")
    p = decision.combine(task, forecasts, rule)

    def loss(beta):
        values = decision.combine(task, [p], {"parts": [1], "temperature": 1. / float(beta)})
        return score(task, y, values, labels)

    baseline = score(task, y, p, labels)
    result = minimize_scalar(loss, bounds=(.25, 4.), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("No finite calibration optimum")
    chosen = dict(rule)
    if result.fun < baseline - 1e-12:
        chosen["temperature"] = 1. / float(result.x)
    output = decision.combine(task, forecasts, chosen)
    if not np.array_equal(output.argmax(axis=1), p.argmax(axis=1)):
        raise ValueError("Calibration changed class decisions")
    return dict(rule=chosen, development_before=baseline, development_after=score(task, y, output, labels))
