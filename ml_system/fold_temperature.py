"""Conservative probability scaling using agreement on development folds."""

import numpy as np

from . import decision, library
from .task import score


def fit(task, y, labels, forecasts, stack, sizes):
    """Keep the original vote counts. Fold checks reuse the votes and are only diagnostics."""
    y = np.asarray(y)
    if (task.metric != "log_loss" or len(sizes) < 2 or set(stack["rule"]) != {"parts"}
            or any(type(n) is not int or n <= 0 for n in sizes) or sum(sizes) != len(y)
            or any(len(p) != len(y) for p in forecasts)):
        raise ValueError("Require aligned log-loss folds and raw ensemble votes")
    raw = decision.combine(task, forecasts, stack["rule"])
    one = {"rule": {"parts": [1]}}
    folds, temperatures = [], []
    start = 0
    for size in sizes:
        s = slice(start, start + size)
        result = library.calibrate(task, y[s], labels, [raw[s]], one)
        temperatures.append(result["rule"].get("temperature", 1.))
        folds.append(s)
        start += size
    if min(temperatures) > 1:
        candidate = min(temperatures)
    elif max(temperatures) < 1:
        candidate = max(temperatures)
    else:
        candidate = 1.
    rule = dict(stack["rule"])
    if candidate != 1.:
        rule["temperature"] = candidate
    scaled = decision.combine(task, forecasts, rule)
    gains = [score(task, y[s], raw[s], labels) - score(task, y[s], scaled[s], labels) for s in folds]
    if not np.isfinite(temperatures + gains).all() or not np.array_equal(raw.argmax(1), scaled.argmax(1)):
        raise ValueError("Invalid probability scaling")
    outcome = "apply" if candidate != 1. else "keep_unscaled"
    if min(gains) < -1e-12:
        outcome = "fold_loss"
        rule = dict(stack["rule"])
        scaled = raw
    return dict(rule=rule, temperatures=temperatures, sizes=sizes, candidate_gains=gains, outcome=outcome,
                development_before=score(task, y, raw, labels), development_after=score(task, y, scaled, labels))

