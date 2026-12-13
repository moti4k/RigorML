"""Choose a prediction rule from three aligned out-of-fold forecasts."""

from itertools import combinations

import numpy as np

from .runner import select_policy
from .task import score


def rules(metric):
    """Integer parts make equivalent choices unambiguous. Simpler rules break ties."""
    mixes = [[int(i == j) for j in range(3)] for i in range(3)]
    for a, b in ((1, 1), (3, 1), (1, 3)):
        for i, j in combinations(range(3), 2):
            mixes.append([{i: a, j: b}.get(k, 0) for k in range(3)])
    mixes.append([1, 1, 1])
    options = [{"parts": p} for p in mixes]
    if metric == "f1":
        options.extend({"parts": p, "threshold": t} for t in (0.35, 0.65, 0.20) for p in mixes)
    if metric == "log_loss":
        options.extend({"parts": p, "temperature": t} for t in (0.7, 1.4) for p in mixes)
    if metric in {"log_rmse", "rmsle"}:
        options.extend({"parts": p, "log_space": True} for p in mixes if sum(p) > 1)
    return options


def combine(task, values, rule):
    """Return scores or probabilities. An F1 cut never modifies the probabilities."""
    active = [(w, np.asarray(p)) for w, p in zip(rule["parts"], values, strict=True) if w]
    if not active or any(p.shape != active[0][1].shape or not np.isfinite(p).all() for _, p in active):
        raise ValueError("Invalid prediction shape or value")
    weight = sum(w for w, _ in active)
    if rule.get("log_space"):
        if task.metric == "rmsle":
            result = np.expm1(sum(w * np.log1p(np.maximum(p, 0)) for w, p in active) / weight)
        else:
            floor = np.finfo(float).tiny
            result = np.exp(sum(w * np.log(np.maximum(p, floor)) for w, p in active) / weight)
    elif len(active) == 1:
        result = active[0][1]
    else:
        result = sum(w * p for w, p in active) / weight
    if task.classification:
        if (result.ndim != 2 or (result < 0).any() or (result > 1 + 1e-12).any()
                or not np.allclose(result.sum(axis=1), 1.0, rtol=0, atol=1e-7)):
            raise ValueError("Expected aligned probability vectors")
        if "temperature" in rule:
            result = result ** (1 / rule["temperature"])
            result = result / result.sum(axis=1, keepdims=True)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite combination")
    return result


def decisions(values, rule):
    if "threshold" in rule:
        if values.shape[1] != 2:
            raise ValueError("Thresholds require exactly two classes")
        return (values[:, 1] > rule["threshold"]).astype(int)
    return np.argmax(values, axis=1)


def for_metric(values, rule):
    if "threshold" in rule:
        return np.eye(2)[decisions(values, rule)]
    return values


def choose(task, y, labels, sizes, forecasts, margin=0.001):
    """Refit both selectors on other folds, never on future windows for time tasks."""
    names = list(forecasts)
    if (len(names) != 3 or len(sizes) < 3 or min(sizes) < 1 or sum(sizes) != len(y)
            or not np.isfinite(margin) or margin < 0 or any(len(p) != len(y) for p in forecasts.values())):
        raise ValueError("Expected three complete forecasts, at least three folds and a finite margin")
    folds = list(range(len(sizes)))
    parts = np.split(np.arange(len(y)), np.cumsum(sizes)[:-1])
    sign = 1 if task.higher else -1
    options = rules(task.metric)
    all_rows = np.arange(len(y))
    windows = [(i, folds[:i] if task.split == "time" else [j for j in folds if i != j])
               for i in folds if i or task.split != "time"]
    meta = [{"evaluate": i, "train": train} for i, train in windows]
    table = []
    # Keep one rule's full predictions at a time, even on large multi-class inputs.
    def forecast(index):
        return for_metric(combine(task, forecasts.values(), options[index]), options[index])

    for index, rule in enumerate(options):
        output = forecast(index)

        def evaluate(rows):
            return score(task, y[rows], output[rows], labels)

        table.append(dict(rule=rule, pooled=evaluate(all_rows), folds=[evaluate(r) for r in parts],
                          train=[evaluate(np.concatenate([parts[j] for j in train])) for _, train in windows]))

    def select(training, scores):
        inner = [(None, parts[j]) for j in training]
        old = select_policy(names, lambda n, k: forecasts[n][inner[k][1]], inner, task, y, labels, 3, margin)
        anchor = options.index({"parts": [int(n in old["selected"]) for n in names]})
        best = max(range(len(scores)), key=lambda k: (sign * scores[k], k == anchor))
        return anchor, best

    reference, best = select(folds, [r["pooled"] for r in table])
    pooled_gain = sign * (table[best]["pooled"] - table[reference]["pooled"])
    actual, baseline, challenger = [], [], []
    for k, (window, train) in enumerate(windows):
        a, b = select(train, [r["train"][k] for r in table])
        idx = parts[window]
        actual.append(y[idx])
        baseline.append(forecast(a)[idx])
        challenger.append(forecast(b)[idx])
        gain = sign * (table[b]["folds"][window] - table[a]["folds"][window])
        meta[k].update(incumbent=a, pooled=b, gain=gain)
    target = np.concatenate(actual)
    meta_gain = sign * (score(task, target, np.concatenate(challenger), labels)
                        - score(task, target, np.concatenate(baseline), labels))
    reasons = []
    if pooled_gain <= margin:
        reasons.append("insufficient_pooled_gain")
    if meta_gain <= 0:
        reasons.append("no_transfer_gain")
    if sum(m["gain"] > 0 for m in meta) <= len(meta) // 2:
        reasons.append("no_transfer_majority")
    return dict(metric=task.metric, split=task.split, higher=task.higher, recipes=names,
                sizes=list(sizes), options=table, incumbent=reference, pooled=best,
                selected=reference if reasons else best, reasons=reasons, margin=margin,
                pooled_gain=pooled_gain, transfer_gain=meta_gain, transfer=meta)


def audit(location):
    """Reconstruct the table from verified OOF files and training rows only."""
    import pandas as pd

    from . import selection_audit
    from .campaign.blind import digest
    from .fit_budget import FitBudget, sha
    from .sealed import prepared, read, task_from
    from .stacking import checked_splits

    replay = selection_audit.audit(location)
    public, registration = prepared(location)
    contract = registration["contract"]
    task = task_from(contract)
    train = pd.read_parquet(public / "train.parquet")
    folds, rows = checked_splits(task, train, read(public / "development-splits.json"))
    if task.split == "time":
        times = train[task.time].to_numpy()
        if any(times[a].max() >= times[b].min() for (_, a), (_, b) in zip(folds, folds[1:])):
            raise ValueError("Non-chronological evaluation blocks")
    search = location / "search"
    plan = read(search / "plan.json")
    ledger = FitBudget(search / "attempts", plan["max_fits"])
    records = [r for r in ledger.records() if r["phase"] == "development"]
    if digest(records) != replay["development_sha256"]:
        raise ValueError("Changed development ledger")
    cache = {}
    for entry in records:
        if entry["status"] != "ok":
            continue
        path = ledger.directory / entry["artifact"]
        if path.resolve().parent != ledger.directory.resolve() or sha(path) != entry["artifact_sha256"]:
            raise ValueError("Changed OOF file")
        cache[entry["recipe"], entry["fold"]] = np.load(path, allow_pickle=False)
    names = plan["candidates"]
    if set(cache) != {(n, i) for n in names for i in range(len(folds))}:
        raise ValueError("Missing or unexpected development forecast")
    forecasts = {n: np.concatenate([cache[n, i] for i in range(len(folds))]) for n in names}
    target = task.target_values(train)
    labels = np.unique(target) if task.classification else None
    result = choose(task, target[rows], labels, [len(e) for _, e in folds], forecasts,
                    plan["options"]["minimum_gain"])
    anchor = result["options"][result["incumbent"]]["rule"]["parts"]
    if [int(n in replay["selected"]) for n in names] != anchor:
        raise ValueError("Incumbent selection differs from the frozen control")
    return dict(result, development_sha256=replay["development_sha256"],
                registration_sha256=digest(registration), selection_sha256=replay["selection_sha256"])
