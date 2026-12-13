"""Independent splits, prediction checks and promotion rules for a protected control."""
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit

from .diagnose import paired
from .exploration import time_key
from .sealed import task_from
from .task import feature_frame, score

DEFAULTS = dict(folds=3, seed=42, max_fits=12, margin=0., min_units=8, time_block=7,
                exclude=[], guard=[], brief="", timeout=1800, available_at=None, label_end=None)
EPS = 1e-12


def contract(config, frame):
    if set(config) - {"task", *DEFAULTS}:
        raise ValueError("Unexpected challenge setting")
    cfg = {**DEFAULTS, **config}
    for key, low in (("seed", 0), ("folds", 2), ("min_units", 8), ("time_block", 1),
                     ("timeout", 1), ("max_fits", 1)):
        if type(cfg[key]) is not int or cfg[key] < low:
            raise ValueError(f"{key} must be an integer >= {low}")
    if cfg["seed"] + cfg["folds"] + 3 >= 2**32 or cfg["max_fits"] < cfg["folds"] + 1:
        raise ValueError("Invalid seed or insufficient control budget")
    if not math.isfinite(cfg["margin"]) or cfg["margin"] < 0:
        raise ValueError("Require a finite, nonnegative improvement margin")
    if not isinstance(cfg["exclude"], list) or not all(isinstance(s, str) for s in cfg["exclude"]):
        raise ValueError("Use a list of contest slugs to exclude")
    task = task_from(cfg)
    if task.multi_target:
        raise ValueError("The challenge adapter currently requires one target")
    if ((task.time is not None) != (task.split == "time") or (task.split == "group" and not task.group)
            or (task.split == "iid" and task.group is not None)
            or (task.group is not None and task.group == task.time)):
        raise ValueError("Declare the split key appropriate to the split")
    if task.target in {task.time, task.group} or type(task.gap) is not int:
        raise ValueError("Invalid split key or gap")
    clocks = [cfg[k] for k in ("available_at", "label_end") if cfg[k] is not None]
    if clocks:
        if not task.time or any(not isinstance(c, str) or not c or c not in frame for c in clocks):
            raise ValueError("Release and label clocks require named columns and a time split")
        if len(set(clocks)) != len(clocks) or set(clocks) & {task.target, task.group, task.time, task.text, *task.features}:
            raise ValueError("Keep the clock columns separate from the task inputs")
        cfg["task"] = {**cfg["task"], "drop": list(dict.fromkeys([*task.drop, *clocks]))}
        task = task_from(cfg)
    task.validate(frame)
    # Pin the serving schema, including the inputs excluded from model fitting.
    cfg["task"] = {**cfg["task"], "features": list(feature_frame(frame, task).columns)}
    guard = cfg["guard"]
    if not isinstance(guard, list) or not all(c in cfg["task"]["features"] for c in guard):
        raise ValueError("Guard columns must be model inputs")
    return cfg


def keys(frame, task):
    if task.time:
        return time_key(frame[task.time]).to_numpy()
    if task.group:
        return frame[task.group].to_numpy()
    return np.arange(len(frame))


def clock_values(frame, cfg, *, serving=False):
    """Use one numeric unit or one parsed UTC clock throughout a panel."""
    available = cfg.get("available_at")
    maturity = None if serving else cfg.get("label_end")
    if not available and not maturity:
        return None, None
    cols = list(filter(None, (cfg["task"]["time"], available, maturity)))
    if not set(cols) <= set(frame) or frame[cols].isna().any().any():
        raise ValueError("Missing decision or event clock")
    values = time_key(pd.concat([frame[c] for c in cols], ignore_index=True))
    if values.isna().any():
        raise ValueError("Unusable event clock")
    blocks = dict(zip(cols, np.split(values.to_numpy(), len(cols))))
    decision = blocks[cols[0]]
    if available and (blocks[available] > decision).any():
        raise ValueError("A feature was released after the decision")
    if maturity and (blocks[maturity] < decision).any():
        raise ValueError("A label matured before its decision")
    return decision, blocks.get(maturity)


def partition(frame, cfg):
    """Split twice without using labels. CV indices refer exclusively to development rows."""
    task = task_from(cfg)
    clock, end = clock_values(frame, cfg)
    units = keys(frame, task) if clock is None else clock
    unique = np.unique(units)
    n = cfg["folds"]
    if task.time:
        order = np.argsort(units, kind="stable")
    else:
        order = np.arange(len(frame))
        np.random.default_rng(cfg["seed"]).shuffle(unique)

    first = None
    if task.time and task.group:
        first = pd.Series(units).groupby(frame[task.group].to_numpy(), sort=False).transform("min").to_numpy()

    def new_entities(rows):
        if first is None:
            return rows
        eligible = rows[first[rows] >= units[rows].min()]
        if not len(eligible):
            raise ValueError("No newly observed entities in a required time window")
        return eligible

    def cut(values):
        end = len(values) - max(1, len(values) // 4)
        if end <= task.gap:
            raise ValueError("Not enough units for held partitions and gaps")
        held = order[np.isin(units[order], values[end:])]
        return values[:end-task.gap], new_entities(held)

    remaining, audit = cut(unique)
    remaining, confirm = cut(remaining)
    dev = order[np.isin(units[order], remaining)]
    def purge(train, test):
        if end is None:
            return train
        # Drop a complete decision instant if any of its outcomes is still unknown.
        late = units[train][end[train] >= units[test].min()]
        kept = train[~np.isin(units[train], late)]
        if not len(kept):
            raise ValueError("No matured training labels before the next partition")
        return kept

    dev = purge(dev, confirm)
    confirm = purge(confirm, audit)
    remaining = np.unique(units[dev])
    y = task.target_values(frame.iloc[dev])
    seed = cfg["seed"] + 1
    if task.time:
        segments = TimeSeriesSplit(n_splits=n, gap=task.gap).split(remaining)
        bounds = np.r_[0, np.cumsum(np.unique(units[dev], return_counts=True)[1])]

        def rows(indices):
            return np.arange(bounds[indices[0]], bounds[indices[-1]+1])

        splits = []
        for a, b in segments:
            val = rows(b)
            if first is not None:
                cohort = new_entities(dev[val])
                val = val[np.isin(dev[val], cohort)]
            kept_indices = purge(dev[rows(a)], dev[val])
            train = np.flatnonzero(np.isin(dev, kept_indices))
            splits.append((train, val))
    elif task.group:
        cv = StratifiedGroupKFold if task.classification else GroupKFold
        splits = list(cv(n, shuffle=True, random_state=seed).split(dev, y, units[dev]))
    else:
        cv = StratifiedKFold if task.classification else KFold
        splits = list(cv(n, shuffle=True, random_state=seed).split(dev, y))
    for a, b in splits:
        if not len(a) or not len(b) or np.intersect1d(units[dev[a]], units[dev[b]]).size:
            raise ValueError("Empty fold or leaking validation units")
        if task.classification and (len(np.unique(y[a])) < 2 or
                                    not np.array_equal(np.unique(y[a]), np.unique(y[b]))):
            raise ValueError("Missing classes in development folds")
    return dict(dev=dev, confirm=confirm, audit=audit), [(a.tolist(), b.tolist()) for a, b in splits]


def check(pred, n, labels):
    shape = (n,) if labels is None else (n, len(labels))
    if pred.shape != shape or not np.isfinite(pred).all():
        raise ValueError("Invalid forecast shape or nonfinite values")
    if labels is not None and (np.min(pred) < 0 or np.max(pred) > 1 or
                               not np.allclose(pred.sum(axis=1), 1., atol=1e-7, rtol=1e-6)):
        raise ValueError("Invalid probabilities")
    return pred


def dev_scores(task, dev, splits, labels, pred):
    y = task.target_values(dev)
    rows = np.concatenate([b for _, b in splits])
    check(pred, len(rows), labels)
    parts = np.split(pred, np.cumsum([len(b) for _, b in splits])[:-1])
    return dict(pooled=score(task, y[rows], pred, labels),
                folds=[score(task, y[b], p, labels) for (_, b), p in zip(splits, parts)])


def screen(cfg, control, arms):
    task = task_from(cfg)
    direction = 1 if task.higher else -1
    results = {}
    for name, row in arms.items():
        gain = direction * (row["pooled"] - control["pooled"])
        deltas = [direction * (a-b) for a, b in zip(row["folds"], control["folds"], strict=True)]
        passes = (gain > cfg["margin"] + EPS and sum(d > EPS for d in deltas) > len(deltas)/2
                  and (not task.time or deltas[-1] > EPS))
        results[name] = dict(gain=gain, folds=deltas, eligible=bool(passes))
    eligible = [name for name, row in results.items() if row["eligible"]]
    finalist = min(eligible, key=lambda k: (-results[k]["gain"], k), default=None)
    return dict(finalist=finalist, development=results)


def grouped_time_blocks(units, groups):
    """Treat time blocks connected by a repeated entity as one bootstrap unit."""
    parent = list(range(int(max(units))+1))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen = {}
    for unit, group in zip(units, groups, strict=True):
        prior = seen.setdefault(group, unit)
        parent[root(unit)] = root(prior)
    return np.asarray([root(u) for u in units])


def confirm(cfg, frame, labels, control, challenger):
    task = task_from(cfg)
    units = keys(frame, task)
    if task.time:
        units = np.unique(units, return_inverse=True)[1] // cfg["time_block"]
        if task.group:
            units = grouped_time_blocks(units, frame[task.group])
    estimate = paired(task, task.target_values(frame), labels, units,
                      {"selected": challenger, "control": control}, {"control": ["control"]},
                      draws=1000, seed=cfg["seed"] + 2)
    comparison = estimate["comparisons"]["control"]
    low = comparison["interval"][0]
    if estimate["units"] < cfg["min_units"] or estimate["valid"] < .95 * estimate["draws"]:
        reason = "insufficient_support"
    elif low is None or min(low, comparison["gain"]) <= cfg["margin"] + EPS:
        reason = "margin_unconfirmed"
    else:
        reason = "confirmed"
    return dict(reason=reason, evidence=estimate)
