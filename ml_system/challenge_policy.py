"""Independent splits, prediction checks and promotion rules for a protected control."""
import math

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit

from .diagnose import paired
from .exploration import time_key
from .sealed import task_from
from .task import feature_frame, score

DEFAULTS = dict(folds=3, seed=42, max_fits=12, margin=0., min_units=8, time_block=7,
                exclude=[], guard=[], brief="", timeout=1800)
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
    if (task.group is not None) != (task.split == "group") or (task.time is not None) != (task.split == "time"):
        raise ValueError("Declare the split key appropriate to the split")
    if task.target in {task.time, task.group} or type(task.gap) is not int:
        raise ValueError("Invalid split key or gap")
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


def partition(frame, cfg):
    """Split twice without using labels. CV indices refer exclusively to development rows."""
    task = task_from(cfg)
    units = keys(frame, task)
    unique = np.unique(units)
    n = cfg["folds"]
    if task.time:
        order = np.argsort(units, kind="stable")
    else:
        order = np.arange(len(frame))
        np.random.default_rng(cfg["seed"]).shuffle(unique)

    def cut(values):
        end = len(values) - max(1, len(values) // 4)
        if end <= task.gap:
            raise ValueError("Not enough units for held partitions and gaps")
        held = order[np.isin(units[order], values[end:])]
        return values[:end-task.gap], held

    remaining, audit = cut(unique)
    remaining, confirm = cut(remaining)
    dev = order[np.isin(units[order], remaining)]
    y = task.target_values(frame.iloc[dev])
    seed = cfg["seed"] + 1
    if task.time:
        segments = TimeSeriesSplit(n_splits=n, gap=task.gap).split(remaining)
        bounds = np.r_[0, np.cumsum(np.unique(units[dev], return_counts=True)[1])]

        def rows(indices):
            return np.arange(bounds[indices[0]], bounds[indices[-1]+1])

        splits = [(rows(a), rows(b)) for a, b in segments]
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


def confirm(cfg, frame, labels, control, challenger):
    task = task_from(cfg)
    units = keys(frame, task)
    if task.time:
        units = np.unique(units, return_inverse=True)[1] // cfg["time_block"]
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
