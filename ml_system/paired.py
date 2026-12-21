"""Compare predictions from any two systems on exactly the same rows and units."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fit_budget import sha
from .probability_guard import read_forecast

METRICS = ("log_loss", "accuracy", "brier", "mae", "rmse")


def frame(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    if set(expected) != set(columns) or len(columns) != len(expected) or len(set(columns)) != len(columns):
        raise ValueError(f"Expected exactly {expected} in {path.name}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (df.empty or not isinstance(df.index, pd.RangeIndex)
            or any(df[k].str.strip().eq("").any() for k in columns)):
        raise ValueError(f"Missing values or malformed rows in {path.name}")
    return df


def contributions(prediction, target, metric, classes=None):
    if metric in ("mae", "rmse"):
        y = np.asarray(target, dtype=np.float64)
        p = np.asarray(prediction, dtype=np.float64)
        if p.ndim != 1 or p.shape != y.shape or not np.isfinite(p).all() or not np.isfinite(y).all():
            raise ValueError("Invalid scalar predictions or targets")
        return (y-p)**2 if metric == "rmse" else np.abs(y-p)
    labels = pd.Index(classes).get_indexer(target)
    if (labels < 0).any():
        raise ValueError("Unknown class in held targets")
    p = prediction[np.arange(len(labels)), labels]
    if metric == "log_loss":
        eps = np.finfo(float).eps
        return -np.log(np.clip(p, eps, 1-eps))
    if metric == "brier":
        # Sum of squared errors across all classes, range [0,2].
        return np.maximum(0., 1 - 2*p + (prediction**2).sum(axis=1))
    if metric == "accuracy":
        return (prediction.argmax(axis=1) == labels).astype(float)
    raise ValueError("Unknown metric")


def summarize(base, proposed, groups, metric, seed=81, margin=0., draws=2000):
    """Resample paired sufficient statistics, retaining each unit's original row count."""
    if (metric not in METRICS or margin < 0 or not np.isfinite(margin) or seed < 0 or draws < 1
            or len(base) != len(groups) or len(proposed) != len(base)
            or not np.isfinite(base).all() or not np.isfinite(proposed).all()):
        raise ValueError("Invalid comparison")
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    if len(counts) < 2:
        raise ValueError("Require at least two resampling units")
    a, b = [np.bincount(idx, weights=x) for x in (base, proposed)]
    direction = 1 if metric == "accuracy" else -1

    def aggregate(total, n):
        mean = total/n
        return np.sqrt(mean) if metric == "rmse" else mean

    control, candidate = [float(aggregate(x.sum(), len(base))) for x in (a, b)]
    if not np.isfinite([control, candidate]).all():
        raise ValueError("Scores overflowed. Check prediction units.")
    rng = np.random.default_rng(seed)
    batch = max(1, min(64, 500_000//len(counts)))
    deltas = direction * (b-a)
    changes = []
    for i in range(0, draws, batch):
        picked = rng.integers(len(counts), size=(min(batch, draws-i), len(counts)))
        sizes = counts[picked].sum(axis=1)
        if metric == "rmse":
            # Use one global root per model within each draw, never the mean of group RMSEs.
            gain = aggregate(a[picked].sum(axis=1), sizes) - aggregate(b[picked].sum(axis=1), sizes)
        else:
            gain = deltas[picked].sum(axis=1)/sizes
        changes.extend(gain)
    low, high = map(float, np.quantile(changes, [.025, .975]))
    difference = direction * (candidate-control)
    tol = max(1e-14, 1e-12*max(abs(control), abs(candidate)))
    effect = max(margin, tol)
    if abs(difference) <= tol:
        outcome = "tied_score"
    elif difference > effect and low > effect:
        outcome = "supports_candidate"
    elif difference < -effect and high < -effect:
        outcome = "supports_baseline"
    else:
        outcome = "uncertain"
    by_unit = direction * (aggregate(b, counts)-aggregate(a, counts))
    # Prefix/suffix sums avoid catastrophic cancellation when one unit dominates.
    def without_each(values):
        prefix = np.r_[0., np.cumsum(values[:-1])]
        suffix = np.r_[np.cumsum(values[:0:-1])[::-1], 0.]
        return aggregate(prefix + suffix, len(base) - counts)

    def share(values):
        loss = counts - values if metric == "accuracy" else values
        return float(loss.max()/loss.sum()) if loss.sum() > 0 else None

    leave_one = direction * (without_each(b) - without_each(a))
    reversal = (leave_one < -tol) if difference > tol else (
        leave_one > tol if difference < -tol else np.zeros(len(counts), dtype=bool))
    sensitivity = dict(largest_baseline_loss_share=share(a), largest_candidate_loss_share=share(b),
                       leave_one_gain_range=[float(leave_one.min()), float(leave_one.max())],
                       sign_reversals=int(reversal.sum()))
    return dict(metric=metric, rows=len(base), units=len(counts), baseline=control, candidate=candidate,
                sensitivity=sensitivity,
                gain=difference, interval95=[low, high], margin=margin, decision=outcome,
                units_improved=int(np.sum(by_unit > tol)), units_worse=int(np.sum(by_unit < -tol)),
                worst_unit_gain=float(by_unit.min()), seed=seed, draws=draws)


def compare(truth, baseline, candidate, key, target, metric, unit=None, seed=81, margin=0.):
    files = dict(truth=truth, baseline=baseline, candidate=candidate)
    sources = {k: sha(f) for k, f in files.items()}
    y = frame(truth, [key, target] + ([unit] if unit else []))
    if not y[key].is_unique:
        raise ValueError("Repeated held IDs")
    labels, arrays = None, []
    for path in (baseline, candidate):
        if metric in ("mae", "rmse"):
            df = frame(path, [key, target])
            ids, p = df[key], df[target].to_numpy(dtype=float)
        else:
            ids, names, p = read_forecast(path, key)
            if labels is not None and names != labels:
                raise ValueError("Class order differs")
            labels = names
        if not ids.equals(y[key]):
            raise ValueError("Row identifiers or order differ")
        arrays.append(contributions(p, y[target], metric, labels))
    if {k: sha(f) for k, f in files.items()} != sources:
        raise ValueError("Changed inputs during evaluation")
    groups = y[unit].to_numpy() if unit else np.arange(len(y))
    return dict(**summarize(*arrays, groups, metric, seed, margin), resample=unit or "rows",
                sha256=sources, interpretation="Positive gain favors the candidate. Conditional on the supplied split.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--metric", choices=METRICS, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--unit", help="Column of independent group IDs or prespecified blocks, in truth only")
    group.add_argument("--iid", action="store_true", help="Treat individual rows as independent")
    parser.add_argument("--margin", type=float, default=0., help="Minimum improvement worth adopting")
    parser.add_argument("--seed", type=int, default=81)
    args = parser.parse_args()
    try:
        stats = compare(args.truth, args.baseline, args.candidate, args.id, args.target, args.metric,
                        args.unit, args.seed, args.margin)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    from .studio.session import publish
    publish(metric=stats["metric"], direction="max" if args.metric == "accuracy" else "min",
            baseline=stats["baseline"], value=stats["candidate"], interval=stats["interval95"],
            rows=stats["rows"], units=stats["units"])
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
