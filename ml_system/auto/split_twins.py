"""Identify numeric thresholds that agree on all fit rows but separate new observations."""

import csv
import json
from pathlib import Path
import numpy as np


def audit(x, query, *, labels=None, min_side=None):
    """Compare prefixes and suffixes without materializing a matrix of row pairs."""
    x, q = np.asarray(x, float), np.asarray(query, float)
    if (
        x.ndim != 2
        or len(x) < 4
        or x.shape[1] < 2
        or q.ndim != 2
        or not len(q)
        or q.shape[1] != x.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError(
            "Need finite numeric inputs, two columns, four fit rows and a query"
        )
    n, d = x.shape
    names = list(range(d)) if labels is None else list(labels)
    if len(names) != d or len(set(names)) != d:
        raise ValueError("Provide unique column names")
    minimum = max(2, (n + 19) // 20) if min_side is None else min_side
    if type(minimum) is not int or not 1 <= minimum <= n // 2:
        raise ValueError("Invalid minimum observations per side")
    hit = np.zeros(len(q), bool)
    found = active = 0
    witnesses = []
    for i in range(d - 1):
        order = x[:, i].argsort(kind="stable")
        a = x[order, i]
        cuts = np.flatnonzero(a[1:] > a[:-1]) + 1
        cuts = cuts[(cuts >= minimum) & (cuts <= n - minimum)]
        if not len(cuts):
            continue
        for j in range(i + 1, d):
            for sign in (1, -1):
                b = sign * x[order, j]
                lo = np.maximum.accumulate(b)[cuts - 1]
                hi = np.minimum.accumulate(b[::-1])[::-1][cuts]
                valid = lo < hi
                size = cuts[valid]
                if not len(size):
                    continue
                found += len(size)

                # The largest left value is below the smallest right value iff
                # the oriented second feature induces the exact same partition.
                def midpoint(low, high):
                    v = low / 2 + high / 2
                    return np.where((v >= low) & (v < high), v, low)

                t = midpoint(a[size - 1], a[size])
                # Reverse a native <= split with >. Equality must cross sides too.
                u = (
                    midpoint(lo[valid], hi[valid])
                    if sign == 1
                    else -midpoint(-hi[valid], -lo[valid])
                )
                first = np.searchsorted(t, q[:, i], side="left")
                second = np.searchsorted(
                    u, sign * q[:, j], side="left" if sign == 1 else "right"
                )
                hit |= first != second
                left = np.minimum(first, second)
                right = np.maximum(first, second)
                counts = np.cumsum(
                    np.bincount(left, minlength=len(t) + 1)
                    - np.bincount(right, minlength=len(t) + 1)
                )[:-1]
                active += int(np.count_nonzero(counts))
                if counts.max():
                    k = counts.argmax()
                    witnesses.append(
                        dict(
                            first=names[i],
                            second=names[j],
                            le=float(t[k]),
                            other_rule="<=" if sign == 1 else ">",
                            other_cut=float(sign * u[k]),
                            fit_left=int(size[k]),
                            affected=int(counts[k]),
                        )
                    )
                    witnesses = sorted(witnesses, key=lambda v: -v["affected"])[:10]
    return dict(
        fit=n,
        query=len(q),
        minimum=minimum,
        matching_partitions=found,
        disagreeing_partitions=active,
        affected=int(hit.sum()),
        examples=witnesses,
        scope="Raw midpoint splits only. Verify actual model thresholds before attributing an error.",
    )


def stress(x, y, query, *, trainer=None, tolerance=1e-8):
    """Refit in every cyclic column order. Supply a fresh fitted estimator per call."""
    a, b, t = (np.asarray(v, float) for v in (x, query, y))
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or a.shape[1] < 2
        or not len(a)
        or not len(b)
        or t.shape != (len(a),)
        or not all(np.isfinite(v).all() for v in (a, b, t))
        or tolerance < 0
        or not np.isfinite(tolerance)
    ):
        raise ValueError("Check finite aligned panels and nonnegative tolerance")
    if trainer is None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        def trainer(data, target):
            return HistGradientBoostingRegressor(
                max_iter=96, max_leaf_nodes=15, random_state=76, early_stopping=False
            ).fit(data, target)

    def evaluate(order):
        fit = a[:, order]
        model = trainer(fit, t.copy())
        output = []
        for data in (fit, b[:, order]):
            p = np.asarray(model.predict(data), float)
            if p.shape != (len(data),) or not np.isfinite(p).all():
                raise ValueError("Expected one finite prediction per row")
            output.append(p.copy())
        return np.concatenate(output)

    order = np.arange(a.shape[1])
    first = evaluate(order)
    repeated = evaluate(order)
    repeat_delta = float(np.max(np.abs(first - repeated)))
    low = first.copy()
    high = first.copy()
    for shift in range(1, len(order)):
        p = evaluate(np.roll(order, -shift))
        np.minimum(low, p, out=low)
        np.maximum(high, p, out=high)
    ranges = high - low
    fit_max = float(ranges[: len(a)].max())
    delta = ranges[len(a) :]
    changed = int((delta > tolerance).sum())
    if repeat_delta > tolerance:
        status = "unstable-repeat"
    elif fit_max > tolerance:
        status = "fit-changes"
    elif changed:
        status = "same-fit-different-query"
    else:
        status = "no-change-observed"
    return dict(
        status=status,
        fits=len(order) + 1,
        tolerance=tolerance,
        repeat_delta=repeat_delta,
        max_fit_range=fit_max,
        max_query_range=float(delta.max()),
        changed_queries=changed,
        scope="Only cyclic orders and one repeat. No target labels used from query.",
    )


def bind(cmds):
    p = cmds.add_parser(
        "split-twins", help="Report equivalent cuts and optional model sensitivity"
    )
    p.add_argument("fit", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--min-side", type=int)
    p.add_argument(
        "--stress-target",
        help="Fit HGB once per cyclic order plus one repeat using this fit-only response",
    )


def main(args):
    def read(path, features):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if any((rows.fieldnames or []).count(k) != 1 for k in features):
                raise ValueError("Unknown or ambiguous feature")
            result = []
            for row in rows:
                if None in row or not all((row[k] or "").strip() for k in features):
                    raise ValueError("Incomplete or malformed row")
                result.append([float(row[k]) for k in features])
            return np.asarray(result, float)

    target = args.stress_target
    if target in args.features:
        raise ValueError("Keep the response outside the feature list")
    fit = read(args.fit, args.features + ([target] if target else []))
    q = read(args.query, args.features)
    x = fit[:, : len(args.features)] if fit.ndim == 2 else fit
    report = audit(x, q, labels=args.features, min_side=args.min_side)
    if target:
        report["model"] = stress(x, fit[:, -1], q)
    print(json.dumps(report, indent=2, allow_nan=False))
