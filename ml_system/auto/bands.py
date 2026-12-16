"""Audit a frozen point forecast and the cost of refreshing its uncertainty interval."""

import json
import math
from pathlib import Path

import numpy as np

from .seal import save, sha


def radius(errors):
    """Integer arithmetic for the 90% finite-sample quantile."""
    rank = (9 * (len(errors) + 1) + 9) // 10
    if rank > len(errors):
        raise ValueError("Each calibration window needs at least nine observations")
    return float(np.partition(errors, rank - 1)[rank - 1])


def intervals(batch, errors, start, window, delay):
    # Forecast all rows of one batch before any of its outcomes may enter history.
    if min(window, delay) < 1 or start < window + delay - 1 or start > batch[-1]:
        raise ValueError(
            "Need a full window of released outcomes and at least one check batch"
        )
    end = start - delay + 1
    initial = np.searchsorted(batch, end)
    fixed = radius(errors[:initial])
    rolling = np.empty(len(batch) - np.searchsorted(batch, start))
    for history, current in windows(batch, start, window, delay):
        rolling[current] = radius(errors[history])
    return initial, fixed, rolling


def windows(batch, start, window, delay):
    cuts = np.searchsorted(batch, np.arange(batch[-1] + 2))
    for t in range(start, batch[-1] + 1):
        stop = t - delay + 1
        yield (
            slice(cuts[stop - window], cuts[stop]),
            slice(cuts[t] - cuts[start], cuts[t + 1] - cuts[start]),
        )


def conditioned(batch, errors, high, start, window, delay, pooled):
    widths = pooled.copy()
    future = high[batch >= start]
    fallback = 0
    for history, current in windows(batch, start, window, delay):
        for group in (False, True):
            use = future[current] == group
            if not use.any():
                continue
            available = errors[history][high[history] == group]
            if len(available) < 40:
                fallback += int(use.sum())
            else:
                widths[current][use] = radius(available)
    return widths, fallback


def compare(batch, gain, block, draws, seed, comparisons):
    count = int(batch[-1]) + 1
    if not 1 <= block <= count // 2 or comparisons < 1 or draws < 80 * comparisons:
        raise ValueError("Need two full blocks and enough draws to resolve both tails")
    sizes = np.bincount(batch)
    totals = np.bincount(batch, weights=gain)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    # Bootstrap sums and counts together. A lightly sampled day has fewer observations.
    for i in range(0, draws, 64):
        n = min(64, draws - i)
        starts = rng.integers(count, size=(n, math.ceil(count / block), 1))
        idx = ((starts + np.arange(block)) % count).reshape(n, -1)[:, :count]
        means[i : i + n] = totals[idx].sum(1) / sizes[idx].sum(1)
    q = 0.025 / comparisons
    return dict(
        mean=float(gain.mean()),
        percentiles=np.quantile(means, [q, 1 - q]).tolist(),
        nominal_mass=1 - 2 * q,
        block=block,
        draws=draws,
        seed=seed,
        comparisons=comparisons,
    )


def audit(
    rows,
    *,
    start,
    window,
    block,
    delay=1,
    draws=5000,
    seed=4101,
    comparisons=1,
    condition=False,
):
    """Rows are ordered [batch, observation, prediction]. A batch is an atomic forecast."""
    if any(
        type(x) is not int
        for x in (start, window, block, delay, draws, seed, comparisons)
    ):
        raise ValueError("Batch and resampling options must be integers")
    if (
        not isinstance(rows, list)
        or not rows
        or any(
            not isinstance(row, (tuple, list))
            or len(row) != 3
            or any(type(x) not in (int, float) for x in row)
            for row in rows
        )
    ):
        raise ValueError("Expected numeric triples")
    data = np.asarray(rows, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("All inputs must be finite")
    t, y, pred = data.T
    if t[0] != 0 or not np.isin(np.diff(t), [0, 1]).all():
        raise ValueError("Use ordered consecutive batches starting at zero")
    t = t.astype(int)
    residual = y - pred
    errors = abs(residual)
    initial, fixed, rolling = intervals(t, errors, start, window, delay)
    peak, extreme = [
        float(np.quantile(values[:initial], 0.9)) for values in (pred, errors)
    ]
    check = t >= start
    names = ["fixed", "rolling"]
    radii = [np.full(len(rolling), fixed), rolling]
    if condition:
        conditioned_radii, fallback = conditioned(
            t, errors, pred > peak, start, window, delay, rolling
        )
        names.append("conditioned")
        radii.append(conditioned_radii)
    width = np.column_stack(radii)
    outside = np.maximum(0, errors[check, None] - width)
    scores = 2 * width + 20 * outside
    if not np.isfinite(scores).all():
        raise ValueError("Interval score overflow")

    def profile(selection, forecasts=False):
        n = int(selection.sum())
        if not n:
            return None
        r = residual[selection]
        out = dict(
            n=n,
            bias=float(r.mean()),
            variance=float(np.var(r)),
            extreme_rate=float((abs(r) > extreme).mean()),
        )
        if forecasts:
            idx = selection[check]
            for j, name in enumerate(names):
                out[name] = dict(
                    coverage=float((outside[idx, j] == 0).mean()),
                    mean_width=float(2 * width[idx, j].mean()),
                    score=float(scores[idx, j].mean()),
                )
        return out

    def segment(selection, forecasts=False):
        full = profile(selection, forecasts)
        high = profile(selection & (pred > peak), forecasts)
        rest = profile(selection & (pred <= peak), forecasts)
        parts = [s for s in (high, rest) if s]
        within = sum(s["n"] * s["variance"] for s in parts) / full["n"]
        between = (
            sum(s["n"] * (s["bias"] - full["bias"]) ** 2 for s in parts) / full["n"]
        )
        return dict(
            all=full,
            high=high,
            rest=rest,
            within=within,
            between=between,
            high_fraction=high["n"] / full["n"] if high else 0,
        )

    result = dict(
        start=start,
        window=window,
        delay=delay,
        fixed_radius=fixed,
        thresholds=dict(prediction=peak, absolute_error=extreme),
        calibration=segment(np.arange(len(rows)) < initial),
        check=segment(check, True),
        score_reduction=compare(
            t[check] - start,
            scores[:, 0] - scores[:, 1],
            block,
            draws,
            seed,
            comparisons,
        ),
        scope="Historical audit. Coverage and block percentiles can change under shift.",
    )

    if condition:
        result["conditioning"] = dict(
            fallback_rows=fallback,
            minimum_rows=40,
            score_reduction=compare(
                t[check] - start,
                scores[:, 1] - scores[:, 2],
                block,
                draws,
                seed,
                comparisons,
            ),
        )
    return result


def bind(cmds):
    p = cmds.add_parser(
        "bands", help="Check forecast uncertainty by time and predicted load"
    )
    p.add_argument("rows", type=Path)
    p.add_argument("out", type=Path)
    for name in ("start", "window", "block"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument(
        "--condition",
        action="store_true",
        help="Compare separate widths for high and ordinary forecasts",
    )
    p.add_argument("--delay", type=int, default=1)


def main(a):
    digest = sha(a.rows)
    result = audit(
        json.loads(a.rows.read_bytes()),
        start=a.start,
        window=a.window,
        block=a.block,
        delay=a.delay,
        condition=a.condition,
    )
    if digest != sha(a.rows):
        raise ValueError("Input changed during audit")
    print(
        json.dumps(
            dict(
                receipt=save(a.out, dict(input_hash=digest, **result)),
                gain=result["score_reduction"],
            )
        )
    )
