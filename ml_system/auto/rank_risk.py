"""Estimate relative rank probabilities from dispersion, assuming zero drift."""

import csv
from datetime import date
import io
import hashlib
import json
from pathlib import Path

import numpy as np

from .seal import save, sha


def _buckets(n, groups):
    if not isinstance(groups, int) or groups < 2 or n < groups or n % groups:
        raise ValueError("Use at least two equal groups dividing the item count")
    return n // groups


def observed(values, groups=5):
    """Fractional membership for a tie that straddles a boundary."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected one finite outcome per item")
    width = _buckets(len(x), groups)
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    stop = counts.cumsum()[:, None]
    left = np.arange(groups) * width
    overlap = np.minimum(stop, left + width) - np.maximum(stop - counts[:, None], left)
    return (np.maximum(overlap, 0) / counts[:, None])[index]


def rps(prediction, actual):
    """M6 convention, including the final cumulative probability in the mean."""
    p, y = (np.asarray(a, dtype=float) for a in (prediction, actual))
    if p.ndim != 2 or p.shape != y.shape or not len(p) or p.shape[1] < 2:
        raise ValueError("Expected aligned probability tables")
    for a in (p, y):
        if not (a >= 0).all() or not np.allclose(a.sum(1), 1, atol=1e-8, rtol=0):
            raise ValueError("Every row must be a probability distribution")
    return float(np.mean(np.cumsum(p - y, axis=1) ** 2))


def simulation(draws, groups):
    """Share capacity on exact ties. The negative path reverses all groups."""
    count, n = draws.shape
    width = _buckets(n, groups)
    order = np.argsort(draws, axis=1)
    ordered = np.take_along_axis(draws, order, axis=1)
    crossing = np.arange(width, n, width)
    ties = np.any(ordered[:, crossing - 1] == ordered[:, crossing], axis=1)
    by_group = order[~ties].reshape((~ties).sum(), groups, width)
    total = np.column_stack(
        [np.bincount(ids.ravel(), minlength=n) for ids in by_group.transpose(1, 0, 2)]
    ).astype(float)
    for row in draws[ties]:
        total += observed(row, groups)
    return (total + total[:, ::-1]) / (2 * count)


def forecast(changes, *, groups=5, seed=52, pairs=4096):
    """Input rows are historical shocks, columns in deterministic item order."""
    x = np.asarray(changes, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or pairs < 1:
        raise ValueError(
            "Supply at least two complete finite changes and a positive pair count"
        )
    t, n = x.shape
    _buckets(n, groups)
    x = (x - x.mean(0)) / np.sqrt(t - 1)
    rng = np.random.default_rng(seed)
    joint = rng.standard_normal((pairs, t)) @ x
    independent = rng.standard_normal((pairs, n)) * np.linalg.norm(x, axis=0)
    if not np.isfinite(joint + independent).all():
        raise ValueError("Rescale the changes")
    return {
        "uniform": np.full((n, groups), 1 / groups),
        "independent": simulation(independent, groups),
        "half_joint": simulation((joint + independent) / np.sqrt(2), groups),
        "joint": simulation(joint, groups),
    }


def snapshot(data, as_of, lookback):
    """Ignore rows after cutoff. Missing observations need an explicit upstream policy."""
    rows = {}
    if lookback < 2:
        raise ValueError("Lookback must cover at least two changes")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if reader.fieldnames != ["date", "item", "value"]:
        raise ValueError("Expected CSV header date,item,value")
    for row in reader:
        day = date.fromisoformat(row["date"])
        if day > as_of:
            continue
        item = row["item"]
        obs = rows.setdefault(day, {})
        value = float(row["value"])
        if (
            not item
            or not item.strip()
            or item in obs
            or None in row
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Require one positive finite value per date and item")
        obs[item] = value
    dates = sorted(rows)[-lookback - 1 :]
    if len(dates) < 3 or dates[-1] != as_of:
        raise ValueError("Need the requested origin and at least two earlier dates")
    items = sorted(rows[as_of])
    if any(rows[day].keys() != rows[as_of].keys() for day in dates):
        raise ValueError(
            "Incomplete panel. Resolve missing data and exits before forecasting"
        )
    levels = [[rows[d][i] for i in items] for d in dates]
    return dates, items, np.diff(np.log(levels), axis=0)


def bind(cmds):
    p = cmds.add_parser("rank-risk", help=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--as-of", type=date.fromisoformat, required=True)
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--groups", type=int, default=5)
    p.add_argument("--seed", type=int, default=52)
    p.add_argument(
        "--relative",
        action="store_true",
        help="Also test independent shocks after removing each date's equal-weight mean",
    )


def main(args):
    data = args.data.read_bytes()
    dates, items, changes = snapshot(data, args.as_of, args.lookback)
    forecasts = forecast(changes, groups=args.groups, seed=args.seed)
    if args.relative:
        relative = changes - changes.mean(axis=1, keepdims=True)
        forecasts["relative_independent"] = forecast(
            relative, groups=args.groups, seed=args.seed
        )["independent"]
    record = dict(
        source_sha256=hashlib.sha256(data).hexdigest(),
        code_sha256=sha(Path(__file__)),
        numpy=np.__version__,
        seed=args.seed,
        dates=[d.isoformat() for d in dates],
        items=items,
        groups=args.groups,
        pairs=4096,
        order="lowest to highest future relative return, one probability row per item",
        assumption="Zero drift and stable covariance. No execution or profit estimate.",
        probabilities={k: v.tolist() for k, v in forecasts.items()},
    )
    print(json.dumps({"receipt": save(args.output, record), "items": len(items)}))
