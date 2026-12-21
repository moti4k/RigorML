"""Compare paired forecasts across time, decision thresholds and label swaps."""

import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def numbers(values):
    raw = np.asarray(values)
    if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty numeric vector")
    result = raw.astype(np.float64, copy=False)
    if not np.isfinite(result).all() or (np.abs(result) > 1e100).any():
        raise ValueError("Invalid or oversized input")
    return result


def compare_days(days, delta, spans=(1, 3, 7)):
    """Row mean with centered whole-day sums and a Bartlett covariance window."""
    delta = numbers(delta)
    days = np.asarray(days)
    if (
        days.shape != delta.shape
        or days.dtype.kind not in "iu"
        or days.min() < 1
        or days.max() > date.max.toordinal()
    ):
        raise ValueError("Expected aligned calendar day ordinals")
    if not spans or any(type(w) is not int or not 1 <= w <= 366 for w in spans):
        raise ValueError("Spans must be positive calendar lengths up to 366")
    dates, idx, n = np.unique(
        days.astype(np.int64), return_inverse=True, return_counts=True
    )
    total = np.bincount(idx, weights=delta)
    mu = float(delta.mean())
    influence = total - mu * n
    g, size = len(dates), len(delta)
    omit = (total.sum() - total) / (size - n) if g > 1 else None
    windows = {}
    for w in spans:
        if g < max(8, 2 * w):
            windows[str(w)] = None
            continue
        variance = float(influence @ influence)
        pairs = 0
        for lag in range(1, w):
            left = np.searchsorted(dates, dates - lag)
            exact = dates[left] == dates - lag
            pairs += int(exact.sum())
            variance += (
                2 * (1 - lag / w) * float(influence[exact] @ influence[left[exact]])
            )
        se = float(np.sqrt(max(0, variance) * g / (g - 1)) / size)
        windows[str(w)] = {
            "se": se,
            "normal_95": [mu - 1.959963985 * se, mu + 1.959963985 * se],
            "lagged_day_pairs": pairs,
        }
    return dict(
        delta=mu,
        days=g,
        rows=size,
        missing_calendar_days=int(dates[-1] - dates[0] + 1 - g),
        better_days=int((total < 0).sum()),
        worse_days=int((total > 0).sum()),
        equal_day_delta=float(np.mean(total / n)),
        min_rows=int(n.min()),
        max_rows=int(n.max()),
        leave_one_day_range=[float(omit.min()), float(omit.max())] if g > 1 else None,
        bartlett=windows,
    )


def threshold_loss(y, p, a, b):
    """Integral on [a,b] of twice the elementary binary decision loss."""
    if not 0 <= a < b <= 1:
        raise ValueError("Invalid decision threshold interval")
    q = np.clip(p, a, b)
    return np.where(y == 0, (q - a) * (q + a), (b - q) * (2 - b - q))


def contrast(days, y, reference, candidate, kind):
    base = (reference - y) ** 2
    new = (candidate - y) ** 2
    out = compare_days(days, new - base)
    out.update(reference_loss=float(base.mean()), candidate_loss=float(new.mean()))
    if kind == "binary":
        bands = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
        parts = []
        for a, b in zip(bands, bands[1:]):
            diff = threshold_loss(y, candidate, a, b) - threshold_loss(
                y, reference, a, b
            )
            parts.append(dict(lower=a, upper=b, contribution=float(diff.mean())))
        if abs(sum(s["contribution"] for s in parts) - out["delta"]) > 1e-12:
            raise ValueError("Brier contributions do not reconcile")
        out["thresholds"] = parts
        out["mixed_threshold_preferences"] = any(
            p["contribution"] > 1e-14 for p in parts
        ) and any(p["contribution"] < -1e-14 for p in parts)
    return out


def grouped_loss(days, delta, groups):
    """Additive contributions from predeclared groups with paired predictions."""
    groups = np.asarray(groups)
    if (
        groups.shape != delta.shape
        or groups.dtype.kind not in "UO"
        or any(not isinstance(g, str) or not g or g.strip() != g for g in groups)
    ):
        raise ValueError("Expected one nonempty group name per row")
    names, codes, counts = np.unique(groups, return_inverse=True, return_counts=True)
    total = delta.sum()
    by_group = np.bincount(codes, weights=delta)
    # Work in grouped order to avoid rescanning the entire panel for each group.
    ordered = np.argsort(codes, kind="stable")
    dates = np.asarray(days)
    result = []
    offset = 0
    for name, count, value in zip(names, counts, by_group, strict=True):
        idx = ordered[offset : offset + count]
        offset += count
        entry = compare_days(dates[idx], delta[idx])
        entry.update(
            group=str(name),
            fraction=float(count / len(delta)),
            contribution=float(value / len(delta)),
            without_group=float((total - value) / (len(delta) - count))
            if count < len(delta)
            else None,
        )
        result.append(entry)
    return result


def evaluate(days, y, reference, candidate, kind, swapped=None, *, groups=None):
    """The swapped prediction must come from the same fitted model on mirrored inputs."""
    if kind not in ("binary", "signed"):
        raise ValueError("Choose binary or signed")
    args = [
        numbers(x)
        for x in [y, reference, candidate] + ([] if swapped is None else [swapped])
    ]
    if any(x.shape != args[0].shape for x in args):
        raise ValueError("Unpaired predictions")
    y, ref, raw = args[:3]
    if kind == "binary":
        if not np.isin(y, [0.0, 1.0]).all() or any(
            (x.min() < 0 or x.max() > 1) for x in args[1:]
        ):
            raise ValueError("Binary labels and probabilities in [0,1] required")
    result = dict(
        schema="forecast_value_v1",
        kind=kind,
        metric="brier" if kind == "binary" else "mse",
        candidate=contrast(days, y, ref, raw, kind),
        independent_confirmation=False,
    )
    if groups is not None:
        result["groups"] = grouped_loss(days, (raw - y) ** 2 - (ref - y) ** 2, groups)
    if swapped is not None:
        inverted = 1 - args[3] if kind == "binary" else -args[3]
        proj = (raw + inverted) / 2
        gain = float(np.mean((raw - inverted) ** 2) / 4)
        pair_loss = float(np.mean(((y - raw) ** 2 + (y - inverted) ** 2) / 2))
        if not np.isclose(
            np.mean((proj - y) ** 2) + gain, pair_loss, rtol=1e-11, atol=1e-14
        ):
            raise ValueError("Projection identity failed")
        result["symmetry"] = dict(
            mean_loss_of_both_views=pair_loss,
            reduction_vs_mean_of_views=gain,
            projected=contrast(days, y, ref, proj, kind),
            projected_vs_original=compare_days(days, (proj - y) ** 2 - (raw - y) ** 2),
        )
    return result


def read(raw, kind):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    keys = ["id", "date", "target", "reference", "candidate"]
    header = next(reader, None)
    grouped = bool(header and header[-1] == "group")
    labels = [] if grouped else None
    numeric = header[:-1] if grouped else header
    if numeric not in (keys, keys + ["swapped"]):
        raise ValueError(
            "Expected id,date,target,reference,candidate[,swapped][,group]"
        )
    seen = set()
    dates = []
    cols = [[] for _ in numeric[2:]]
    for i, row in enumerate(reader, 2):
        if (
            len(row) != len(header)
            or not row[0].strip()
            or row[0] != row[0].strip()
            or row[0] in seen
        ):
            raise ValueError(f"Invalid columns or duplicate ID at row {i}")
        seen.add(row[0])
        try:
            day = date.fromisoformat(row[1])
            if day.isoformat() != row[1]:
                raise ValueError
            dates.append(day.toordinal())
            if grouped:
                labels.append(row.pop())
            for col, value in zip(cols, row[2:], strict=True):
                col.append(float(value))
        except ValueError:
            raise ValueError(f"Invalid calendar date or number at row {i}") from None
    return evaluate(
        dates, *cols[:3], kind, cols[3] if len(cols) > 3 else None, groups=labels
    )


def bind(cmds):
    p = cmds.add_parser("forecast-value", help=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--kind", choices=("binary", "signed"), required=True)
    p.add_argument("--expect", help="Expected input SHA256")


def main(args):
    raw = args.file.read_bytes()
    receipt = hashlib.sha256(raw).hexdigest()
    if args.expect is not None and receipt != args.expect:
        raise ValueError("Input hash changed")
    try:
        result = read(raw, args.kind)
    except csv.Error:
        raise ValueError("Malformed CSV") from None
    print(json.dumps(dict(result, input_sha256=receipt), indent=2, allow_nan=False))
