"""One optional accuracy diagnostic for independent out-of-fold predictions."""

import csv
import hashlib
import io
import math

from .prior_work import identifier


CONTEXT = ("data_id", "split_id", "seed", "control", "candidate")
FIELDS = (*CONTEXT, "panel", "metric", "unit", "fold", "truth", "before", "after")
LIMIT = 64 * 1024**2


def clears_threshold(better, worse):
    """For paired correctness indicators delta > SE iff b > w and (b-w)^2 > b+w."""
    return better > worse and (better - worse) ** 2 > better + worse


def assess(path, count, *, control, metric, split_id=None, assignments=None):
    if metric != "accuracy" or not control or not count or count < 2:
        raise ValueError(
            "Supply --metric accuracy, --control and --oof-count for one complete OOF comparison"
        )
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Use a regular CSV up to 64 MiB")
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("OOF file too large")
    table = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    try:
        fields = table.fieldnames
    except csv.Error as e:
        raise ValueError("Malformed paired CSV header") from e
    if sorted(fields or []) != sorted(FIELDS):
        raise ValueError("Unexpected columns for paired OOF accuracy")
    seen = set()
    context = None
    folds = {}
    try:
        for i, row in enumerate(table, 2):
            if None in row or not all(
                row[k] and identifier(row[k]) == row[k] for k in FIELDS
            ):
                raise ValueError(f"Missing or invalid OOF fields on line {i}")
            if (
                row["panel"] != "oof"
                or row["metric"] != metric
                or row["control"] != control
                or row["candidate"] == control
                or (split_id and row["split_id"] != split_id)
            ):
                raise ValueError(f"Different comparison on line {i}")
            current = {k: row[k] for k in CONTEXT}
            if context is not None and current != context:
                raise ValueError(
                    "Do not pool different methods, datasets, splits or seeds"
                )
            context = current
            if row["unit"] in seen or len(seen) >= count:
                raise ValueError("Expected one OOF prediction per independent unit")
            if assignments is not None and row["unit"] not in assignments.get(
                (row["seed"], row["fold"]), ()
            ):
                raise ValueError("OOF unit assigned to a different development fold")
            seen.add(row["unit"])
            a, b = (row[key] == row["truth"] for key in ("before", "after"))
            stats = folds.setdefault(
                row["fold"], dict(n=0, before=0, after=0, better=0, worse=0)
            )
            stats["n"] += 1
            stats["before"] += a
            stats["after"] += b
            stats["better"] += b and not a
            stats["worse"] += a and not b
    except csv.Error as e:
        raise ValueError("Malformed paired CSV") from e
    if len(seen) != count or not 2 <= len(folds) <= count:
        raise ValueError("Require complete coverage across at least two folds")
    totals = {
        k: sum(f[k] for f in folds.values())
        for k in ("before", "after", "better", "worse")
    }
    # d takes values -1, 0, 1. Its centered sum of squares is sum(d^2) - sum(d)^2/n.
    b, w = totals["better"], totals["worse"]
    delta = (b - w) / count
    se = math.sqrt((count * (b + w) - (b - w) ** 2) / (count * count * (count - 1)))
    # An exact integer comparison keeps a one-error gain at the boundary.
    follow = clears_threshold(b, w)
    losses = [key for key, f in folds.items() if f["before"] > f["after"]]
    setback = None
    if losses:

        def change(key):
            f = folds[key]
            return (f["better"] - f["worse"]) / f["n"]

        key = min(losses, key=lambda k: (change(k), k))
        setback = dict(fold=key, delta=change(key), **folds[key])
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        context=context,
        n=count,
        before=totals["before"] / count,
        after=totals["after"] / count,
        better=b,
        worse=w,
        delta=delta,
        standard_error=se,
        folds=len(folds),
        negative_folds=len(losses),
        worst_loss=setback,
        next="confirm_on_fresh_units" if follow else "keep_control",
        scope="One paired accuracy heuristic. Verify unit identities and training isolation. No significance claim or automatic promotion.",
    )
