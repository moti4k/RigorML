"""Audit actual development assignments before comparing earlier experiments."""

import csv
import hashlib
import io
import re
from collections import Counter

from .prior_work import DEV, identifier

FIELDS = (
    "data_id",
    "split_id",
    "seed",
    "fold",
    "role",
    "unit",
    "group",
    "decision",
    "label_ready",
)
TRACE = ("features_ready", "preprocess_fit")
BOUNDARIES = ("grouped", "forward", "grouped-forward")
LIMIT = 64 * 1024**2
MAX_ROWS = 250000
REPAIR = (
    "Do not use these scores for selection. Repair the split, give it a new ID "
    "and rerun both methods with the same evaluator."
)


def tick(value):
    if not re.fullmatch(r"-?[0-9]{1,19}", value):
        raise ValueError("Supply comparable integer clock ticks")
    return int(value)


def audit(path, expected, boundary, split, trials):
    """Report violations per seed/fold. Retain evaluation keys only in memory."""
    if (
        boundary not in BOUNDARIES
        or not split
        or not expected
        or not 2 <= expected <= MAX_ROWS
    ):
        raise ValueError(
            "Supply --split-id, --boundary and --assignment-count (2 to 250000)"
        )
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Use a regular assignment CSV up to 64 MiB")
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Assignment CSV too large")
    grouped = boundary != "forward"
    forward = boundary != "grouped"
    folds, metadata = {}, {}
    dataset = None
    n = 0
    try:
        table = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        traced = sorted(table.fieldnames or []) == sorted(FIELDS + TRACE)
        if not traced and sorted(table.fieldnames or []) != sorted(FIELDS):
            raise ValueError("Unexpected columns for split assignments")
        for n, row in enumerate(table, 1):
            if n > expected or None in row or None in row.values():
                raise ValueError("Unexpected assignment or missing field")
            if not all(
                row[k] and identifier(row[k]) == row[k]
                for k in ("data_id", "seed", "fold", "unit", "split_id")
            ):
                raise ValueError(f"Invalid identifier in assignment {n}")
            dataset = dataset or row["data_id"]
            if (
                row["data_id"] != dataset
                or row["split_id"] != split
                or row["role"] not in ("fit", "dev")
            ):
                raise ValueError(
                    "Require one dataset, one requested split and fit/dev roles"
                )
            group = row["group"]
            if grouped and (not group or identifier(group) != group):
                raise ValueError("A group ID is required for every grouped assignment")
            decision = tick(row["decision"]) if forward else None
            ready = tick(row["label_ready"]) if forward else None
            if forward and ready < decision:
                raise ValueError(
                    "A label cannot be available before its prediction in a forward study"
                )
            unit = row["unit"]
            facts = (group if grouped else None, decision, ready)
            if metadata.setdefault(unit, facts) != facts:
                raise ValueError("One unit has conflicting split metadata")
            key = row["seed"], row["fold"]
            if key not in folds:
                if len(folds) >= 5000:
                    raise ValueError("Supply at most 5000 seed/fold pairs")
                folds[key] = {"fit": set(), "dev": set()}
            arm = folds[key][row["role"]]
            if unit in arm:
                raise ValueError("Duplicate assignment within a role")
            arm.add(unit)
            if traced:
                if row["preprocess_fit"] not in ("0", "1"):
                    raise ValueError("preprocess_fit must be 0 or 1 for every unit")
                if row["preprocess_fit"] == "1" and row["role"] == "dev":
                    folds[key].setdefault("leaked", set()).add(unit)
                if forward and tick(row["features_ready"]) > decision:
                    folds[key].setdefault("future", set()).add(unit)
    except csv.Error as e:
        raise ValueError("Malformed assignment CSV") from e
    if n != expected:
        raise ValueError("Assignment count differs from the original split export")
    for r in trials:
        if (
            r["panel"] in DEV
            and r["split_id"] == split
            and (r["data_id"] != dataset or (r["seed"], r["fold"]) not in folds)
        ):
            raise ValueError(
                "An existing trial is outside the supplied assignment manifest"
            )
    details = []
    dev_groups = set()
    dependent = forward
    counts = Counter()
    for (seed, fold), parts in sorted(folds.items()):
        fit, dev = parts["fit"], parts["dev"]
        if not fit or not dev:
            raise ValueError("Require fit and dev examples for every fold")
        issues = {"reused_units": len(fit & dev)}
        if grouped:
            for u in dev:
                key = (seed, metadata[u][0])
                if key in dev_groups:
                    dependent = True
                dev_groups.add(key)
            seen = {metadata[u][0] for u in fit}
            issues["seen_group_rows"] = sum(metadata[u][0] in seen for u in dev)
        if forward:
            start = min(metadata[u][1] for u in dev)
            issues["late_fit_labels"] = sum(metadata[u][2] >= start for u in fit)
        if traced:
            issues["preprocess_dev_rows"] = len(parts.get("leaked", ()))
            if forward:
                issues["late_feature_units"] = len(parts.get("future", ()))
        if any(issues.values()):
            details.append(
                dict(seed=seed, fold=fold, fit=len(fit), dev=len(dev), **issues)
            )
        counts.update(issues)
    report = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        data_id=dataset,
        split_id=split,
        boundary=boundary,
        assignments=n,
        dependent=dependent,
        folds=len(folds),
        violations=len(details),
        counts=dict(counts),
        examples=details[:20],
        scope=("Declared fit membership and feature clocks only. Verify against native traces."
               if traced and forward else "Declared fit membership only. Feature time unchecked."
               if traced else "Only the supplied assignments. Verify native indices, coverage, features and preprocessing separately."),
    )
    return report, {k: v["dev"] for k, v in folds.items()}


def check_oof(report, units, paired):
    """Require the very same predictions for the requested seed, not just equal sizes."""
    ctx = paired["context"]
    if ctx["data_id"] != report["data_id"] or ctx["split_id"] != report["split_id"]:
        raise ValueError("OOF data does not match the assignment manifest")
    if (
        sum(len(v) for (seed, _), v in units.items() if seed == ctx["seed"])
        != paired["n"]
    ):
        raise ValueError(
            "OOF predictions do not cover the manifest's development units"
        )


def blocked_comparison(trials, control):
    return dict(control=control, groups=[], excluded=dict(unverified_split=len(trials)))
