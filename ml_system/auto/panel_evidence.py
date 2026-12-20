"""Deterministic comparisons for matched development panels, with no model calls."""

from collections import Counter
from fractions import Fraction
from math import isclose

from . import meter


def summarize(metric, names, folds):
    """Use decimal arithmetic for ties. Inputs are per-block losses on shared rows."""
    names = tuple(names)
    if metric not in ("log_loss", "rmse"):
        raise ValueError("Panel requires RMSE or log loss")
    if len(names) < 2 or len(set(names)) != len(names) or len(folds) < 2:
        raise ValueError("Use distinct methods and at least two blocks")
    if any(
        not isinstance(n, str) or not n.isprintable() or not n.strip() for n in names
    ):
        raise ValueError("Invalid method name")
    power = 2 if metric == "rmse" else 1
    counts = [meter.number(x["rows"], count=True, minimum=1) for x in folds]
    rows = sum(counts)
    # Loss sums permit exact removal of one block without subtracting nearly
    # equal floats. All methods use the same denominator for a given removal.
    mass = [
        [
            count * Fraction(str(meter.number(b["scores"][name]))) ** power
            for name in names
        ]
        for b, count in zip(folds, counts)
    ]
    total = list(map(sum, zip(*mass)))
    order = sorted(range(len(names)), key=total.__getitem__)
    best = order[0]

    def minimum(v):
        return min(range(len(names)), key=v.__getitem__)

    wins = Counter(names[minimum(row)] for row in mass)
    omitted = Counter()
    for row in mass:
        winner = minimum([s - r for s, r in zip(total, row)])
        omitted[names[winner]] += 1
    return dict(
        metric=metric,
        lower_is_better=True,
        rows=rows,
        blocks=len(counts),
        missing=sum(meter.number(x.get("missing", 0), count=True) for x in folds),
        order_for_ties=names,
        pooled={names[j]: float(total[j] / rows) ** (1 / power) for j in order},
        winner=names[best],
        tied_at_best=[n for n, s in zip(names, total) if s == total[best]],
        wins_by_block=dict(wins),
        wins_after_omission=dict(omitted),
        winner_changes=len(counts) - omitted[names[best]],
    )


def development(report, names):
    if not str(report["scope"]).startswith("Development diagnostics only."):
        raise ValueError("Use a development report only")
    result = summarize(report["metric"], names, report["folds"])
    for name, value in result["pooled"].items():
        if not isclose(value, meter.number(report["pooled"][name]), abs_tol=1e-10):
            raise ValueError("Pooled scores disagree with the panel")
    return dict(**result, source=meter.digest(report))


def risks(study):
    flags = set()
    if "winner_changes" in study:
        winner = study["winner"]
        wins = study["wins_by_block"]
        if study["winner_changes"] or len(study["tied_at_best"]) > 1:
            flags.add("fragile")
        if wins.get(winner, 0) < max(wins.values()):
            flags.add("conflict")
    else:
        span = study["omitted_change"]
        if span and span[0] <= 0 <= span[1] and span[0] != span[1]:
            flags.add("fragile")
        if (study["wins"] - study["losses"]) * study["change"] > 0:
            flags.add("conflict")
    return flags
