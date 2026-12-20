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

    def largest(values):
        size = sum(map(abs, values))
        if not size:
            return None
        index = max(range(len(values)), key=lambda i: abs(values[i]))
        return dict(
            block=index + 1,
            rows=counts[index],
            row_share=counts[index] / rows,
            absolute_share=float(abs(values[index]) / size),
            sign=1 if values[index] > 0 else -1,
        )

    runner_up = order[1]
    return dict(
        influence=dict(
            leader_loss=largest([row[best] for row in mass]),
            runner_up=names[runner_up],
            lead_over_runner_up=largest([row[runner_up] - row[best] for row in mass]),
        ),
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


def pilot_replay(metric, names, folds, sizes):
    """Choose from prefixes only. Evaluate all choices on the same development suffix."""
    if (
        not sizes
        or any(type(n) is not int or n < 2 for n in sizes)
        or sorted(set(sizes)) != list(sizes)
        or sizes[-1] > len(folds) - 2
    ):
        raise ValueError(
            "Use increasing pilot lengths of at least two blocks and leave two for comparison"
        )
    picks = []
    for n in sizes:
        seen = summarize(metric, names, folds[:n])
        picks.append(
            dict(
                blocks=n,
                rows=seen["rows"],
                winner=seen["winner"],
                tied_at_best=seen["tied_at_best"],
                winner_changes=seen["winner_changes"],
                influence=seen["influence"],
            )
        )
    tail = summarize(metric, names, folds[sizes[-1] :])
    best = tail["pooled"][tail["winner"]]
    for pick in picks:
        loss = tail["pooled"][pick["winner"]]
        pick.update(
            later_loss=loss,
            excess=loss - best,
            excess_percent=100 * (loss / best - 1) if best else None,
        )
    return dict(
        scope="Retrospective development replay in supplied block order. The suffix is already exposed.",
        common_tail=dict(
            blocks=tail["blocks"],
            rows=tail["rows"],
            missing=tail["missing"],
            winner=tail["winner"],
            tied_at_best=tail["tied_at_best"],
            pooled=tail["pooled"],
        ),
        picks=picks,
        stable_misses=[
            p["blocks"]
            for p in picks
            if not p["winner_changes"]
            and len(p["tied_at_best"]) == 1
            and p["winner"] not in tail["tied_at_best"]
        ],
    )


def development(report, names, *, pilot_blocks=None):
    if not str(report["scope"]).startswith("Development diagnostics only."):
        raise ValueError("Use a development report only")
    result = summarize(report["metric"], names, report["folds"])
    for name, value in result["pooled"].items():
        if not isclose(value, meter.number(report["pooled"][name]), abs_tol=1e-10):
            raise ValueError("Pooled scores disagree with the panel")
    if pilot_blocks is not None:
        result["pilot_replay"] = pilot_replay(
            report["metric"], names, report["folds"], pilot_blocks
        )
    return dict(**result, source=meter.digest(report))


def risks(study):
    flags = set()
    for rule in study.get("lag_comparison", {}).get("rules", {}).values():
        if rule["reversal_vs_own"] or rule["reversal_vs_common"]:
            flags.add("conflict")
    if study.get("pilot_replay", {}).get("stable_misses"):
        flags.add("shift")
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
