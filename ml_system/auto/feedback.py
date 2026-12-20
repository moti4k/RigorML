"""Retrospective selection with delayed feedback on ordered development blocks."""

from collections import Counter
from fractions import Fraction

from . import meter


def _clock(card, folds):
    if not card.get("time") or card.get("groups") or card.get("folds", 4) != len(folds):
        raise ValueError(
            "Provide a complete ordered development study, never grouped CV"
        )
    if card.get("task") == "series":
        period = meter.number(card["period"], count=True, minimum=1)
        horizon = period if card.get("horizon") is None else card["horizon"]
        stride = period if card.get("stride") is None else card["stride"]
        meter.number(horizon, count=True, minimum=1)
        meter.number(stride, count=True, minimum=horizon)
        if horizon > period:
            raise ValueError("Horizon exceeds the declared period")
        delay = meter.number(card.get("delay", 0), count=True)
        start = meter.number(folds[0]["origin"], count=True)
        for i, row in enumerate(folds):
            origin = start + stride * i
            if (
                row["origin"] != origin
                or row["available_before"] != origin - delay
                or row["rows"] + meter.number(row["missing"], count=True) != horizon
            ):
                raise ValueError(
                    "Inconsistent period, target coverage or availability clock"
                )
        # A previous block is fully available iff its exclusive end is at most
        # origin - delay. Rounding is conservative for partially known targets.
        return (horizon + delay - 1) // stride
    if card.get("task") not in ("classification", "regression"):
        raise ValueError("Unsupported ordered task")
    end = meter.number(folds[0]["train"], count=True, minimum=1)
    for row in folds:
        if row["train"] != end:
            raise ValueError("Expected contiguous, expanding tabular splits")
        end += row["rows"]
    return 0


def _prefix(folds, names, power):
    sums = [[Fraction(0)] * len(names)]
    for row in folds:
        n = meter.number(row["rows"], count=True, minimum=1)
        sums.append(
            [
                total + n * Fraction(str(meter.number(row["scores"][name]))) ** power
                for total, name in zip(sums[-1], names, strict=True)
            ]
        )
    return sums


def _best(sums, left, right, omit=None):
    a, b = omit or (0, 0)
    return min(
        range(len(sums[0])),
        key=lambda j: sums[right][j] - sums[left][j] - (sums[b][j] - sums[a][j]),
    )


def _score(loss, n, power):
    return float(loss / n) ** (1 / power)


def _effect(values, base, counts, power):
    n = sum(counts)
    total, control = sum(values), sum(base)
    delta = [v - c for v, c in zip(values, base, strict=True)]
    omitted = [
        _score(total - v, n - k, power) - _score(control - c, n - k, power)
        for v, c, k in zip(values, base, counts, strict=True)
    ]
    score = _score(total, n, power)
    return dict(
        score=score,
        change=score - _score(control, n, power),
        wins=sum(d < 0 for d in delta),
        ties=delta.count(0),
        losses=sum(d > 0 for d in delta),
        omitted_change=[min(omitted), max(omitted)],
    )


def replay(report, names, pilot, lags, *, detail=False):
    """Lag changes when a completed score can inform selection, never base fits."""
    folds = report["folds"]
    if (
        not str(report["scope"]).startswith("Development diagnostics only.")
        or report["metric"] not in ("rmse", "log_loss")
        or len(names) < 2
        or len(set(names)) != len(names)
        or type(pilot) is not int
        or pilot < 2
        or pilot > len(folds) - 2
        or not lags
        or any(type(k) is not int or k < 0 for k in lags)
        or len(set(lags)) != len(lags)
    ):
        raise ValueError(
            "Use distinct methods and delays, a pilot and two later development blocks"
        )
    delay = _clock(report["card"], folds)
    if max(lags) + delay >= pilot:
        raise ValueError("Pilot too short for the longest feedback delay")
    power = 2 if report["metric"] == "rmse" else 1
    sums = _prefix(folds, names, power)
    counts = [f["rows"] for f in folds[pilot:]]
    arms = []
    for lag in lags:
        wait = delay + lag
        end = pilot - wait
        first = _best(sums, 0, end)
        pairs = (
            Counter(names[_best(sums, 0, end, (i, i + 2))] for i in range(end - 1))
            if end > 2
            else None
        )
        routes = {"fixed": [], "expanding": [], "rolling": []}
        for i in range(pilot, len(folds)):
            known = i - wait
            routes["fixed"].append(first)
            routes["expanding"].append(_best(sums, 0, known))
            routes["rolling"].append(_best(sums, max(0, known - pilot), known))
        # Evaluation happens after all decisions and cannot alter the chosen method.
        losses = {
            rule: [sums[i + 1][j] - sums[i][j] for i, j in enumerate(picks, pilot)]
            for rule, picks in routes.items()
        }
        scores = {}
        for rule, picks in routes.items():
            item = _effect(losses[rule], losses["fixed"], counts, power)
            item["switches"] = sum(a != b for a, b in zip(picks, picks[1:]))
            if detail:
                item["choices"] = [names[j] for j in picks]
            scores[rule] = item
        arms.append(
            dict(
                extra_lag=lag,
                initially_resolved=end,
                initial=names[first],
                wins_after_adjacent_pair_removal=dict(pairs) if pairs else None,
                rules=scores,
            )
        )
    best = _best(sums, pilot, len(folds))
    return dict(
        scope="Development only. Lags affect score feedback to the selector alone. Omission holds the decision path fixed.",
        pilot=pilot,
        base_lag=delay,
        blocks=len(counts),
        rows=sum(counts),
        missing=sum(f.get("missing", 0) for f in folds[pilot:]),
        hindsight=dict(
            method=names[best],
            score=_score(sums[-1][best] - sums[pilot][best], sum(counts), power),
        ),
        scenarios=arms,
    )


def compare_lags(result):
    """Distinguish a policy change from a change of reference on a common suffix."""
    scenarios = result["scenarios"]
    # The longest delay gives a subset of the pilot available under every lag.
    # This common comparator is chosen before observing any later scores.
    shared = max(scenarios, key=lambda a: a["extra_lag"])
    reference = shared["rules"]["fixed"]["score"]
    controls = {a["initial"] for a in scenarios}

    def reverses(deltas):
        return min(deltas) < 0 < max(deltas)

    rules = {}
    for rule in ("expanding", "rolling"):
        own = [a["rules"][rule]["change"] for a in scenarios]
        common = [a["rules"][rule]["score"] - reference for a in scenarios]
        rules[rule] = dict(
            change_vs_common=common,
            reversal_vs_own=reverses(own),
            reversal_vs_common=reverses(common),
        )
    return dict(
        extra_lags=[a["extra_lag"] for a in scenarios],
        different_controls=len(controls) > 1,
        common_initial=shared["initial"],
        common_score=reference,
        rules=rules,
    )
