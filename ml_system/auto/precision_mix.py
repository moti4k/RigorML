"""Fit a causal two-forecast mixture for a nonnegative variance proxy."""

from math import fsum, log


def _check(x, minimum=0):
    if type(x) not in (int, float) or not minimum <= x <= 1e100:
        raise ValueError(
            "Check scales. Outcomes must be nonnegative and forecasts strictly positive."
        )


def loss(actual, prediction):
    """QLIKE up to a target-only term. Zero targets are allowed."""
    _check(actual)
    _check(prediction, 1e-100)
    return log(prediction) + actual / prediction


def blend(a, b, weight):
    _check(a, 1e-100)
    _check(b, 1e-100)
    _check(weight)
    if weight > 1:
        raise ValueError("A mixture weight must lie in [0, 1]")
    if weight in (0, 1):
        return a if weight == 0 else b
    return 1 / ((1 - weight) / a + weight / b)


def precision_weight(history, cutoff, *, window=72, penalty=3.0):
    """Fit on the last eligible forecast origins, in order of issue.

    Each row is (issued, end, received, actual, a, b). Timestamps are integers
    in one common unit. Labels at the decision boundary are still unavailable.
    Unresolved forecasts can be omitted. Never insert revised values in place
    of what was received at that time.
    """
    if type(window) is not int or window <= 0 or type(cutoff) is not int:
        raise ValueError("Use a positive integer window and integer cutoff")
    _check(penalty, 1e-100)
    pairs = []
    seen = set()
    for issued, end, received, y, a, b in history:
        if (
            not all(type(t) is int for t in (issued, end, received))
            or not issued < end <= received
        ):
            raise ValueError("Invalid issue, outcome or receipt times")
        if received >= cutoff:
            continue
        if issued in seen:
            raise ValueError("Repeated issue time")
        seen.add(issued)
        _check(y)
        _check(a, 1e-100)
        _check(b, 1e-100)
        pairs.append((issued, y, a, b))
    pairs = sorted(pairs)[-window:]
    if not pairs or all(a == b for _, _, a, b in pairs):
        return 0.5

    # In precision space p=1/v the loss y*p-log(p) is convex. The derivative
    # increases strictly after adding the penalty on departure from equal weight.
    def slope(w):
        return 2 * penalty * (w - 0.5) + fsum(
            (y - blend(a, b, w)) * (1 / b - 1 / a) for _, y, a, b in pairs
        )

    if slope(0) >= 0:
        return 0.0
    if slope(1) <= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
