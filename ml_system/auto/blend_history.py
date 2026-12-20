"""Online two-forecast least squares and paired ablations on completed periods."""

from math import fsum, isfinite


def _clip(value):
    return min(1.0, max(0.0, value))


def weights(history, cutoff):
    """Return weights on forecast B. Each record is (end, dot(B-A, y-A), ||B-A||²).

    The end is exclusive and all observations before cutoff are resolved. An
    unresolved record contributes nothing, including to the shrinkage strength.
    """
    eligible = [(n, d) for end, n, d in history if end <= cutoff]
    if any(
        not isfinite(n) or not isfinite(d) or d < 0 or (d == 0 and n != 0)
        for n, d in eligible
    ):
        raise ValueError("Invalid disagreement or projection")
    active = [(n, d) for n, d in eligible if d > 0]
    raw = [n / d for n, d in active]
    if not all(map(isfinite, raw)):
        raise ValueError("Rescale the forecasts before estimating weights")
    bounded = [_clip(v) for v in raw]
    # One neutral pseudo-period of mass equal to the mean period. For the
    # original pooled control keep the original count, even for zero gaps.
    den = fsum(d for _, d in active)
    prior = den / len(eligible) if den else 1.0
    return {
        "pooled": _clip((fsum(n for n, _ in active) + prior / 2) / (den + prior)),
        "pooled_clip": (
            fsum(w * d for w, (_, d) in zip(bounded, active, strict=True)) + prior / 2
        )
        / (den + prior),
        "equal": _clip((fsum(raw) + 0.5) / (len(active) + 1)),
        "equal_clip": (fsum(bounded) + 0.5) / (len(active) + 1),
    }
