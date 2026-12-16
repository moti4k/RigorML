"""One-parameter calibration for binary log odds with an observed training base rate."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit


def intercept(oof_logits, fit_targets):
    """Fit on representative training rows only. Never supply held outcomes.

    A constant changes the mean without fixing a distorted ordering or slope.
    Check separately on untouched rows, including rare decision regions.
    """
    z = np.asarray(oof_logits, dtype=float)
    y = np.asarray(fit_targets, dtype=float)
    if (
        z.ndim != 1
        or z.shape != y.shape
        or not len(z)
        or not np.isfinite(z).all()
        or set(np.unique(y)) != {0.0, 1.0}
    ):
        raise ValueError("Need aligned finite 1D scores and both binary labels")
    rate = float(y.mean())
    center = logit(rate)
    return brentq(
        lambda b: expit(z + b).mean() - rate, center - z.max() - 1, center - z.min() + 1
    )
