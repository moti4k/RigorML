"""Paired, descriptive diagnostics on two chronological prefixes. Never a causal test."""

import warnings
import numpy as np
from scipy.signal import csd, welch
from scipy.stats import rankdata

from ..deep_eda.checks import holm


def standardized(a):
    s = np.std(a)
    return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a, dtype=float)


def phase(x, y, period):
    """Lock a source peak on the first half, inspect the complex cross-spectrum later."""
    size = min(4 * period, len(x) // 6, 1024)
    if size < 16:
        return {"status": "insufficient"}
    parts = []
    for a, b in zip(np.array_split(x, 2), np.array_split(y, 2)):
        opts = dict(nperseg=size, noverlap=size // 2, detrend="linear")
        f, xx = welch(standardized(a), **opts)
        _, yy = welch(standardized(b), **opts)
        _, xy = csd(standardized(a), standardized(b), **opts)
        if not parts:
            # Exclude DC, the near-trend bin and Nyquist (undefined lag sign).
            k = int(np.argmax(xx[2 : len(f) - 1])) + 2
        if min(xx[k], yy[k]) < 1e-12:
            return {"status": "degenerate"}
        parts.append(
            dict(
                power=float(xx[k] / xx.sum()),
                coherence=float(min(1.0, abs(xy[k]) ** 2 / (xx[k] * yy[k]))),
                radians=float(np.angle(xy[k])),
            )
        )
    delta = parts[1]["radians"] - parts[0]["radians"]
    return dict(
        status="descriptive",
        period=float(1 / f[k]),
        windows=parts,
        drift_radians=float(abs(np.angle(np.exp(1j * delta)))),
        convention="conj(X) Y. Lag modulo one cycle. Ignore phase at weak coherence.",
    )


def change(a, b, k, width, seed):
    """Scan all interior splits of directional association on fixed-size blocks."""
    z = a[:-k] * b[k:] - b[:-k] * a[k:]
    n = len(z) // width
    if n < 12:
        return dict(width=width, blocks=n, p=None)
    totals = z[: n * width].reshape(n, width).mean(axis=1)
    cuts = np.arange(max(3, n // 5), n - max(3, n // 5) + 1)
    scale = np.sqrt(cuts * (n - cuts) / n)

    def statistic(values):
        return np.abs(np.cumsum(values - values.mean())[cuts - 1]) / scale

    observed = statistic(totals)
    j = observed.argmax()
    cut = int(cuts[j])
    rng = np.random.default_rng(seed)
    hits = sum(
        statistic(rng.permutation(totals)).max() >= observed[j] - 1e-12
        for _ in range(999)
    )
    return dict(
        width=width,
        blocks=n,
        p=float((hits + 1) / 1000),
        later_offset=cut * width + k,
        before=float(totals[:cut].mean()),
        after=float(totals[cut:].mean()),
    )


def lag_shapes(x, y, seed, period):
    """Compare forward and reverse association, including symmetric amplitude effects."""

    def curves(z):
        u, v, w = z

        def lag(a, b):
            return np.array([a[:-j] @ b[j:] / (len(a) - j) for j in range(1, 13)])

        return np.array([lag(u, w) - lag(w, u), lag(v, w)])

    def channels(a, b):
        u = standardized(rankdata(a))
        return u, standardized(abs(u)), standardized(rankdata(b))

    early, late = [
        channels(a, b) for a, b in zip(np.array_split(x, 2), np.array_split(y, 2))
    ]
    c = curves(early)
    ix = (np.arange(2), np.argmax(abs(c), axis=1))
    first, second = c[ix], curves(late)[ix]
    rng = np.random.default_rng(seed)
    shifts = rng.choice(
        np.arange(1, len(late[0])), min(399, len(late[0]) - 1), replace=False
    )
    hits = np.zeros(2, dtype=int)
    for offset in shifts:
        null = curves((np.roll(late[0], offset), np.roll(late[1], offset), late[2]))
        hits += abs(null[ix]) >= abs(second) - 1e-12
    scans = [
        change(late[0], late[2], int(ix[1][0]) + 1, width, seed)
        for width in (period, 2 * period)
    ]
    p = [scan["p"] for scan in scans]
    adjusted = holm(
        ((hits + 1) / (len(shifts) + 1)).tolist() + [None if None in p else max(p)]
    )
    result = {
        name: dict(
            lag=int(ix[1][i]) + 1,
            early=float(first[i]),
            late=float(second[i]),
            consistent=bool(first[i] * second[i] > 0),
            p_holm=adjusted[i],
        )
        for i, name in enumerate(("direction", "magnitude"))
    }

    result["change"] = dict(
        p_holm=adjusted[2],
        scans=scans,
        note="Offsets start at the later half. Permutation assumes exchangeable blocks.",
    )
    return result


def equilibrium(x, y):
    """Optional two-window Engle-Granger check for a user-declared I(1) pair."""
    try:
        from statsmodels.tsa.stattools import adfuller, coint
    except ImportError as e:
        raise ValueError("Install ml_system/auto/time-requirements.txt for --i1") from e
    windows = []
    for a, b in zip(np.array_split(x, 2), np.array_split(y, 2)):
        if min(np.std(z) for z in (a, b, np.diff(a), np.diff(b))) < 1e-10:
            return {"status": "degenerate"}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                opts = dict(maxlag=4, autolag=None)
                level = [float(adfuller(z, **opts)[1]) for z in (a, b)]
                diff = [float(adfuller(np.diff(z), **opts)[1]) for z in (a, b)]
                p = float(coint(b, a, trend="c", **opts)[1])
            except (Warning, ValueError, np.linalg.LinAlgError):
                return {"status": "degenerate"}
        if not np.isfinite(level + diff + [p]).all():
            return {"status": "degenerate"}
        if not windows:
            slope, intercept = np.polyfit(a, b, 1)
        residual = b - intercept - slope * a
        windows.append(
            dict(
                level_adf=level,
                difference_adf=diff,
                p=p,
                fixed_spread_rms=float(np.sqrt(np.mean(residual**2))),
            )
        )
    adjusted = holm([w["p"] for w in windows])
    for w, q in zip(windows, adjusted):
        w["p_holm"] = q
    eligible = all(
        min(w["level_adf"]) > 0.05 and max(w["difference_adf"]) < 0.05 for w in windows
    )
    stable = windows[1]["fixed_spread_rms"] <= 2 * windows[0]["fixed_spread_rms"]
    return dict(
        status="screened" if eligible else "check I(1) assumption",
        windows=windows,
        slope=float(slope),
        intercept=float(intercept),
        replicated=bool(eligible and stable and max(adjusted) <= 0.05),
        note="Fixed four lags and intercept. ADF non-rejection cannot establish I(1). The spread guard is descriptive.",
    )


def diagnostics(x, y, period, seed, i1):
    if any(np.std(part) < 1e-12 for z in (x, y) for part in np.array_split(z, 2)):
        return dict(status="constant half")
    return dict(
        status="exploratory",
        phase=phase(x, y, period),
        lags=lag_shapes(x, y, seed, period),
        equilibrium=equilibrium(x, y) if i1 else {"status": "I(1) not asserted"},
        note="Rank circular shifts assume shift invariance. Holm within two lag tests and one change scan. Phase is descriptive. No causal inference.",
    )
