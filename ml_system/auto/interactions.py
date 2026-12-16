"""One-step sequential error hypotheses. The model sees only past feedback.

Each experiment tests whether a signed correction needs a state-dependent
coefficient. The agent can supply a precomputed direction or state of its own.
"""

from itertools import product
import numpy as np


DIRECTIONS = {
    "feedback": ("Control", "A recent signed miss persists."),
    "memory": (
        "Neuroscience",
        "Fast error memory moves away from slow memory before a change.",
    ),
    "season": ("Signal processing", "An error repeats at the same phase."),
    "replicator": ("Evolution", "Cumulative relative fitness shifts the forecast."),
    "regret": ("Game theory", "Avoid experts with large worst-case regret."),
    "diffusion": (
        "Graphs",
        "Reliability transfers to neighbors with similar error histories.",
    ),
}
STATES = {
    "spread": (
        "Physics",
        "Expert dispersion is invariant to translation and reflection.",
    ),
    "entropy": (
        "Thermodynamics",
        "A dispersed distribution of expert weights changes trust.",
    ),
    "novelty": ("Immune recognition", "An unfamiliar forecast pattern changes trust."),
    "diversity": ("Ecology", "Different experts win in changing niches."),
    "common": ("Econometrics", "Shared error power reveals a missing common shock."),
}
PAIRS = sorted(product(DIRECTIONS, STATES))


def _softmax(x):
    v = np.exp(x - x.max(axis=1, keepdims=True))
    return v / v.sum(axis=1, keepdims=True)


def _windows(x, p):
    # For query t the window ends at t-1. Retain the clock even on missing rows.
    return np.lib.stride_tricks.sliding_window_view(x[:-1], p, axis=0).swapaxes(1, 2)


def _array(x, shape, missing=False):
    a = np.asarray(x, dtype=float)
    if (
        a.shape != shape
        or np.any(np.abs(a) > 1e24)
        or (not missing and np.isnan(a).any())
    ):
        raise ValueError("Check shape and scale. Only feedback may contain NaN.")
    return a


def signals(forecasts, outcomes, period, *, directions=None, states=None):
    """Return one row per decision after warmup. Extra signals must be known at that decision."""
    f = np.asarray(forecasts, dtype=float)
    if f.ndim != 2 or f.shape[1] < 2:
        raise ValueError("Supply at least two forecast columns")
    n, k = f.shape
    if type(period) is not int or not 2 <= period < n:
        raise ValueError("Need a full period of earlier forecasts")
    _array(f, (n, k))
    y = _array(outcomes, (n,), missing=True)
    centered = f - f.mean(axis=1, keepdims=True)
    z = centered[period:]
    h = _windows(np.where(np.isnan(y[:, None]), 0.0, y[:, None] - f), period)
    mask = _windows(np.isfinite(y[:, None]), period)
    used = mask.sum(axis=1).clip(min=1)
    power = (h * h).mean(axis=2).sum(axis=1, keepdims=True)
    scale = np.sqrt(power / used).clip(min=1e-12)
    loss = np.square(h / scale[:, None])
    fitness = _softmax(-loss.sum(axis=1) / used)
    regret = _softmax(-(loss - loss.min(axis=2, keepdims=True)).max(axis=1))
    # A heat kernel on expert trajectories. No n-by-n matrix over the series.
    gram = np.einsum("ntk,ntl->nkl", h, h) / (used * scale**2)[:, :, None]
    diag = gram.diagonal(axis1=1, axis2=2)
    adj = np.exp(-(diag[:, :, None] + diag[:, None, :] - 2 * gram).clip(min=0))
    smooth = (adj @ fitness[:, :, None]).squeeze(2) / adj.sum(axis=2)
    smooth /= smooth.sum(axis=1, keepdims=True)
    best = loss == loss.min(axis=2, keepdims=True)
    share = (mask * best / best.sum(axis=2, keepdims=True)).sum(axis=1) / used
    prev = h.mean(axis=2)
    slow = prev.sum(axis=1) / used[:, 0]
    dist = np.square(_windows(centered, period) - z[:, None]).mean(axis=2)
    d = dict(
        feedback=prev[:, -1],
        memory=prev[:, -1] - slow,
        season=prev[:, 0],
        replicator=(fitness * z).sum(axis=1),
        regret=(regret * z).sum(axis=1),
        diffusion=(smooth * z).sum(axis=1),
    )
    s = dict(
        spread=np.sqrt(np.square(z).mean(axis=1)),
        entropy=-(fitness * np.log(fitness.clip(min=1e-300))).sum(axis=1) / np.log(k),
        novelty=np.sqrt(dist.min(axis=1)),
        diversity=(1 - np.square(share).sum(axis=1)) * mask.any(axis=1)[:, 0],
        common=np.square(prev).sum(axis=1) / power[:, 0].clip(min=1e-24),
    )
    for table, custom in [(d, directions), (s, states)]:
        for name, a in (custom or {}).items():
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or name in d
                or name in s
            ):
                raise ValueError("Use distinct signal names")
            table[name] = _array(a, (n,))[period:]
    return dict(mean=f[period:].mean(axis=1), centered=z, directions=d, states=s)


def _design(x, fit):
    center = x[fit].mean(axis=0)
    width = x[fit].std(axis=0)
    width[width < 1e-12] = 1.0
    return ((x - center) / width).clip(-5, 5)


def _ridge(x, y, fit):
    a = x[fit]
    b = y[fit]
    w = np.linalg.solve(a.T @ a + 0.05 * len(a) * np.eye(a.shape[1]), a.T @ b)
    return x @ w


def panel(data, outcomes, fit_end, pair):
    """Fit on the prefix only. All positions are relative to the first post-warmup row."""
    mean = data["mean"]
    y = _array(outcomes, mean.shape, missing=True)
    if type(fit_end) is not int or not 0 < fit_end < len(y):
        raise ValueError("Leave a later window for assessment")
    fit = np.flatnonzero(np.isfinite(y[:fit_end]))
    if len(fit) < 24:
        raise ValueError("Need 24 observed fit errors after warmup")
    a, b = pair
    x = _design(
        np.column_stack((data["centered"], data["directions"][a], data["states"][b])),
        fit,
    )
    intercept = np.ones(len(y))
    ctrl = np.column_stack((intercept, x[:, :-2]))
    r = y - mean
    mse = np.mean(r[fit] ** 2)
    if mse <= 0:
        raise ValueError("No fit errors to improve")
    arms = {"mean": mean}
    for j, v in enumerate(data["centered"].T):
        arms[f"expert{j}"] = mean + v
    for name, design in (
        ("stack", ctrl),
        ("direction", np.column_stack((ctrl, x[:, -2]))),
        ("state", np.column_stack((ctrl, x[:, -1]))),
        ("add", np.column_stack((intercept, x))),
    ):
        arms[name] = mean + _ridge(design, r, fit)
    # Estimate only the new degree of freedom. Keep both main effects frozen.
    design = np.column_stack((intercept, x))
    g = x[:, -1] * x[:, -2]
    coef = np.linalg.lstsq(design[fit], g[fit], rcond=1e-8)[0]
    u = g - design @ coef
    width = np.sqrt(np.mean(u[fit] ** 2))
    u = (u / width).clip(-5, 5) if width > 1e-8 else np.zeros(len(u))
    beta = u[fit] @ (y[fit] - arms["add"][fit]) / (u[fit] @ u[fit] + 0.05 * len(fit))
    shift = beta * u
    arms.update(joint=arms["add"] + shift, reverse=arms["add"] - shift)
    return dict(
        arms=arms,
        beta=float(beta),
        cutoff=float(np.quantile(abs(shift[fit]), 0.75)),
        fit_mse=float(mse),
        pair=list(pair),
    )


def loss(run, target, span):
    y = np.asarray(target)[span]
    keep = np.isfinite(y)
    if not keep.any():
        raise ValueError("No observed outcomes")
    return {
        k: float(np.mean((v[span][keep] - y[keep]) ** 2))
        for k, v in run["arms"].items()
    }


def choose_simple(scores):
    names = [k for k in scores if k in ("mean", "stack") or k.startswith("expert")]
    return min(names, key=lambda k: (scores[k], k))


def search(data, target, end, stop, pairs=None):
    """Screen a full Cartesian product or explicit alternatives on the next window."""
    if not end < stop <= len(target):
        raise ValueError("Require disjoint discovery and selection windows")
    report = {}
    if pairs is None:
        pairs = sorted(product(data["directions"], data["states"]))
    for pair in pairs:
        run = panel(data, target, end, pair)
        scores = loss(run, target, slice(end, stop))
        report[tuple(pair)] = (scores["add"] - scores["joint"]) / run["fit_mse"]
    return report


def diagnose(run, target, span):
    """Exact change of squared loss. Do not mix rows with missing feedback into the denominator."""
    scores = loss(run, target, span)
    y = np.asarray(target)[span]
    ok = np.isfinite(y)
    add = run["arms"]["add"][span][ok]
    step = run["arms"]["joint"][span][ok] - add
    error = y[ok] - add
    gain = step * (2 * error - step)
    large = abs(step) > run["cutoff"]
    kinds = np.select(
        [step == 0, step * error <= 0, gain < 0, gain == 0],
        ["inactive", "wrong", "overshoot", "tie"],
        "helped",
    )

    def group(sel):
        return dict(
            n=int(sel.sum()),
            gain_sum=float(gain[sel].sum()),
            by_error={
                k: int(np.sum(sel & (kinds == k)))
                for k in ("inactive", "wrong", "overshoot", "tie", "helped")
            },
        )

    return dict(
        mse=scores,
        large=group(large),
        rest=group(~large),
        missing=int((~ok).sum()),
        beta=run["beta"],
        cutoff=run["cutoff"],
        fit_mse=run["fit_mse"],
        pair=run["pair"],
    )
