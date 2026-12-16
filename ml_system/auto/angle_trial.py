"""Optional additional path for the origin-based selector. No changes to the frozen solver."""

import json
from pathlib import Path
from time import monotonic, process_time
import numpy as np
from threadpoolctl import threadpool_limits

from . import panel_forecast as panel, seal

ARMS = ("base", "lag", "fixed_gain", "no_season", "no_delay")


def factors(x, m):
    """Estimate multiplicative phase indices if there is evidence of repetition."""
    out = np.ones(len(x))
    if m < 2 or len(x) < 2 * m or x.min() <= 0:
        return out
    z = x - x.mean()
    total = z @ z
    if total <= 0:
        return out
    corrs = np.array([z[i:] @ z[:-i] / total for i in range(1, m + 1)])
    cutoff = 1.6448536269514722 * np.sqrt((1 + 2 * (corrs[:-1] @ corrs[:-1])) / len(x))
    if abs(corrs[-1]) <= cutoff:
        return out
    kernel = np.full(2 * (m // 2) + 1, 1.0 / m)
    if m % 2 == 0:
        kernel[[0, -1]] *= 0.5
    middle = np.arange(m // 2, len(x) - m // 2)
    ratios = x[middle] / np.convolve(x, kernel, mode="valid")
    coef = np.bincount(middle % m, weights=ratios) / np.bincount(middle % m)
    coef /= coef.mean()
    if not np.isfinite(coef).all() or coef.min() < 1e-4:
        return out
    return coef[np.arange(len(x)) % m]


def path(x, m, h, arm):
    if arm not in ARMS[1:]:
        raise ValueError("Unknown path")
    f = factors(x, m) if arm != "no_season" else np.ones(len(x))
    y = x / f
    gains = (
        np.array([0.55])
        if arm == "fixed_gain"
        else np.arange(1, 21, dtype=float) / 20.0
    )
    level = np.full_like(gains, y[0])
    loss = np.zeros_like(gains)
    for target in y[1:]:
        error = target - level
        loss += error**2
        level += gains * error
    i = int(loss.argmin())
    a = gains[i]
    clock = np.arange(len(y), dtype=float)
    clock -= clock.mean()
    slope = float(clock @ y / (clock @ clock))
    delay = (1 - (1 - a) ** len(y)) / a - 1 if arm != "no_delay" else 0
    return np.maximum(
        0,
        (level[i] + 0.5 * slope * (np.arange(1, h + 1) + delay)) * np.resize(f[-m:], h),
    )


def propose(rows, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    extra = {} if arm == "base" else {"extra": lambda x, m, h: path(x, m, h, arm)}
    return panel.solve(rows, extra)


def run(source, dest, expected, arm):
    cpu, wall = process_time(), monotonic()
    records = seal.load(source, expected)
    code = dict(selector=seal.sha(panel.__file__), candidate=seal.sha(__file__))
    with threadpool_limits(limits=1):
        output = propose(records, arm)
    if expected != seal.sha(source) or code != dict(
        selector=seal.sha(panel.__file__), candidate=seal.sha(__file__)
    ):
        raise ValueError("Changed inputs")
    receipt = seal.save(dest, dict(arm=arm, history=expected, code=code, **output))
    return dict(receipt=receipt, cpu=process_time() - cpu, elapsed=monotonic() - wall)


def bind(cmds):
    p = cmds.add_parser(
        "panel-trial", help="Compare an optional seasonal forecast on rolling origins"
    )
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expect", required=True)
    p.add_argument("--arm", choices=ARMS, required=True)


def main(a):
    print(json.dumps(run(a.history, a.output, a.expect, a.arm), indent=2))
