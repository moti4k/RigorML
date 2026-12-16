"""Fixed synthetic positive and negative checks. No external data or orders."""

import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from ml_system.auto import time_signals as signals, timecheck


def evaluate(seed):
    rng = np.random.default_rng(seed)
    n = 8192
    t = np.arange(n)
    x, e, z = rng.normal(size=(3, n))
    delayed = np.r_[np.zeros(6), x[:-6]]
    future = delayed + 0.2 * e
    cases = {
        "signal": (x, future),
        "reverse": (future, x),
        "magnitude": (x, delayed**2 + 0.2 * e),
        "independent": (x, e),
        "persistent": (lfilter([1], [1, -0.91], x), lfilter([1], [1, -0.87], e)),
    }
    out = {}
    for name, pair in cases.items():
        r = timecheck.analyze(t, *pair, horizon=6, period=24, seed=seed)
        lags = r["diagnostics"]["lags"]
        out[name] = dict(
            lag=lags["direction"],
            amplitude=lags["magnitude"],
            change=lags["change"]["p_holm"],
            supported=[k for k, v in r["contrasts"].items() if v["within_series"]],
            overrun=r["overrun"],
        )
    q = 2048
    cut = q * 3 // 4
    switch = future[:q].copy()
    switch[cut:] *= -1
    out["change"] = signals.lag_shapes(x[:q], switch, seed, 24)["change"]
    angle = 2 * np.pi * t[:q] / 24.0
    shift = np.where(t[:q] < q // 2, 0.0, np.pi / 2)
    out["phase"] = signals.phase(
        np.cos(angle) + 0.05 * x[:q], np.cos(angle - shift) + 0.05 * e[:q], 24
    )
    walk = np.cumsum(x[:q])
    out["equilibrium"] = {}
    for k, target in {
        "shared": 2 * walk + e[:q],
        "independent": np.cumsum(e[:q]),
        "broken": np.where(t[:q] < q // 2, 2.0, -1.0) * walk + z[:q],
    }.items():
        result = signals.equilibrium(walk, target)
        out["equilibrium"][k] = dict(
            status=result["status"], found=result.get("replicated", False)
        )
    return out


if __name__ == "__main__":
    with threadpool_limits(limits=1), Path(sys.argv[1]).open("x") as f:
        for seed in range(1500, 1520):
            print(
                json.dumps(dict(seed=seed, results=evaluate(seed)), allow_nan=False),
                file=f,
                flush=True,
            )
