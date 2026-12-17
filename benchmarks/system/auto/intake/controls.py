"""Paired negative controls. Numerical results only, no learned configuration."""

import json
import numpy as np
from sklearn.linear_model import Ridge

from ml_system.auto import pair_scan, support


def trial(seed, signal):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(512, 16))
    y = rng.normal(size=len(x)) + signal * x[:, 0] * x[:, 1]
    fit, test = slice(256), slice(256, None)
    report = pair_scan.screen(x[fit], y[fit], iid=True, seed=seed + 1000)
    i, j = report["pair"]
    centered = x - x[fit].mean(axis=0)

    def score(data):
        p = Ridge().fit(data[fit], y[fit]).predict(data[test])
        return np.sqrt(np.mean((p - y[test]) ** 2))

    base = score(x)
    delta = score(np.column_stack((x, centered[:, i] * centered[:, j]))) - base
    keep = report["max_p"] <= 0.05
    return dict(
        naive=report["unadjusted_selected_p"] <= 0.05,
        adjusted=keep,
        found=keep and [i, j] == [0, 1],
        change=delta if keep else 0.0,
    )


def run():
    report = {}
    for signal in [0.0, 0.6]:
        tests = [trial(i, signal) for i in range(7500, 7700)]
        report[str(signal)] = dict(
            n=len(tests),
            **{k: sum(t[k] for t in tests) for k in ("naive", "adjusted", "found")},
            mean_rmse_change=float(np.mean([t["change"] for t in tests]))
        )
    # At x=2 all training groups share the same positive derivative.
    # A new group with a reversed derivative breaks extrapolation.
    x = np.tile([[-1.0], [1.0]], (8, 1))
    models = support.models(x, x[:, 0], np.repeat(np.arange(8), 2), np.array([[2.0]]))
    report["slope"] = {
        name: {k: float(abs(v[0] - target)) for k, v in models.items()}
        for name, target in (("stable", 2.0), ("flipped", -2.0))
    }
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
