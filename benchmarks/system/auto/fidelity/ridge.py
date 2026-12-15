"""Run with the repository on PYTHONPATH. Uses the same TRAIN files as the fidelity study."""

import json
from pathlib import Path
import sys
import numpy as np
from benchmarks.system.auto.fidelity import fit


def model(x, y, ids, check, penalty):
    X, Y = x[ids], y[ids]
    a, b = X.mean(axis=0), Y.mean(axis=0)
    X, Y = X - a, Y - b
    gram = X.T @ X / len(ids) + np.eye(x.shape[1]) * penalty
    target = X.T @ Y / len(ids)
    coef = np.linalg.solve(gram, target)
    residual = np.max(np.abs(gram @ coef - target))
    loss = np.mean(np.sum(((x[check] - a) @ coef + b - y[check]) ** 2, axis=1))
    assert np.isfinite(loss) and residual < 1e-8
    return dict(loss=float(loss), residual=float(residual))


def fractions(raw, y, full):
    g = np.unique(raw, axis=0, return_inverse=True)[1]
    rng = np.random.default_rng(3000)
    groups = [rng.permutation(np.unique(g[full[y[full] == k]])) for k in np.unique(y)]
    return [
        full[
            np.isin(
                g[full],
                np.concatenate([a[: max(1, round(len(a) * frac))] for a in groups]),
            )
        ]
        for frac in (0.25, 0.5)
    ]


def study(raw, name):
    x0, y0 = fit.read(raw, name, "TRAIN")
    _, y = np.unique(y0, return_inverse=True)
    s = fit.split(x0, y)
    quarter, half = fractions(x0, y, s["full"])
    assert np.array_equal(quarter, s["quarter"]) and set(quarter) <= set(half) <= set(
        s["full"]
    )
    s["half"] = half
    x = fit.features(x0).numpy().astype("float64")
    y = np.eye(y.max() + 1)[y]
    scores = {}
    for feature, z in (("level", x), ("diff", np.diff(x, axis=1))):
        for penalty in (0.0001, 0.01, 0.1, 1):
            scores[f"{feature}-{penalty}"] = {
                part: model(z, y, s[part], s["check"], penalty)
                for part in ("quarter", "half", "full")
            }

    def rank(part):
        return sorted(scores, key=lambda k: (scores[k][part]["loss"], k))

    full = rank("full")[0]
    gaps = {}
    for part in ("quarter", "half"):
        short = rank(part)
        loss = min(scores[k]["full"]["loss"] for k in short[:2])
        gaps[part] = dict(
            rank=short.index(full) + 1, regret=loss / scores[full]["full"]["loss"] - 1
        )
    fixed = scores["level-0.1"]
    return dict(
        family=name,
        split={k: len(v) for k, v in s.items()},
        scores=scores,
        full=full,
        gaps=gaps,
        improves_both_times=fixed["quarter"]["loss"]
        > fixed["half"]["loss"]
        > fixed["full"]["loss"],
    )


if __name__ == "__main__":
    fit.torch.set_num_threads(1)
    print(
        json.dumps(
            [study(Path(sys.argv[1]), n) for n in fit.FILES], indent=2, allow_nan=False
        )
    )
