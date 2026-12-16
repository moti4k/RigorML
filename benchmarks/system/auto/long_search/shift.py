"""Fit-only calibration of averaged similarity over small shifts. IID 8x8 digits only."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold


def views(x, shift):
    yield x
    if shift:
        a = x.reshape(-1, 8, 8)
        border = np.pad(a, ((0, 0), (1, 1), (1, 1)))
        for i, j in [(0, 1), (2, 1), (1, 0), (1, 2)]:
            yield ((a + border[:, i : i + 8, j : j + 8]) / 2).reshape(-1, 64)


def similarity(a, b):
    return sum(rbf_kernel(u, v, gamma=0.11) for u in a for v in b) / (len(a) * len(b))


def predict(x, y, query, shift):
    fit = list(views(x, shift))
    kernel = similarity(fit, fit)
    kernel.flat[:: len(y) + 1] += 0.025
    target = np.eye(len(np.unique(y)))[y]

    def coefficients(idx):
        return solve(kernel[np.ix_(idx, idx)], target[idx], assume_a="pos")

    scores = np.zeros_like(target)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=34).split(x, y):
        scores[test] = kernel[np.ix_(test, train)] @ coefficients(train)

    def cost(t):
        return np.mean(logsumexp(scores * t, axis=1) - t * scores[np.arange(len(y)), y])

    inv = minimize_scalar(cost, bounds=(0, 80), method="bounded").x
    raw = similarity(list(views(query, shift)), fit) @ coefficients(np.arange(len(y)))
    return softmax(raw * inv, axis=1)


def run(folder, dest):
    schema = json.loads((folder / "schema.json").read_text())
    fit = pd.read_csv(folder / "fit.csv")
    query = pd.read_csv(folder / "query.csv", dtype={"token": str})
    y = fit.pop(schema["target"]).to_numpy()
    ids = query.pop("token")
    if schema["labels"] != list(range(10)) or schema["split"] != "iid":
        raise ValueError("Expected the digits IID task")
    for shift, name in enumerate(("pixel", "shift")):
        p = predict(fit.to_numpy() / 16, y, query.to_numpy() / 16, shift)
        out = pd.DataFrame(p, columns=schema["columns"][1:])
        out.insert(0, "token", ids)
        out.to_csv(dest / (name + ".csv"), index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    run(a.folder, a.dest)
