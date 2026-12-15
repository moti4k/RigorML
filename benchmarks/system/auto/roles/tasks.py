"""Two synthetic deployment shifts. Hold out whole production lots."""
import hashlib
import json

import numpy as np


def data(task, stage):
    """Fixed first 80 lots to fit, next 32 to check, last 64 to audit."""
    if task not in ("A", "B") or stage not in ("fit", "check", "audit"):
        raise ValueError("Unknown panel")
    s = ("fit", "check", "audit").index(stage)
    rng = np.random.default_rng(68217 + 100 * ord(task) + s)
    g = np.repeat(np.arange((80, 32, 64)[s]), 24)
    n = len(g)
    effect = rng.normal(size=g[-1] + 1)[g]
    if task == "A":
        # Coupled oscillators in a shared moving frame, unseen mounting angles.
        theta = rng.uniform(-np.pi, np.pi, n)
        delta = rng.normal(0, 0.9, n)
        gain = np.exp(rng.normal(0.35 * s, 0.28, n))
        a, b = gain * np.exp(rng.normal(0, 0.15, (2, n)))
        X = np.column_stack((a*np.cos(theta), a*np.sin(theta), b*np.cos(theta+delta),
                             b*np.sin(theta+delta), rng.normal(size=(n, 2))))
        X[:, :4] += rng.normal(0, 0.03, (n, 4))
        y = 1.65*np.sin(delta) - 0.7*np.cos(2*delta) + 0.46*np.log(a/b) + 0.33*X[:, 4]
        y += 0.13*effect + 0.18*rng.normal(size=n)
    else:
        # Sensor changes are informative. A plant-specific bias can be misleading.
        load, wear, speed, heat, noise = rng.normal(size=(5, n))
        load += (0, 0.28, 0.52)[s]
        bias = rng.normal(0, 0.8, n)
        X = np.column_stack((load, speed, bias, heat+bias, wear, noise))
        logit = -1.35 + 1.15*load - 0.58*speed + 0.86*heat + 1.4*wear*(load > 0)
        logit += 0.8*(abs(speed) > 1.5) + 0.48*effect
        y = rng.binomial(1, 1/(1+np.exp(-logit)))
    return X, y, g


def inputs(task, stage):
    X, y, _ = data(task, "fit")
    if stage == "audit":
        x, t, _ = data(task, "check")
        X, y = np.vstack((X, x)), np.concatenate((y, t))
    elif stage != "check":
        raise ValueError("Expected check or audit")
    return X, y, data(task, stage)[0]


def describe():
    profile = {}
    for task in ("A", "B"):
        X, y, _ = data(task, "fit")
        stats = np.column_stack((X, y))
        profile[task] = {
            "mean": stats.mean(0).round(3).tolist(),
            "std": stats.std(0).round(3).tolist(),
            "correlation": np.corrcoef(stats.T).round(3).tolist(),
            "first_rows": stats[:6].round(3).tolist(),
        }
    return profile


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def loss(task, prediction, stage):
    y = data(task, stage)[1]
    pred = np.asarray(prediction)
    if pred.shape != y.shape or pred.dtype.kind not in "iuf" or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    if task == "A":
        if np.max(np.abs(pred)) > 1e50:
            raise ValueError("Unstable predictions")
        return (y-pred)**2
    if np.min(pred) < 0 or np.max(pred) > 1:
        raise ValueError("Invalid probability")
    probability = np.clip(pred, 1e-15, 1-1e-15)
    return -y*np.log(probability)-(1-y)*np.log1p(-probability)


def score(task, prediction, stage):
    mean = float(loss(task, prediction, stage).mean())
    return float(np.sqrt(mean)) if task == "A" else mean
