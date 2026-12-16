"""One vote per task, regardless of the number of folds or the number of rows."""

import numpy as np
from scipy.stats import binomtest


def contrasts(tasks, primary, *, maximize, draws=20000):
    names = sorted(tasks)
    if len(names) < 2:
        raise ValueError("Need at least two tasks")
    rules = sorted(tasks[names[0]])
    if primary not in rules or any(sorted(tasks[k]) != rules for k in names):
        raise ValueError("Incomplete paired comparisons")
    scores = np.array([[tasks[k][r] for r in rules] for k in names], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite score")
    idx = np.random.default_rng(5101).integers(len(names), size=(draws, len(names)))
    out = {}
    for i, rule in enumerate(rules):
        if rule == primary:
            continue
        d = (scores[:, rules.index(primary)] - scores[:, i]) * (1 if maximize else -1)
        wins, losses = int((d > 1e-10).sum()), int((d < -1e-10).sum())
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        out[rule] = dict(
            wins=wins,
            ties=len(names) - wins - losses,
            losses=losses,
            mean=float(d.mean()),
            median=float(np.median(d)),
            interval=np.quantile(d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            worst=names[int(d.argmin())],
            minimum=float(d.min()),
            p=float(p),
        )
    floor = 0
    for j, key in enumerate(sorted(out, key=lambda k: out[k]["p"])):
        floor = max(floor, min(1.0, (len(out) - j) * out[key]["p"]))
        out[key]["holm"] = floor
    return out
