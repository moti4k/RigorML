"""Offline identification diagnostic for authorized, complete action panels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .diagnose import paired
from .task import Task

META = ("session", "decision", "available", "observed", "action", "state")
LABELS = np.array([-1, 0, 1])


def evaluate(df, base, extra, *, complete=False, seed=42):
    """Test held action probabilities against a state baseline and a within-state permutation."""
    if not complete:
        raise ValueError("Requires a complete opportunity log including inactive decisions. Fills alone cannot identify it.")
    cols = list(base) + list(extra)
    if not base or not extra or len(cols) != len(set(cols)) or set(cols) & set(META):
        raise ValueError("Declare disjoint baseline and additional features, excluding metadata and outcomes")
    if set([*cols, *META]) - set(df) or df[[*cols, *META]].isna().any().any():
        raise ValueError("Missing state, timestamps, predictors or observed actions")
    data = df.reset_index(drop=True)
    t, a, end = data[["decision", "available", "observed"]].to_numpy(dtype=float).T
    if (not np.isfinite([t, a, end]).all() or (a > t).any() or (t > end).any() or (np.diff(t) <= 0).any()):
        raise ValueError("Provide unique increasing decision times with available <= decision <= observed")
    sessions = data["session"].to_numpy()
    keys = pd.unique(sessions)
    if len(keys) < 32 or 1 + np.count_nonzero(sessions[1:] != sessions[:-1]) != len(keys):
        raise ValueError("Use at least 32 complete consecutive session blocks")
    held = np.isin(sessions, keys[-(len(keys)//4):])
    cut = t[held][0]
    fit = ~held & (end < cut)
    y = data["action"].to_numpy()
    if not np.isin(y, LABELS).all() or any(not np.array_equal(np.unique(y[m]), LABELS) for m in (fit, held)):
        raise ValueError("Need sell (-1), inactive (0) and buy (1) on both sides")
    x = data[cols].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Use only finite numeric predictors")
    # Shuffle candidate features as a bundle within prespecified comparable opportunity strata.
    # This is an offline negative control, never a predictor available at decision time.
    rng = np.random.default_rng(seed)
    held_x = x[held]
    shuffled = held_x.copy()
    strata = data.loc[held, ["session", "state"]].reset_index(drop=True).groupby(["session", "state"]).indices
    matched = 0
    for indices in strata.values():
        if len(indices) > 1:
            rotation = rng.integers(1, len(indices))
            shuffled[indices, len(base):] = held_x[np.roll(indices, rotation), len(base):]
            matched += len(indices)
    if matched != len(held_x):
        raise ValueError("Singleton held strata prevent a matched placebo. Freeze coarser observable states first.")

    def model(n):
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=500, random_state=seed)).fit(
            x[fit, :n], y[fit])

    candidate = model(len(cols))
    freq = np.array([(y[fit] == k).mean() for k in LABELS])
    forecasts = dict(selected=candidate.predict_proba(held_x),
                     baseline=model(len(base)).predict_proba(held_x[:, :len(base)]),
                     placebo=candidate.predict_proba(shuffled), frequency=np.tile(freq, (held.sum(), 1)))
    compare = {k: [k] for k in ("baseline", "placebo", "frequency")}
    task = Task("observed-actions", "action", "log_loss", "group", group="session")
    estimate = paired(task, y[held], LABELS, sessions[held], forecasts, compare, 1000, seed+1)
    rates = {k: v.mean(axis=0).tolist() for k, v in forecasts.items()}
    rates["observed"] = [float((y[held] == k).mean()) for k in LABELS]
    stats = estimate["comparisons"]
    return dict(training=int(fit.sum()), held=int(held.sum()), purged=int((~fit & ~held).sum()),
                classes=LABELS.tolist(), rates=rates, log_loss=estimate, matched=matched,
                cleared_controls=all(r["interval"][0] is not None and r["interval"][0] > 1e-12
                                     for r in stats.values()),
                scope="One dated panel and one placebo rotation. Conditional association only. "
                      "No claim about hidden intent, ownership, private inputs, exact strategy or profitability.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--base", action="append", required=True)
    parser.add_argument("--extra", action="append", required=True)
    parser.add_argument("--complete-opportunities", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(pd.read_csv(args.csv), args.base, args.extra,
                              complete=args.complete_opportunities), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
