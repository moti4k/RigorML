"""Offline one-side quote experiment. Input is a trusted local quote_parts manifest."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def midpoint(x, clock):
    return ((x[clock + "_a"] + x[clock + "_b"]) / 2).to_numpy()


def features(x):
    def imbalance(clock, bid="bs", ask="az"):
        v, w = x[clock + "_" + bid], x[clock + "_" + ask]
        return ((v - w) / (v + w)).to_numpy()

    top, lag = imbalance("obs"), imbalance("lag")
    depth, prior = imbalance("obs", "bd", "ad"), imbalance("lag", "bd", "ad")
    spread = (x.obs_a - x.obs_b).to_numpy()
    move = midpoint(x, "obs") - midpoint(x, "lag")
    odd = np.column_stack([midpoint(x, "obs") - .5, move, top, lag, depth, prior, spread * top])
    even = np.column_stack([x.offset, spread, x.obs_age, x.lag_age,
                            np.log1p(x.obs_bs + x.obs_az), np.log1p(x.obs_bd + x.obs_ad)])
    contrast = top - depth - (lag - prior)
    activity = 1 + np.abs(move) / spread + np.abs(depth - prior)
    return even, dict(base=odd, contrast=np.column_stack([odd, contrast]),
                      normalized=np.column_stack([odd, top / activity]),
                      joint=np.column_stack([odd, contrast / activity]))


def read(manifest):
    frames, seen = [], set()
    for line in manifest.read_bytes().splitlines():
        row = json.loads(line)
        path = (manifest.parent / row["file"]).resolve()
        day = row["day"]
        if (day in seen or day != row["identity"]["key"] or not path.is_relative_to(manifest.parent.resolve())
                or sha256(path.read_bytes()).hexdigest() != row["output_sha256"]):
            raise ValueError("Check day, file location and digest")
        x = pd.read_parquet(path)
        if x.duplicated(["start", "offset"]).any() or not (
            pd.to_datetime(x.start, unit="s", utc=True).dt.strftime("%Y%m%d") == day
        ).all():
            raise ValueError("Mismatched or repeated clock")
        frames.append(x.assign(day=day))
        seen.add(day)
    return pd.concat(frames, ignore_index=True).sort_values(["start", "offset"])


def run(x, validation, audit):
    x = x[x.obs_age.between(0, 500) & x.lag_age.between(0, 500)]
    days = x.day.to_numpy()
    y = midpoint(x, "out") - midpoint(x, "in")
    fit = (days < validation) & np.isfinite(y)
    dev = (days >= validation) & (days < audit) & np.isfinite(y)
    if not (fit.any() and dev.any() and (days >= audit).any()):
        raise ValueError("Need three ordered periods")
    even, variants = features(x)
    predictions = {"zero": np.zeros(len(x))}
    for key, odd in variants.items():
        a, b = np.column_stack([odd, even]), np.column_stack([-odd, even])
        if not np.isfinite(a).all():
            raise ValueError("Invalid feature")
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=1., learning_rate=.06, early_stopping=False, random_state=1160)
        model.fit(np.vstack([a[fit], b[fit]]), np.r_[y[fit], -y[fit]])
        predictions[key] = (model.predict(a) - model.predict(b)) / 2
    dev_loss = {k: float(np.mean((p[dev] - y[dev]) ** 2)) for k, p in predictions.items()}
    result = dict(fit=int(fit.sum()), dev=int(dev.sum()), validation=dev_loss,
                  selected=min(dev_loss, key=dev_loss.get), audit={})
    for ms, target in [(500, y), (1000, midpoint(x, "slow_out") - midpoint(x, "slow_in"))]:
        m = (days >= audit) & np.isfinite(target)
        if not m.any():
            raise ValueError("No audit outcomes")
        loss = pd.DataFrame({k: (v[m] - target[m]) ** 2 for k, v in predictions.items()})
        result["audit"][ms] = dict(rows=int(m.sum()), mse=loss.mean().to_dict(),
                                   daily=loss.groupby(days[m]).mean().to_dict("index"))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("validation")
    cli.add_argument("audit")
    args = cli.parse_args()
    start = time.monotonic()
    report = run(read(args.manifest), args.validation, args.audit)
    print(json.dumps(dict(report, seconds=time.monotonic() - start), allow_nan=False))
