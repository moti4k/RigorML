"""Fixed calendar. Predict no unambiguous taker event, sell or buy using only delayed history."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .transfer import FILES, daily
from ml_system.studio.runtime import emit

ROUNDS = 64
NAMES = ("prior", "persistence", "logit", "boost")


def windows(t, y, clock):
    if (np.diff(t) <= 0).any() or len(t) != len(y) or not len(t):
        raise ValueError("Expected distinct calendar seconds and one side per event")
    end = np.searchsorted(t, clock - 60, side="right")
    future = np.searchsorted(t, clock)
    if not end.min():
        raise ValueError("Insufficient observed history for the cohort")
    ix = np.minimum(future, len(t) - 1)
    target = np.where((future < len(t)) & (t[ix] < clock + 900), y[ix] + 1, 0)
    cum = np.r_[0, np.cumsum(y)]
    x = dict(age=np.log1p(clock - t[end - 1]), side=y[end - 1], frequency=(cum[end] + 0.5) / (end + 1))
    for k in (4, 16, 128):
        start = np.maximum(0, end - k)
        x[f"buy_{k}"] = (cum[end] - cum[start] + 0.5) / (end - start + 1)
    for k in (300, 900, 3600, 86400):
        start = np.searchsorted(t, clock - 60 - k, side="right")
        x[f"volume_{k}"] = np.log1p(end - start)
    return pd.DataFrame(x).assign(target=target, day=np.arange(len(clock)) // 96)


def week(folder, dates):
    parts = []
    for i, day in enumerate(dates):
        df, info = daily(folder / f"pm{day}.parquet", pd.Timestamp(day, tz="UTC"))
        if info["sha256"] != FILES[day]:
            raise ValueError(day)
        if i < 3:
            parts.append(df)
            if i == 2:
                past = pd.concat(parts)
                cohort = (
                    past.groupby("taker_address")
                    .size()
                    .sort_values(ascending=False, kind="stable")
                    .head(30)
                    .index
                )
                parts = [past[past.taker_address.isin(cohort)]]
        else:
            parts.append(df[df.taker_address.isin(cohort)])
    tape = pd.concat(parts).sort_values("second")
    clock = int(pd.Timestamp(dates[3], tz="UTC").timestamp()) + np.arange(384) * 900
    table = pd.concat(
        [windows(g.second.to_numpy(), g.buy.to_numpy(), clock) for _, g in tape.groupby("taker_address")],
        ignore_index=True,
    )
    if len(table) != 11520:
        raise ValueError("Incomplete panel")
    return table


def measurements(frame, p):
    y = frame.target.to_numpy()
    return dict(
        loss=float(log_loss(y, p, labels=[0, 1, 2])),
        activity=float(log_loss(y != 0, 1 - p[:, 0], labels=[False, True])),
        days=[
            float(log_loss(g.target, p[frame.day.to_numpy() == k], labels=[0, 1, 2]))
            for k, g in frame.groupby("day")
        ],
        predictions=sha256(np.round(p, 10).astype("<f8").tobytes()).hexdigest(),
    )


def evaluate(train, test, track=False):
    x, z = [f.drop(columns=["day", "target"]) for f in (train, test)]
    y = train.target
    prior = np.broadcast_to(np.bincount(y, minlength=3) / len(y), (len(test), 3))

    def linear(cols):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
        return model.fit(x[cols], y).predict_proba(z[cols])

    forecasts = dict(prior=prior, persistence=linear(["age", "frequency", "side"]), logit=linear(list(x)))
    tree = HistGradientBoostingClassifier(
        max_iter=ROUNDS,
        max_leaf_nodes=15,
        learning_rate=0.075,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=181,
    ).fit(x, y)
    forecasts["boost"] = tree.predict_proba(z)
    if track:
        for i, (tr, va) in enumerate(
            zip(tree.staged_predict_proba(x), tree.staged_predict_proba(z), strict=True), 1
        ):
            emit(i, "log_loss", log_loss(y, tr), stage="Train")
            emit(i, "log_loss", log_loss(test.target, va), stage="Validation")
    return {k: measurements(test, p) for k, p in forecasts.items()}


def study(root, expected=None):
    seal = root / "choice18.json"
    if expected is not None and sha256(seal.read_bytes()).hexdigest() != expected:
        raise ValueError("Invalid decision hash")
    a = week(root, sorted(FILES)[:7])
    dev = evaluate(a[a.day < 3], a[a.day == 3], track=True)
    lock = dict(
        config=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=FILES,
        development=dev,
        selected=min(NAMES, key=lambda k: dev[k]["loss"]),
    )
    if expected is None:
        with seal.open("x") as f:
            json.dump(lock, f, sort_keys=True, allow_nan=False)
        return sha256(seal.read_bytes()).hexdigest()
    if lock != json.loads(seal.read_bytes()):
        raise ValueError("Non-reproducible development choice")
    b = week(root, sorted(FILES)[7:])
    return dict(
        choice=lock,
        seal=expected,
        counts=[int(v) for v in np.bincount(b.target, minlength=3)],
        days=sorted(FILES)[-4:],
        audit=evaluate(a, b),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--expect")
    args = cli.parse_args()
    result = study(args.folder, args.expect)
    print(result if not args.expect else json.dumps(result, indent=2, allow_nan=False))
