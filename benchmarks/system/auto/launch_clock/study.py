"""Temporal holdout on observed arrival counts. The outcome audit is separate from all features."""

from pathlib import Path
import argparse
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from ml_system import arrival_clock as ac
from ml_system.auto.seal import load, save, sha

DATA = "f785a812a38445fedd222e357eede246132ae69dffc4ed62131246614d39bfd5"
HERE = Path(__file__).parent
PRE = "rate_tree"
POST = "batch_tree"


def grid(start, n):
    t = int(np.datetime64(start, "ms").astype(int))
    return (t + ac.DAY * np.arange(n)[:, None] + 120000 * np.arange(719)).ravel()


def inputs(path):
    if sha(path) != DATA:
        raise ValueError("Require the pinned release")
    arr = pq.read_table(path, columns=["t"], use_threads=False)["t"].to_numpy()
    if (
        len(arr) != 860194
        or arr.min() > grid("2026-05-09", 1)[0] - 3600000
        or arr.max() < grid("2026-06-09", 1)[-1] + 120000
    ):
        raise ValueError("Check date coverage")
    return np.sort(ac.clock(arr))


def source():
    return dict(
        data=DATA,
        engine=sha(ac.__file__),
        runner=sha(__file__),
        plan=sha(HERE / "PROTOCOL.md"),
    )


def fit(ts):
    dev = grid("2026-05-09", 18)
    held = grid("2026-05-28", 13)
    # No observation in the gap or beyond is available for fitting.
    train = ts[ts <= dev[-1] + 120000]
    y = ac.pressure(train, dev, 120000, 50)
    _, base, full = ac.windows(train, dev)
    out = {}
    for delay in (0, 30000):
        counts, x, z = ac.windows(ts, held, delay)
        k = held[len(held) // 2]
        changed = ts.copy()
        changed[changed > k] += ac.DAY
        for a, b in zip((counts, x, z), ac.windows(changed, held, delay), strict=True):
            np.testing.assert_array_equal(a[held <= k], b[held <= k])
        out[str(delay)] = dict(
            x=x,
            z=z,
            busy=counts[:, 1] >= 250,
            pred=dict(
                constant=np.repeat((int(y.sum()) + 1) / (len(y) + 2), len(held)),
                poisson=poisson.sf(49, counts[:, 1] / 5),
            ),
        )
    for feature, col, label in [(base, "x", "rate"), (full, "z", "batch")]:
        for suffix, model in [
            (
                "linear",
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1)),
            ),
            (
                "tree",
                HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=100,
                    max_leaf_nodes=15,
                    min_samples_leaf=60,
                    l2_regularization=1,
                    early_stopping=False,
                    random_state=54,
                ),
            ),
        ]:
            model.fit(feature, y)
            for record in out.values():
                record["pred"][label + "_" + suffix] = model.predict_proba(record[col])[
                    :, 1
                ]
    result = {}
    for key, v in out.items():
        p = v["pred"]
        p["blend"] = (p["batch_linear"] + p[POST]) / 2
        result[key] = dict(
            pred={k: x.tolist() for k, x in p.items()}, busy=v["busy"].tolist()
        )
    return dict(source=source(), train=len(dev), positive=int(y.sum()), frozen=result)


def metrics(y, p):
    q = np.clip(p, 1e-8, 1 - 1e-8)
    return dict(
        brier=float(np.mean((p - y) ** 2)),
        log_loss=float(-np.mean(np.where(y, np.log(q), np.log1p(-q)))),
        probability=float(p.mean()),
    )


def evaluate(y, r):
    p = {k: np.asarray(v) for k, v in r["pred"].items()}
    busy = np.array(r["busy"])
    if any(v.shape != y.shape or not ((v >= 0) & (v <= 1)).all() for v in p.values()):
        raise ValueError("Invalid forecasts")
    day = np.arange(len(y)) // 719

    def part(idx):
        if not idx.any():
            return dict(n=0)
        return dict(
            n=int(idx.sum()),
            observed=float(y[idx].mean()),
            models={k: metrics(y[idx], v[idx]) for k, v in p.items()},
        )

    paired = ((p[PRE] - y) ** 2 - (p[POST] - y) ** 2).reshape(13, 719).mean(axis=1)
    draws = (
        np.random.default_rng(54)
        .choice(paired, size=(10000, 13), replace=True)
        .mean(axis=1)
    )
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return dict(
        overall=part(day >= 0),
        busy=part(busy),
        quiet=part(~busy),
        early=part(day < 6),
        late=part(day >= 6),
        paired=paired.tolist(),
        gain=float(paired.mean()),
        interval=[float(lower), float(upper)],
        wins=int((paired > 0).sum()),
        advance=bool(paired.mean() > 0 and lower > 0 and (paired > 0).sum() >= 8),
    )


def observation(path):
    # No token identifiers, user-supplied strings or row-level data in the report.
    x = pq.read_table(
        path,
        columns=["t", "mint", "created_timestamp", "outcome", "has_telegram"],
        use_threads=False,
    ).to_pandas()
    if x.mint.nunique() != len(x):
        raise ValueError("Duplicate launch")
    delta = (x.t - x.created_timestamp) / 1000
    t = x.t.to_numpy()
    eligible = t <= t.max() - 120000
    hot = ac.pressure(t, t, 120000, 50)

    def summary(mask):
        z = x[mask]
        counts = z.outcome.fillna("unavailable").value_counts().to_dict()
        if not set(counts) <= set(["GRADUATED", "TIMEOUT", "unavailable"]):
            raise ValueError("Check outcome codes")
        return dict(
            n=len(z),
            counts=counts,
            observed_rate=float((z.outcome == "GRADUATED").mean()),
            telegram_present=int(z.has_telegram.sum()),
        )

    return dict(
        n=len(x),
        delay_seconds=[float(u) for u in delta.quantile([0.05, 0.5, 0.95])],
        negative_lag=int((delta < 0).sum()),
        beyond_120s=int((delta > 120).sum()),
        right_censored=int((~eligible).sum()),
        all=summary(t > 0),
        pressure=summary(eligible & hot),
        other=summary(eligible & ~hot),
    )


def audit(path, root, key):
    lock = load(root, key)
    if source() != lock["source"]:
        raise ValueError("Changed source")
    ts = inputs(path)
    y = ac.pressure(ts, grid("2026-05-28", 13), 120000, 50)
    return dict(
        train=lock["train"],
        positive=lock["positive"],
        test=len(y),
        results={k: evaluate(y, v) for k, v in lock["frozen"].items()},
        observation=observation(path),
        source=source(),
    )


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--audit")
    a = parser.parse_args()
    with threadpool_limits(1):
        if a.audit:
            print(
                json.dumps(
                    audit(a.data, a.path, a.audit),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        else:
            print(save(a.path, fit(inputs(a.data))))
