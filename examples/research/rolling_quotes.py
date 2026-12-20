"""An offline example for trusted daily parquet files. See CHECKPOINTS.md."""

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import pickle
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from threadpoolctl import threadpool_limits

from examples.research import quote_flow
from ml_system.auto import stages, seal

FOLDS = (22, 24, 27, 29, 31, 34, 36, 38)
CONTROL = "boost-snapshot-14"
ZERO = "persistence"
LIMIT = 24 * 3600 + 900
RESERVE = 4 * 3600
BLOCKS = {"boost": 1, "extra": 8, "forest": 12}


def design(data):
    files = sorted(data.glob("????????.parquet"))
    if len(files) != 45:
        raise ValueError("This example requires 40 development and five audit days")
    for f in files:
        datetime.strptime(f.stem, "%Y%m%d")
    return dict(
        days={f.stem: seal.sha(f) for f in files},
        folds=FOLDS,
        code=[
            seal.sha(p)
            for p in [__file__, quote_flow.__file__, stages.__file__, seal.__file__]
        ],
        versions=seal.source()["versions"],
    )


def load_day(root, date, expected):
    f = root / (date + ".parquet")
    if seal.sha(f) != expected:
        raise ValueError("Changed source day")
    x, y, t, delta = quote_flow.panel(pd.read_parquet(f, use_threads=False))
    if seal.sha(f) != expected or np.any(
        t // 86400000
        != int(
            datetime.strptime(date, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()
        )
        // 86400
    ):
        raise ValueError("Check file identity and UTC day")
    return x, y, delta


def build(root, day, expected):
    x, y, delta = load_day(root, day, expected)
    buf = BytesIO()
    np.save(buf, np.column_stack([x, y]), allow_pickle=False)
    return dict(rows=len(y), no_refresh=int((delta == 0).sum())), buf.getvalue()


def estimate(method, n, part):
    opts = dict(random_state=181 + part)
    if method == "boost":
        return HistGradientBoostingRegressor(
            max_iter=160,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            early_stopping=False,
            **opts,
        )
    cls = ExtraTreesRegressor if method == "extra" else RandomForestRegressor
    return cls(
        n_estimators=n,
        max_depth=14,
        max_features=0.6,
        min_samples_leaf=200,
        n_jobs=1,
        **opts,
    )


def mse(y, p):
    return float(np.mean(np.square(y.astype(np.float64) - p)))


def matrix(run, days, cut, lookback, view):
    ix = quote_flow.VIEWS[view]
    blocks = [
        np.load(run.artifact("day-" + d), mmap_mode="r", allow_pickle=False)
        for d in days[max(0, cut - lookback) : cut]
    ]
    n = sum(map(len, blocks))
    x = np.empty((n, len(ix)), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    pos = 0
    for block in blocks:
        x[pos : pos + len(block)] = block[:, ix]
        y[pos : pos + len(block)] = block[:, -1]
        pos += len(block)
    return x, y


def progress(run, name, result):
    print(
        json.dumps(
            dict(id=name, result=result, head=run.head, remaining=run.remaining())
        ),
        flush=True,
    )


def fit(run, days, arm, cut, deploy=False):
    """Independent deterministic forest blocks allow recovery without re-fitting earlier trees."""
    phase = "delivery" if deploy else "search"
    method, view, history = arm.split("-")
    key = f"{arm}/{cut}"
    parts = BLOCKS[method]
    if key in run.completed:
        return run.completed[key]["value"]
    training = None
    if not deploy:
        test = np.load(run.artifact("day-" + days[cut]), allow_pickle=False)
        z, y = test[:, quote_flow.VIEWS[view]], test[:, -1]

    def train(part):
        nonlocal training
        start = time.monotonic()
        if training is None:
            training = matrix(run, days, cut, int(history), view)
        model = estimate(method, 24 if method == "extra" else 8, part).fit(*training)
        if deploy:
            blob = pickle.dumps(model, protocol=5)
            probe = training[0][:1000]
            if not np.array_equal(
                model.predict(probe), pickle.loads(blob).predict(probe)
            ):
                raise ValueError("Serialization parity failed")
        else:
            blob = model.predict(z).tobytes()
        return dict(rows=len(training[1]), seconds=time.monotonic() - start), blob

    ids = []
    for part in range(parts):
        sub = f"{key}/block-{part}"
        if sub not in run.completed:
            if shutil.disk_usage(run.root).free < 21 * 2**30:
                raise OSError("Keep the delivery disk reserve")
            info = run.step(sub, lambda: train(part), phase=phase)
            progress(run, sub, info)
        ids.append(sub)
    del training

    def score():
        if deploy:
            return dict(parts=ids, columns=quote_flow.VIEWS[view]), None
        p = np.zeros(len(y))
        for sub in ids:
            p += np.fromfile(run.artifact(sub), dtype=np.float64)
        return dict(mse=mse(y, p / parts), zero=mse(y, 0), rows=len(y)), None

    result = run.step(key, score, phase=phase)
    progress(run, key, result)
    return result


def panel_seconds(run, arm):
    """Estimate remaining work from completed folds and immutable block receipts."""
    count = BLOCKS[arm.split("-")[0]]
    times = []
    left = 0
    for cut in FOLDS:
        key = f"{arm}/{cut}"
        parts = [run.completed.get(f"{key}/block-{i}") for i in range(count)]
        if key in run.completed:
            times.append(sum(v["value"]["seconds"] for v in parts))
        else:
            left += sum(v is None for v in parts)
    # Reserve one timing spread for scheduling jitter. A fixed markup on
    # every remaining fold can suppress slow but consistent competitors.
    if not times or not left:
        return 0.0
    return max(times) * left / count + (max(times) - min(times))


def compare(run, days, arms):
    # A complete control is necessary for any delivery. For the other arms,
    # measure two matched cuts before reserving time for all remaining cuts.
    if CONTROL in arms:
        for cut in FOLDS:
            fit(run, days, CONTROL, cut)
    pilots = {arm: [] for arm in arms}
    for cut in FOLDS[:2]:
        for arm in arms:
            pilots[arm].append(fit(run, days, arm, cut)["mse"])
    finished = {}
    for arm in sorted(arms, key=lambda a: np.mean(pilots[a])):
        scores = pilots[arm].copy()
        for cut in FOLDS[2:]:
            if f"{arm}/{cut}" not in run.completed:
                seconds = panel_seconds(run, arm)
                if seconds >= run.remaining():
                    print(
                        json.dumps(
                            dict(
                                deferred=arm,
                                remaining_folds=len(FOLDS) - len(scores),
                                estimate=seconds,
                                seconds_left=run.remaining(),
                            )
                        ),
                        flush=True,
                    )
                    break
            scores.append(fit(run, days, arm, cut)["mse"])
        else:
            finished[arm] = float(np.mean(scores))
    return sorted(finished, key=finished.get)


def selection(run):
    records = {
        k: r["value"]
        for k, r in run.completed.items()
        if "mse" in r["value"] and k.count("/") == 1
    }
    arms = sorted({k.split("/")[0] for k in records})
    means = {}
    for arm in arms:
        if all(f"{arm}/{cut}" in records for cut in FOLDS):
            means[arm] = float(
                np.mean([records[f"{arm}/{cut}"]["mse"] for cut in FOLDS])
            )
    if CONTROL not in means:
        raise ValueError("Control panel incomplete. Keep audit closed.")
    means[ZERO] = float(np.mean([records[f"{CONTROL}/{cut}"]["zero"] for cut in FOLDS]))
    return dict(
        selected=min(means, key=means.get),
        means=means,
        incomplete=sorted(set(arms) - set(means)),
    )


def search(run, days):
    base = compare(run, days, ["boost-" + v + "-14" for v in quote_flow.VIEWS])
    if len(base) < 2:
        return
    best, second = [a.split("-")[1] for a in base[:2]]
    # Give every model family the same strongest representation before specializing.
    compare(run, days, [f"extra-{best}-14", f"forest-{best}-14", f"boost-{best}-28"])
    current = selection(run)["means"]
    families = sorted(
        (m for m in BLOCKS if f"{m}-{best}-14" in current),
        key=lambda m: current[f"{m}-{best}-14"],
    )
    for width, view in [(7, best), (14, second), (28, best)]:
        pool = [
            f"{m}-{view}-{width}"
            for m in families
            if f"{m}-{view}-{width}" not in current
        ]
        if pool:
            compare(run, days, pool)
        current = selection(run)["means"]
        families.sort(
            key=lambda m: min(v for k, v in current.items() if k.startswith(m + "-"))
        )


def evaluate(run, root, days, hashes, chosen):
    rows = {}
    models = {}
    for arm in sorted({chosen, CONTROL} - {ZERO}):
        record = run.completed[f"{arm}/40"]["value"]
        # These are our own immutable, verified, trusted checkpoints.
        models[arm] = (
            record["columns"],
            [pickle.loads(run.artifact(i).read_bytes()) for i in record["parts"]],
        )
    for day in days[40:]:
        x, y, delta = load_day(root, day, hashes[day])
        scores = {ZERO: mse(y, 0)}
        for arm, (ix, models_) in models.items():
            z = x[:, ix]
            scores[arm] = mse(y, sum(m.predict(z) for m in models_) / len(models_))
        rows[day] = dict(rows=len(y), no_refresh=int((delta == 0).sum()), mse=scores)
    return (
        dict(
            daily=rows,
            chosen=chosen,
            means={
                a: float(np.mean([r["mse"][a] for r in rows.values()])) for a in scores
            },
            pooled={
                a: sum(r["mse"][a] * r["rows"] for r in rows.values())
                / sum(r["rows"] for r in rows.values())
                for a in scores
            },
        ),
        None,
    )


def execute(run, root):
    hashes = run.job["design"]["days"]
    days = sorted(hashes)
    if run.phase == "closed":
        return run.completed["audit"]["value"]
    if run.phase == "search":
        for d in days[:40]:
            name = "day-" + d
            if name not in run.completed:
                if shutil.disk_usage(run.root).free < 21 * 2**30:
                    raise OSError("Keep the delivery disk reserve")
                progress(run, name, run.step(name, lambda: build(root, d, hashes[d])))
        try:
            search(run, days)
        except TimeoutError:
            if run.remaining() > 0:
                raise
    choice = run.step("choice", lambda: (selection(run), None), phase="delivery")
    progress(run, "choice", choice)
    for arm in sorted({choice["selected"], CONTROL} - {ZERO}):
        fit(run, days, arm, 40, deploy=True)
    return run.step(
        "audit",
        lambda: evaluate(run, root, days, hashes, choice["selected"]),
        phase="audit",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--resume", help="Initial receipt returned by initialization")
    parser.add_argument("--prefix", help="Earlier retained event receipt")
    a = parser.parse_args()
    cfg = design(a.data)
    if a.prefix and not a.resume:
        parser.error("--prefix requires --resume")
    if not a.resume:
        print(
            stages.initialize(
                a.run, design=cfg, seconds=LIMIT + RESERVE, reserve=RESERVE
            )
        )
        return
    with stages.writer(
        a.run, a.resume, design=cfg, prefix=a.prefix
    ) as run, threadpool_limits(limits=1):
        print(json.dumps(execute(run, a.data), indent=2))
        print(json.dumps(run.report()))


if __name__ == "__main__":
    main()
