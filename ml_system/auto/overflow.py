"""Can batching features transfer across a change in observation cadence?"""

import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from .. import arrival_clock as ac
from . import seal

HORIZON = 120000
NAMES = ("rate", "batch", "no_age", "age_only", "spans")
PARAMETERS = dict(
    max_iter=100,
    max_leaf_nodes=15,
    min_samples_leaf=60,
    learning_rate=0.06,
    l2_regularization=1,
    early_stopping=False,
    random_state=54,
)


def schedule(origin, blocks, unit):
    if unit not in ("day", "hour") or type(blocks) is not int or blocks < 1:
        raise ValueError("Check blocks and time unit")
    step = ac.DAY if unit == "day" else ac.DAY // 24
    return (
        origin
        + step * np.arange(blocks)[:, None]
        + HORIZON * np.arange(step // HORIZON - 1)
    ).ravel()


def views(times, decisions, delay):
    ts = np.sort(ac.clock(times))
    _, base, full = ac.windows(ts, decisions, delay)
    end = decisions - delay
    last = ts.searchsorted(end, side="right") - 1
    spans = []
    for k in (10, 25, 50, 100):
        diff = ts[last.clip(min=0)] - ts[(last - k + 1).clip(min=0)]
        spans.append(
            np.log1p(np.where(last >= k - 1, np.minimum(diff / 1000, 3600.0), 3600.0))
        )
    return dict(
        rate=base,
        batch=full,
        no_age=np.delete(full, base.shape[1], axis=1),
        age_only=full[:, : base.shape[1] + 1],
        spans=np.column_stack([base, *spans]),
    )


def fit(x, y):
    from sklearn.ensemble import HistGradientBoostingClassifier

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Only one class before a test. Revisit the observation horizon or obtain more historical blocks."
        )
    return HistGradientBoostingClassifier(**PARAMETERS).fit(x, y)


def choose(loss):
    if set(loss) != set(NAMES):
        raise ValueError("Missing validation arm")
    v = np.asarray([loss[k] for k in NAMES], dtype=float)
    if v.shape != (len(NAMES), 9) or not np.isfinite(v).all():
        raise ValueError("Need nine validation blocks per arm")
    delta = v[0] - v
    eligible = (delta > 0).sum(axis=1) >= 5
    eligible[0] = True
    return NAMES[int(np.argmax(np.where(eligible, delta.mean(axis=1), -np.inf)))]


def cross_validate(x, y, blocks):
    width = len(y) // blocks
    loss = {k: [] for k in NAMES}
    for split in range(blocks - 9, blocks, 3):
        dev = slice(None, (split - 1) * width)
        test = slice(split * width, (split + 3) * width)
        for k in NAMES:
            p = fit(x[k][dev], y[dev]).predict_proba(x[k][test])[:, 1]
            loss[k].extend(((p - y[test]) ** 2).reshape(3, width).mean(axis=1).tolist())
    return dict(loss=loss, selected=choose(loss))


def grid(config):
    n, m, u, start = (
        config[k] for k in ("fit_blocks", "test_blocks", "unit", "start_ms")
    )
    if (
        type(n) is not int
        or n < 12
        or type(m) is not int
        or m < 2
        or type(start) is not int
        or not 0 < start < 2**61
    ):
        raise ValueError(
            "Specify a UTC start, at least 12 fit blocks and two test blocks"
        )
    if n + m > 4096:
        raise ValueError("Split large files into studies of at most 4096 time blocks")
    step = ac.DAY if u == "day" else ac.DAY // 24
    return schedule(start, n, u), schedule(start + (n + 1) * step, m, u)


def freeze(times, config, *, trim=False):
    ts = np.sort(ac.clock(times))
    dev, held = grid(config)
    fit_stream = ts[ts <= dev[-1] + HORIZON]
    # Declared observation coverage can include a quiet prefix before the first receipt.
    begin = config.get("covered_from_ms", int(ts[0]))
    if (
        not len(fit_stream)
        or type(begin) is not int
        or begin < 0
        or begin > dev[0] - 3600000
    ):
        raise ValueError("Supply at least an hour of history before the first decision")
    y = ac.pressure(fit_stream, dev, HORIZON, config["capacity"])
    x = views(fit_stream, dev, 0)
    # Choose the representation using forward development blocks before scoring any held target.
    choice = cross_validate(x, y, config["fit_blocks"])
    output = {}
    for delay in (0, 30000):
        output[str(delay)] = views(ts, held, delay)
    paths = {}
    for name, i in [("main", 0), ("drop_three", 3)] if trim else [("main", 0)]:
        start = i * (len(dev) // config["fit_blocks"])
        paths[name] = {k: {} for k in output}
        for k in NAMES:
            model = fit(x[k][start:], y[start:])
            for delay, f in output.items():
                paths[name][delay][k] = model.predict_proba(f[k])[:, 1].tolist()
    return dict(config=config, selection=choice, forecasts=paths)


def evaluate(times, locked):
    config = locked["config"]
    _, held = grid(config)
    y = ac.pressure(times, held, HORIZON, config["capacity"])
    n = config["test_blocks"]
    selected = choose(locked["selection"]["loss"])
    if selected != locked["selection"]["selected"]:
        raise ValueError("Choice no longer matches forward scores")
    result = {}
    for section, delays in locked["forecasts"].items():
        result[section] = {}
        for label, pred in delays.items():
            r = {}
            for k in NAMES:
                a = np.asarray(pred[k])
                if a.shape != y.shape or not ((a >= 0) & (a <= 1)).all():
                    raise ValueError("Bad probabilities")
                losses = ((a - y) ** 2).reshape(n, -1).mean(axis=1)
                r[k] = dict(brier=float(losses.mean()), loss=losses.tolist())
            delta = np.subtract(r["rate"]["loss"], r[selected]["loss"])
            rng = np.random.default_rng(54)
            # Avoid a large allocation on long studies.
            draws = np.concatenate(
                [rng.choice(delta, (100, n)).mean(axis=1) for _ in range(100)]
            )
            result[section][label] = dict(
                models=r,
                gain=float(delta.mean()),
                wins=int((delta > 0).sum()),
                interval=np.quantile(draws, [0.025, 0.975]).tolist(),
            )
    return dict(
        decisions=len(y),
        positive=int(y.sum()),
        config=config,
        selection=locked["selection"],
        results=result,
    )


def bind(cmds):
    p = cmds.add_parser(
        "overflow",
        help="Compare receipt-rate and batch predictors for a two-minute observation window",
    )
    p.add_argument("csv", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--audit", help="SHA256 printed by the freeze step")


def main(a):
    import pandas as pd

    def sources():
        return dict(
            data=seal.sha(a.csv),
            config=seal.sha(a.config),
            engine=seal.sha(__file__),
            features=seal.sha(ac.__file__),
            packages=seal.source()["versions"],
        )

    before = sources()
    config = json.loads(a.config.read_bytes())
    if not isinstance(config, dict) or set(config) != {
        "start_ms",
        "fit_blocks",
        "test_blocks",
        "unit",
        "capacity",
        "covered_through_ms",
        "covered_from_ms",
    }:
        raise ValueError("Use the documented overflow configuration")
    _, held = grid(config)
    if (
        type(config["covered_through_ms"]) is not int
        or config["covered_through_ms"] < held[-1] + HORIZON
    ):
        raise ValueError("Require observed coverage through the final horizon")
    data = pd.read_csv(a.csv, usecols=["receipt_ms"])
    times = ac.clock(data.receipt_ms.to_numpy())
    with threadpool_limits(1):
        if a.audit:
            obj = seal.load(a.lock, a.audit)
            if obj["source"] != before or obj["config"] != config:
                raise ValueError("Changed study")
            report = evaluate(times, obj)
        else:
            report = dict(source=before, **freeze(times, config))
    if sources() != before:
        raise ValueError("Changed inputs")
    if a.audit:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(
            json.dumps(
                dict(
                    receipt=seal.save(a.lock, report),
                    selected=report["selection"]["selected"],
                )
            )
        )
