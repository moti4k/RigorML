"""Audit whether a short-context screen transfers to longer forecasts on the same clock."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import time_eval, time_controls
from .time_eval import windows, fit, evidence, rmse
from . import seal, time_features as features, time_signals as signals
from ..deep_eda.checks import holm


def run_fold(x, y, train, test, horizon, period, peak, masks, seed, seconds):
    block = max(period, 4 * horizon)
    cost = {}
    losses = {}
    hashes = {}
    comparisons = {}
    # One permutation of complete historical feature blocks. Never move a held feature into fitting.
    rng = np.random.default_rng(seed)
    chunks = len(train) // block
    shuffled = train.copy()
    idx = train[: chunks * block].reshape(chunks, block)
    shuffled[: chunks * block] = idx[rng.permutation(chunks)].ravel()
    for context in ("short", "long"):
        long = context == "long"
        start = perf_counter()
        base = features.control(y[: len(x)], period, long)
        setup = perf_counter() - start
        for name in ("control", *features.BRANCHES):
            key = context + "." + name
            start = perf_counter()
            if name == "control":
                design = base
            else:
                extra = features.mechanism(name, x, y[: len(x)], period, long, peak)
                design = np.column_stack([base, extra])
            make = perf_counter() - start
            start = perf_counter()
            pred = fit(design, y, train, test, horizon)
            solve = perf_counter() - start
            cost[key] = dict(
                shared_setup=setup,
                features=make,
                solve=solve,
                overrun=setup + make + solve > seconds,
            )
            hashes[key] = sha256(pred.astype("<f8").tobytes()).hexdigest()
            losses[key] = (y[test + horizon] - pred) ** 2
            if name != "control":
                start = perf_counter()
                design[train, base.shape[1] :] = extra[shuffled]
                null = fit(design, y, train, test, horizon)
                cost[key]["negative_check"] = perf_counter() - start
                comparisons[key] = dict(
                    **evidence(
                        losses[context + ".control"], losses[key], masks, block, seed
                    ),
                    shuffled_rmse=rmse((y[test + horizon] - null) ** 2),
                    shuffled_blocks=chunks,
                )
    comparisons["long.control"] = evidence(
        losses["short.control"], losses["long.control"], masks, block, seed
    )
    return dict(
        train=[int(train[0]), int(train[-1])],
        last_label=int(train[-1] + horizon),
        decisions=[int(test[0]), int(test[-1])],
        rows=len(test),
        costs=cost,
        prediction_sha256=hashes,
        rmse={k: rmse(v) for k, v in losses.items()},
        comparisons=comparisons,
    )


def summary(folds):
    pilot, *late = folds
    rows = {}
    for key in pilot["comparisons"]:
        checks = [f["comparisons"][key] for f in late]
        p = [v["p"] for c in checks for v in c["tests"]]
        rows[key] = dict(
            p=max(p) if None not in p else None,
            both_positive=all(c["gain"] > 0 for c in checks),
            beats_shuffle=all(c["candidate"] < c["shuffled_rmse"] for c in checks)
            if key != "long.control"
            else None,
            gains=[c["gain"] for c in checks],
        )
    for row, q in zip(rows.values(), holm([r["p"] for r in rows.values()])):
        row["p_holm"] = q
        row["within_series"] = bool(
            row["both_positive"]
            and q is not None
            and q <= 0.05
            and row["beats_shuffle"] is not False
        )

    transfer = shortlists(pilot)

    # Hindsight diagnostics only. A selected short recipe keeps its original context.
    def pooled(k):
        return float(
            np.sqrt(
                np.average(
                    [f["rmse"][k] ** 2 for f in late], weights=[f["rows"] for f in late]
                )
            )
        )

    scores = {k: pooled(k) for k in pilot["rmse"]}
    winner = min(("control", *features.BRANCHES), key=lambda k: scores["long." + k])
    transfer.update(later_long=winner, pooled_rmse=scores)
    best = scores["long." + winner]
    for context in ("short", "long"):
        names = transfer["early_" + context]
        transfer[context + "_miss"] = winner not in ["control", *names]
        survivor = min(
            scores[k]
            for k in ["short.control", "long.control"] + ["long." + k for k in names]
        )
        transfer[context + "_regret"] = (
            max(0.0, survivor / best - 1.0) if best > 0 else None
        )
        transfer[context + "_pick_rmse"] = scores[transfer[context + "_pick"]]
    return rows, transfer


def shortlists(pilot):
    result = {}
    for context in ("short", "long"):

        def rank(k):
            return pilot["rmse"][context + "." + k]

        result["early_" + context] = sorted(features.BRANCHES, key=rank)[:2]
        result[context + "_pick"] = (
            context + "." + min(("control", *features.BRANCHES), key=rank)
        )
    return result


def adjust_panel(reports):
    """For a predeclared panel, include every series in the multiplicity correction."""
    if any(r["pilot"] or r["overrun"] for r in reports.values()):
        raise ValueError(
            "Complete the panels under the registered allowance before pooling"
        )
    records = [
        (task, key, v)
        for task, r in reports.items()
        for key, v in r["contrasts"].items()
    ]
    adjusted = holm([v["p"] for _, _, v in records])
    return [
        dict(
            series=t,
            branch=k,
            p_holm=p,
            passes=bool(v["within_series"] and p is not None and p <= 0.05),
        )
        for (t, k, v), p in zip(records, adjusted)
    ]


def prefix_hash(ticks, x, y):
    # Bind the actual ordered values, independently of CSV spelling or the full file's row count.
    h = sha256()
    for seq, dtype in zip((ticks, x, y), ("<i8", "<f8", "<f8")):
        h.update(np.asarray(seq, dtype=dtype).tobytes())
    return h.hexdigest()


def analyze(
    ticks,
    x,
    y,
    *,
    horizon,
    period,
    seed=2701,
    seconds=2.0,
    i1=False,
    stress=False,
    pilot_only=False,
    frozen=None,
):
    started = perf_counter()
    ticks = np.asarray(ticks)
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        ticks.ndim != 1
        or x.shape != ticks.shape
        or y.shape != ticks.shape
        or ticks.dtype.kind != "i"
        or len(ticks) < 2
        or np.any(ticks[1:] <= ticks[:-1])
        or np.any(np.diff(ticks) != np.diff(ticks)[0])
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError(
            "Provide two finite series on the same ordered regular signed integer grid"
        )
    if type(seed) is not int or seed < 0 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            "Provide a nonnegative seed and positive finite timing allowance"
        )
    n = len(x)
    if pilot_only and (n % 2 or frozen is not None):
        raise ValueError(
            "A pilot needs two equally sized quarters and no previous report"
        )
    total = 2 * n if pilot_only else n
    cuts = windows(total, period, horizon)
    q = total // 4
    if pilot_only:
        cuts = cuts[:1]
    binding = dict(
        prefix_hash=prefix_hash(ticks[: 2 * q], x[: 2 * q], y[: 2 * q]),
        horizon=horizon,
        period=period,
        seed=seed,
        allowance=seconds,
        i1=i1,
        stress=stress,
    )
    if frozen is not None and (
        frozen.get("pilot") is not True or frozen.get("binding") != binding
    ):
        raise ValueError("Pilot input or experiment settings changed")
    with threadpool_limits(limits=1):
        start = perf_counter()
        info = signals.diagnostics(x[:q], y[:q], period, seed, i1)
        peak = info.get("phase", {}).get("period", period)
        vol = features.volatility(y, period)
        energy = np.linalg.norm(features.harmonic(x, period, peak), axis=1)
        levels = [float(np.median(z[period:q])) for z in (vol, energy)]
        diagnostics_seconds = perf_counter() - start
        folds = []
        for j, (train, test) in enumerate(cuts):
            # All filters reset at the origin and use trailing windows only.
            end = int(test[-1]) + 1
            high = vol[test] > levels[0]
            strong = energy[test] > levels[1]
            masks = dict(
                volatile=high, calm=~high, strong_band=strong, weak_band=~strong
            )
            folds.append(
                run_fold(
                    x[:end],
                    y,
                    train,
                    test,
                    horizon,
                    period,
                    peak,
                    masks,
                    seed + j,
                    seconds,
                )
            )
            if j == 0 and frozen is not None:
                if frozen["folds"][0]["prediction_sha256"] != folds[0][
                    "prediction_sha256"
                ] or frozen["transfer"] != shortlists(folds[0]):
                    raise ValueError("Pilot predictions or shortlist changed")
        if pilot_only:
            contrasts, transfer = {}, shortlists(folds[0])
        else:
            contrasts, transfer = summary(folds)
        checks = None
        if stress and not pilot_only:
            checks = time_controls.compare(x, y, period, horizon, seconds, seed)
            checks["tests"] = time_controls.adjust({"current": checks})
            checks["overrun"] = any(
                f["overrun"] for v in checks["models"].values() for f in v
            )
    report = dict(
        binding=binding,
        pilot=pilot_only,
        rows=n,
        step=int(ticks[1]) - int(ticks[0]),
        horizon=horizon,
        period=period,
        seed=seed,
        prefix=q,
        diagnostics=info,
        diagnostics_seconds=diagnostics_seconds,
        feature_period=peak,
        thresholds=dict(volatility=levels[0], band=levels[1]),
        folds=folds,
        stress=checks,
        contrasts=contrasts,
        transfer=transfer,
        allowance=seconds,
        overrun=bool(checks and checks["overrun"])
        or any(c["overrun"] for f in folds for c in f["costs"].values()),
        elapsed=perf_counter() - started,
        scope="Rolling development. Both values are known at each origin. Per-series Holm, descriptive slices. Block symmetry and independence required. Timing allowance is measured, not enforced.",
    )
    seal.encode(report)
    return report


def bind(cmds):
    parser = cmds.add_parser(
        "timecheck",
        help="Test whether lag, spectral and regime effects survive later forecasts",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pilot-only",
        action="store_true",
        help="Use a separate CSV containing only the first two quarters",
    )
    mode.add_argument(
        "--frozen",
        type=Path,
        help="Verify this pilot before evaluating the two later periods",
    )
    parser.add_argument("--expect", help="Retained SHA256 of the pilot report")
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Include aligned seasonal, raw-source and delayed controls with Ridge and boosted trees on later periods",
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    for k in ("tick", "source", "target"):
        parser.add_argument("--" + k, required=True)
    for k in ("horizon", "period"):
        parser.add_argument("--" + k, type=int, required=True)
    parser.add_argument(
        "--i1", action="store_true", help="Both levels independently justified as I(1)"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0,
        help="Report overruns per fit, not a hard timeout",
    )


def main(a):
    import pandas as pd

    names = [a.tick, a.source, a.target]
    if a.output.exists():
        raise ValueError("Choose an unused path for the report")
    if len(set(names)) != 3:
        raise ValueError("Choose three distinct fields")
    before = seal.sha(a.data)
    with a.data.open(encoding="utf-8-sig", newline="") as src:
        header = next(csv.reader(src), [])
    if not all(header.count(k) == 1 for k in names):
        raise ValueError("Missing or repeated field")
    from importlib.metadata import version, PackageNotFoundError

    try:
        extra = version("statsmodels") if a.i1 else None
    except PackageNotFoundError as e:
        raise ValueError("Install ml_system/auto/time-requirements.txt for --i1") from e

    metadata = dict(
        statsmodels=extra,
        adjustment=seal.sha(Path(__file__).parents[1] / "deep_eda/checks.py"),
        columns=names,
        versions=seal.source()["versions"],
        code={
            k.__name__: seal.sha(k.__file__)
            for k in (signals, features, time_eval, time_controls)
        },
        runner=seal.sha(__file__),
    )
    if (a.frozen is None) != (a.expect is None):
        raise ValueError("Supply both --frozen and --expect")
    frozen = None
    if a.frozen:
        payload = a.frozen.read_bytes()
        if sha256(payload).hexdigest() != a.expect:
            raise ValueError("Wrong pilot receipt")
        frozen = json.loads(payload)
        if not isinstance(frozen, dict) or any(
            frozen.get(k) != v for k, v in metadata.items()
        ):
            raise ValueError("Pilot implementation, columns or environment changed")
    data = pd.read_csv(
        a.data,
        usecols=names,
        nrows=200001,
        skip_blank_lines=False,
        float_precision="round_trip",
    )
    report = analyze(
        *(data[k].to_numpy() for k in names),
        period=a.period,
        horizon=a.horizon,
        i1=a.i1,
        stress=a.stress,
        seconds=a.seconds,
        pilot_only=a.pilot_only,
        frozen=frozen,
    )
    if before != seal.sha(a.data):
        raise ValueError("Input changed")
    report.update(input_sha256=before, frozen_receipt=a.expect, **metadata)
    with a.output.open("xb") as f:
        f.write(seal.encode(report))
    print(
        json.dumps(
            dict(
                receipt=seal.sha(a.output),
                later_checks=[
                    k for k, v in report["contrasts"].items() if v["within_series"]
                ],
                stress_checks=[
                    dict(model=t["model"], reference=t["reference"], change=t["change"])
                    for t in (report["stress"] or {}).get("tests", [])
                    if t["both_positive"]
                    and t["p_holm"] is not None
                    and t["p_holm"] <= 0.05
                ],
                scope="Exploratory paired results. Check the original metric and deployment clock separately.",
                transfer={
                    k: v for k, v in report["transfer"].items() if k != "pooled_rmse"
                },
                overrun=report["overrun"],
            )
        )
    )
