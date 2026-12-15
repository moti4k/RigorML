"""One step ahead on observation indices. No external API or calendar reconstruction."""

import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.auto.seasonal import transport

P = 168
FIT = slice(6 * P, 36 * P)
DEV = slice(36 * P, 44 * P)
TEST = slice(44 * P, 52 * P)
CONTROL = ["level", "adjusted", "carry", "mean", "linear"]
EXTRA = ["product", "single", "double"]


def available(block, delay):
    """The last known label at decision b is y[b-delay]."""
    if type(delay) is not int or not 1 <= delay <= P:
        raise ValueError("Invalid publication delay")
    return slice(block.start, block.stop - delay + 1)


def signals(y, delay):
    a = transport(np.arange(len(y)), y, period=P, delay=delay)
    level = np.log1p(a.level)
    adjusted = np.log1p((a.level + a.transport).clip(lower=0))
    carry = np.log1p((a.level + a.residual).clip(lower=0))
    obs = pd.Series(np.log1p(y))
    spread = np.column_stack([obs.shift(P * k) for k in range(1, 5)]).std(axis=1)
    surprise = (obs - level).abs().shift(delay).rolling(24).mean()
    return np.column_stack(
        [
            level,
            adjusted,
            carry,
            (level + adjusted) / 2,
            adjusted - level,
            spread,
            surprise,
        ]
    )


def forecasts(y, delay):
    matrix = signals(y, delay)
    assert np.isfinite(matrix[6 * P :]).all()
    preds = dict(zip(CONTROL[:4], matrix[:, :4].T))
    x = matrix[:, 3:]
    fit = available(FIT, delay)
    scale = x[fit].std(axis=0)
    z = ((x - x[fit].mean(axis=0)) / np.where(scale > 0, scale, 1)).clip(-8, 8)
    d, s, v = z[:, 1:].T
    product = np.clip(d * s, -8, 8)
    single = product / (1 + s * s)
    double = single / (1 + v * v)
    linear = np.column_stack([np.ones(len(y)), z])
    target = np.log1p(y[fit]) - preds["mean"][fit]
    for name, col in zip(["linear", *EXTRA], [None, product, single, double]):
        features = linear if col is None else np.column_stack([linear, col])
        w = np.linalg.lstsq(features[fit], target, rcond=1e-8)[0]
        preds[name] = np.maximum(0, preds["mean"] + features @ w)
    return preds


def evaluate(y, delay, verify):
    preds = forecasts(y, delay)
    if verify:
        for i in [44 * P, 49 * P + 6]:
            altered = y.copy()
            altered[i - delay + 1 :] += 12345
            new = forecasts(altered, delay)
            for name in preds:
                np.testing.assert_array_equal(
                    preds[name][TEST.start : i + 1], new[name][TEST.start : i + 1]
                )

    def scores(block):
        return {
            k: float(np.mean((p[block] - np.log1p(y[block])) ** 2) ** 0.5)
            for k, p in preds.items()
        }

    dev = scores(available(DEV, delay))
    fixed = min(CONTROL, key=dev.get)
    search = min(CONTROL + EXTRA, key=dev.get)
    return dict(
        control=fixed,
        search=search,
        dev=dev,
        test=scores(TEST),
        means=[float(y[sl].mean()) for sl in [DEV, TEST]],
    )


def summarize(rows):
    by_name = {}
    ok = [r for r in rows if r["test"]["linear"] > 0]
    for name in CONTROL + EXTRA + ["policy"]:

        def scores(r):
            if name == "policy":
                return r["test"][r["search"]], r["test"][r["control"]]
            return r["test"][name], r["test"]["linear"]

        pairs = np.asarray([scores(r) for r in ok if scores(r)[1] > 0])
        delta = 100 * (1 - pairs[:, 0] / pairs[:, 1])
        by_name[name] = dict(
            mean=float(delta.mean()),
            median=float(np.median(delta)),
            wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            losses=int((delta < 0).sum()),
        )
    return dict(
        n=len(rows),
        different=sum(r["control"] != r["search"] for r in rows),
        comparisons=by_name,
        median_counts=[float(v) for v in np.median([r["means"] for r in rows], axis=0)],
        median_linear=[
            float(np.median([r[k]["linear"] for r in rows])) for k in ("dev", "test")
        ],
    )


def main():
    before = time.monotonic()
    path = Path("counts.zip")
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "6e81cb8cad43650e7e0f754a1103fc75c960e03387bae9b91146aa3241c9aa50"
    ):
        raise ValueError("Unexpected archive digest")
    text = ZipFile(path).read("pedestrian_counts_dataset.tsf").decode("cp1252")
    seen = set()
    results = {1: {}, 24: {}}
    excluded = []
    for line in text.split("@data")[1].strip().splitlines():
        key, start, raw = line.split(":")
        y = np.fromstring(raw, sep=",")[-52 * P :]
        assert (
            len(y) == min(52 * P, raw.count(",") + 1)
            and np.isfinite(y).all()
            and y.min() >= 0
        )
        digest = hashlib.sha256(y.tobytes()).hexdigest()
        if len(y) < 52 * P or digest in seen:
            excluded.append(key)
            continue
        seen.add(digest)
        for delay, rows in results.items():
            rows[key] = evaluate(y, delay, not rows)
    summary = {d: summarize(list(rows.values())) for d, rows in results.items()}
    Path("results.json").write_text(
        json.dumps(dict(summary=summary, excluded=excluded, series=results), indent=2)
    )
    print("excluded", excluded, "seconds", time.monotonic() - before)
    for d, r in summary.items():
        print(d, r["n"], r["different"], r["median_counts"], r["median_linear"])
        print(r["comparisons"]["double"], r["comparisons"]["policy"])


if __name__ == "__main__":
    main()
