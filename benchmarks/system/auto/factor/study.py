"""Offline diagnostic on a frozen, survivor-conditioned panel. No external code is run."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .fetch import SYMBOLS, YEARS

MODES = ("cross", "trailing", "invalid_future")
COSTS = (0, 5, 15)


def read(root, records, year):
    prices = []
    scale = 1000000 if year >= 2025 else 1000
    start = int(pd.Timestamp(f"{year}-09-01", tz="UTC").timestamp())
    times = (start + np.arange(720) * 3600) * scale
    for name in SYMBOLS:
        key = f"{name}USDT-1h-{year}-09.zip"
        data = (root / key).read_bytes()
        if sha256(data).hexdigest() != records[key]["sha256"]:
            raise ValueError(f"Digest mismatch for {key}")
        with ZipFile(BytesIO(data)) as book:
            with book.open(key[:-4] + ".csv") as csv:
                df = pd.read_csv(csv, header=None)
        if not np.array_equal(df[0].values, times) or not np.array_equal(
            df[6].values, times + 3600 * scale - 1
        ):
            raise ValueError(f"Irregular grid in {key}")
        px = df[[1, 4, 5]].to_numpy(dtype=float)
        if not np.isfinite(px).all() or px.min() <= 0:
            raise ValueError(f"Unavailable open, close or volume in {key}")
        prices.append(px)
    return np.stack(prices, axis=1)


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def correlation(x, y):
    a, b = center(x), center(y)
    norm = np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
    return np.divide(
        (a * b).sum(axis=-1), norm, out=np.zeros_like(norm), where=norm > 0
    )


def ranks(x, mode):
    f = pd.DataFrame(x)
    if mode == "cross":
        return f.rank(axis=1).to_numpy()
    if mode == "trailing":
        return f.rolling(24).rank().to_numpy()
    if mode == "invalid_future":
        return f.rank(axis=0).to_numpy()
    raise ValueError("Unknown rank axis")


def signal(panel, mode, alpha):
    o, c, v = panel.transpose(2, 0, 1)
    if alpha == 2:
        x = np.log(v)
        x = np.vstack([np.full_like(x[:2], np.nan), x[2:] - x[:-2]])
        y = c / o - 1
        length = 6
    elif alpha == 3:
        x, y, length = o, v, 10
    else:
        raise ValueError("Unknown formula")

    def windows(z):
        return np.lib.stride_tricks.sliding_window_view(ranks(z, mode), length, axis=0)

    out = np.full_like(o, np.nan, dtype=float)
    out[length - 1 :] = -correlation(windows(x), windows(y))
    return out


def performance(weights, returns):
    gross = (weights * returns).sum(axis=1)
    post = weights * (1 + returns) / (1 + gross[:, None])
    turnover = (
        np.abs(weights[0]).sum()
        + np.abs(post[:-1] - weights[1:]).sum()
        + np.abs(post[-1]).sum()
    )
    return dict(
        one_way_volume_per_hour=float(turnover / len(gross)),
        bps={
            str(c): float(gross.mean() * 1e4 - c * turnover / len(gross)) for c in COSTS
        },
    )


def evaluate(panel):
    if panel.shape != (720, 10, 3):
        raise ValueError("Expected a complete monthly panel")
    altered = panel.copy()
    altered[360:] *= np.random.default_rng(20261216).uniform(
        0.5, 2, size=panel[360:].shape
    )
    returns = panel[39:, :, 0] / panel[38:-1, :, 0] - 1
    equal = performance(np.full_like(returns, 1 / 10), returns)
    result = dict(equal=equal, cash_bps=0, strategies={}, invalid_control={})
    for alpha in (2, 3):
        for mode in MODES:
            f = signal(panel, mode, alpha)
            alt = signal(altered, mode, alpha)
            prefix = f[36:360]
            changes = int(np.count_nonzero(np.abs(prefix - alt[36:360]) > 1e-12))
            if mode == "invalid_future":
                if not changes:
                    raise ValueError("Future control undetected")
                result["invalid_control"][str(alpha)] = changes
                continue
            if changes or not np.isfinite(f[36:]).all():
                raise ValueError("Invalid signal or future dependence")
            score = f[36:-3]
            ic = correlation(ranks(score, "cross"), ranks(returns, "cross"))
            order = np.argsort(-score, axis=1, kind="stable")
            w = np.zeros_like(score)
            np.put_along_axis(w, order[:, :3], 1 / 3, axis=1)
            p = performance(w, returns)
            p.update(
                ic=float(ic.mean()),
                changed=changes,
                excess5=p["bps"]["5"] - equal["bps"]["5"],
            )
            result["strategies"][f"{alpha}_{mode}"] = p
    return result


def summarize(rows):
    result = {}
    for key in rows[0]["strategies"]:
        items = [r["strategies"][key] for r in rows]
        ic = np.array([i["ic"] for i in items])
        excess = np.array([i["excess5"] for i in items])
        count = int(((ic > 0) & (excess > 0)).sum())
        result[key] = dict(
            ic=float(ic.mean()),
            excess5=float(excess.mean()),
            positive_months=count,
            replicate=bool(count >= 3 and ic.mean() > 0 and excess.mean() > 0),
            bps={
                str(c): float(np.mean([x["bps"][str(c)] for x in items])) for c in COSTS
            },
        )
    return result


if __name__ == "__main__":
    records = json.loads(Path(__file__).with_name("files.json").read_bytes())
    months = {year: evaluate(read(Path("raw"), records, year)) for year in YEARS}
    report = dict(months=months, summary=summarize(list(months.values())))
    Path("summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["summary"])
