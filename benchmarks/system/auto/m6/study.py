"""Freeze rank forecasts before scoring the paper archive and a separate transfer."""

import argparse
from datetime import date, timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto import rank_risk as risk, seal
from ..factor import study as factor

HERE = Path(__file__).parent
PRICES = "48c67aa0976ae63de3a6d7a42228ef374d39221734a433c9391572d01e85b20a"
TEMPLATE = "32c30eaa630088c976e1e9790758ad78bf2242366dbf8cf79ea0b2d8d0864a4b"
START = date(2022, 3, 4)
RULES = ("uniform", "independent", "half_joint", "joint")


def prices(root):
    path = root / "assets_m6.csv"
    template = root / "template.csv"
    if seal.sha(path) != PRICES or seal.sha(template) != TEMPLATE:
        raise ValueError("Wrong price archive or template")
    panel = pd.read_csv(path).pivot(index="date", columns="symbol", values="price")
    panel.index = pd.to_datetime(panel.index, format="%Y/%m/%d").date
    universe = sorted(pd.read_csv(template)["ID"].replace({"FB": "META"}))
    if list(panel.columns) != universe or len(universe) != 100:
        raise ValueError("Unexpected universe")
    return panel.sort_index()


def crypto(root):
    records = json.loads((HERE.parent / "factor/files.json").read_bytes())
    return {
        str(y): factor.read(root, records, y)[:, np.argsort(factor.SYMBOLS), 1]
        for y in factor.YEARS
    }


def predict(levels, i):
    levels = levels[-61:]
    if not np.isfinite(levels).all() or levels.min() <= 0:
        raise ValueError("Missing or nonpositive price")
    x = np.diff(np.log(levels), axis=0)
    return {k: v.tolist() for k, v in risk.forecast(x, seed=5200 + i).items()}


def origin(panel, i):
    day = START + timedelta(days=28 * i)
    prefix = panel.loc[:day]
    if prefix.index[-1] != day:
        raise ValueError("Missing origin")
    levels = prefix.ffill()
    dense = levels[prefix.count(axis=1) >= 90]
    if dense.index[-1] != day:
        raise ValueError("Partial origin")
    return dict(
        day=str(day),
        history=min(60, len(levels) - 1),
        missing=int(prefix.iloc[-1].isna().sum()),
        forecast=predict(levels.to_numpy(), i),
        sensitivity=predict(dense.to_numpy(), i),
    )


def freeze(panel, extra):
    rows = [origin(panel, i) for i in range(12)]
    other = {
        y: [predict(p[: j + 1], i) for i, j in enumerate(range(71, 696, 24))]
        for y, p in extra.items()
    }
    return dict(
        prices=PRICES,
        template=TEMPLATE,
        crypto=other,
        rows=rows,
        protocol=seal.sha(HERE / "PROTOCOL.md"),
        transfer=seal.sha(HERE / "TRANSFER.md"),
        code=seal.sha(Path(risk.__file__)),
    )


def outcomes(panel, i):
    start = START + timedelta(days=28 * i)
    end = start + timedelta(days=28)
    levels = panel.loc[:end].ffill()
    x, y = levels.loc[start].to_numpy(), levels.loc[end].to_numpy()
    return risk.observed((y - x) / x)


def grade(preds, y):
    if set(preds) != set(RULES):
        raise ValueError("Missing forecast")
    scores = {}
    for key in RULES:
        p = np.array(preds[key])
        if not np.allclose(p.sum(0), len(p) / 5, atol=1e-8, rtol=0):
            raise ValueError("Rank capacity violated")
        scores[key] = risk.rps(p, y)
    return scores


def mean_scores(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in RULES}


def contrast(rows, control):
    x = np.array([r[control] - r["half_joint"] for r in rows])
    if len(x) != 12:
        raise ValueError("Need twelve periods")
    start = np.random.default_rng(52).integers(12, size=(10000, 4, 1))
    block = x[(start + np.arange(3)) % 12].mean(axis=(1, 2))
    q = x.reshape(4, 3).sum(1)
    halves = x.reshape(2, 6).mean(1)
    drop = (x.sum() - q) / 9
    return dict(
        gain=float(x.mean()),
        wins=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        worst=float(x.min()),
        worst_round=int(x.argmin() + 1),
        halves=halves.tolist(),
        quarter_sums=q.tolist(),
        omit_quarter=drop.tolist(),
        block95=np.quantile(block, [0.025, 0.975]).tolist(),
        consistent=bool(min(x.mean(), *halves, *drop) > 0),
    )


def audit(panel, extra, lock):
    rows, dense = [], []
    for i, rec in enumerate(lock["rows"]):
        y = outcomes(panel, i)
        scores = grade(rec["forecast"], y)
        rows.append(
            dict(
                round=i + 1,
                day=rec["day"],
                history=rec["history"],
                missing=rec["missing"],
                **scores,
            )
        )
        dense.append(grade(rec["sensitivity"], y))
    months = {}
    for year, p in extra.items():
        scores = []
        for j, forecasts in zip(range(71, 696, 24), lock["crypto"][year], strict=True):
            scores.append(grade(forecasts, risk.observed(p[j + 24] / p[j] - 1)))
        months[year] = mean_scores(scores)
    other = mean_scores(months.values())
    wins = sum(m["uniform"] > m["half_joint"] for m in months.values())
    return dict(
        periods=rows,
        mean=mean_scores(rows),
        dense=mean_scores(dense),
        against_uniform=contrast(rows, "uniform"),
        against_independent=contrast(rows, "independent"),
        crypto=dict(
            periods=months,
            mean=other,
            winning_months=wins,
            consistent=wins >= 3 and other["uniform"] > other["half_joint"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m6", type=Path)
    parser.add_argument("spot", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--audit", metavar="SHA256")
    a = parser.parse_args()
    with threadpool_limits(limits=1):
        panel, extra = prices(a.m6), crypto(a.spot)
        expected = freeze(panel, extra)
        if not a.audit:
            print(seal.save(a.lock, expected))
            return
        lock = seal.load(a.lock, a.audit)
        if expected != lock:
            raise ValueError("Forecast replay differs")
        print(
            seal.encode(dict(receipt=a.audit, **audit(panel, extra, lock))).decode(),
            end="",
        )


if __name__ == "__main__":
    main()
