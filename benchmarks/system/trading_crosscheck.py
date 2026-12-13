"""Independent cash-and-shares audit of C91 and C93–94 from downloaded archives."""
import argparse
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

BASE = Path(__file__).parent


def read_prices(directory, hashes):
    all_prices = {}
    for name, fingerprint in hashes.items():
        raw = (directory / name).read_bytes()
        if sha256(raw).hexdigest() != fingerprint:
            raise ValueError(f"Different archive {name}")
        symbol = name.split("USDT-")[0]
        closes = all_prices.setdefault(symbol, {})
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for row in csv.reader(io.StringIO(z.read(z.namelist()[0]).decode("ascii"))):
                ts = int(row[0])
                d = pd.Timestamp(ts, unit="us" if ts > 10**15 else "ms")
                if d in closes:
                    raise ValueError("Duplicate close")
                closes[d] = float(row[4])
    return pd.DataFrame(all_prices).sort_index()


def cash_path(target, prices, fee):
    """Use physical quantities and bisection independently of weight-space accounting."""
    cash, qty = 1., np.zeros(target.shape[1])
    path = [cash]
    for i, t in enumerate(target):
        spot = prices[i]
        value = cash + qty @ spot
        rate = t / spot
        lo, hi = 0., value
        for _ in range(50):
            mid = (lo + hi) / 2
            total = mid + fee * (np.abs(mid * rate - qty) @ spot)
            if total > value:
                hi = mid
            else:
                lo = mid
        new = rate * mid
        cash -= (new - qty) @ spot + fee * (np.abs(new - qty) @ spot)
        if cash < -1e-10:
            raise ValueError("Unexpected borrowing")
        qty = new
        liquidation = fee if i == len(target) - 1 else 0
        path.append(cash + (qty @ prices[i + 1]) * (1 - liquidation))
    return np.array(path)


def check_portfolios(directory, report):
    p = read_prices(directory, report["inputs"])[report["assets"]]
    ann = p.pct_change(fill_method=None).rolling(30).std(ddof=1) * np.sqrt(365)
    trend = (p > p.rolling(50).mean()).astype(float) / 6
    cap = (.4 / ann).clip(upper=1) / 6
    inv = 1 / ann
    winners = p.pct_change(21, fill_method=None).rank(axis=1, ascending=False, method="first")
    losers = p.pct_change(7, fill_method=None).rank(axis=1, method="first")
    targets = dict(momentum=(winners <= 2).astype(float) / 2, reversal=(losers <= 2).astype(float) / 2,
                   cap=cap, trend=trend, trend_cap=6 * cap * trend,
                   inverse_vol=inv.div(inv.sum(axis=1), axis=0), static=trend * 0 + 1 / 9,
                   timing=(trend * 0).add(cap.mean(axis=1), axis=0))
    discrepancies = []
    for span in report.get("windows", [report]):
        start, end = datetime.fromisoformat(span["start"]), datetime.fromisoformat(span["end"])
        prices = p.loc[start - timedelta(days=1):end].to_numpy()
        for lag, fee in ((1, 10), (2, 25)):
            summary = span["scenarios"][f"lag{lag}_{fee}bp"]
            for key, raw in targets.items():
                if key not in summary:
                    continue
                target = raw.shift(lag + 1).loc[start:end].to_numpy()
                path = cash_path(target, prices, fee / 10000)
                discrepancies.append(abs(path[-1] - 1 - summary[key]["compounded"]))
                dd = max(1 - path / np.maximum.accumulate(path))
                discrepancies.append(abs(dd - summary[key]["max_drawdown"]))
                if "matched_compounded" in summary[key]:
                    uniform = np.repeat(target.mean(axis=1)[:, None], 6, axis=1)
                    matched = cash_path(uniform, prices, fee / 10000)
                    discrepancies.append(abs(matched[-1] - 1 - summary[key]["matched_compounded"]))
    return discrepancies


def check(directory):
    errors = []
    for folder, study in (("long", 93), ("timing", 94)):
        report = json.loads((BASE / f"trading-c{study}-results.json").read_bytes())
        errors.extend(check_portfolios(directory / folder, report))
    if len(errors) != 60 or not np.isfinite(errors).all() or max(errors) > 1e-9:
        raise ValueError("Portfolio reconstruction mismatch")
    receipt = json.loads((BASE / "trading-c91.json").read_bytes())
    prices = read_prices(directory / "panel", receipt["inputs"])
    scores = json.loads((BASE / "trading-c91-results.json").read_bytes())["scoring"]
    for key, record in scores.items():
        losses = []
        for i, r in enumerate(receipt["rounds"]):
            d = datetime(2026, 6, 2) + timedelta(days=10 * i)
            outcome = (prices.loc[d + timedelta(days=7)] > prices.loc[d]).astype(int)
            losses.extend((pd.Series(r["p"][key]) - outcome) ** 2)
        if len(losses) != 108 or not np.isclose(np.mean(losses), record["brier"], rtol=0, atol=1e-12):
            raise ValueError("Brier reconstruction mismatch")
    return dict(brier=len(scores), checks=len(errors), max_abs_error=max(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="Parent of panel, long and timing archive directories")
    print(json.dumps(check(cli.parse_args().work)))
