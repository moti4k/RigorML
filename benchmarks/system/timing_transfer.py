"""C94. Frozen volatility timing, separate basket, same shared-market caveat."""
import argparse
from datetime import date
import json
from math import fsum, log1p
from pathlib import Path

from ml_system.trading_rules import check, rules, simulate, summarize, simultaneous
from .spot_archive import candles, retrieve
from .trading_panel import BASE, save

RESULTS = BASE / "trading-c94-results.json"
BASKET = ("ADA", "DOGE", "LINK", "DOT", "BCH", "TRX")


def names():
    for a in BASKET:
        for year in range(2021, 2027):
            for m in range(10 if year == 2021 else 1, 12 if year == 2026 else 13):
                yield a, m, f"{a}USDT-1d-{year}-{m:02d}.zip"


def screen(window):
    gains = window["daily_log_excess"]
    stats = simultaneous({"timing": gains})["timing"]
    base = window["scenarios"]["lag1_10bp"]
    stress = window["scenarios"]["lag2_25bp"]
    stats["stressed_bp"] = stress["log_excess_bp"]
    stats["passed"] = (stats["lower95_bp"] > 0 and stats["stressed_bp"] > 0
                       and base["timing"]["max_drawdown"] <= base["static"]["max_drawdown"])
    return stats


def evaluate(dates, prices, start, end):
    first = check(dates, BASKET, prices, start)
    steps = range(first, dates.index(end) + 1)
    n = len(BASKET)
    moves = [[x / y for x, y in zip(prices[i], prices[i - 1], strict=True)] for i in steps]
    out = dict(start=start.isoformat(), end=end.isoformat(), scenarios={})
    for lag in (1, 2):
        cap = [rules(prices[i - lag - 50:i - lag], BASKET)["cap"] for i in steps]
        timing = [[fsum(w) / n] * n for w in cap]
        mean_share = fsum(map(fsum, cap)) / len(steps)
        schedules = dict(timing=timing, cap=cap, static=[[2 / 3 / n] * n] * len(steps),
                         full=[[1 / n] * n] * len(steps),
                         hindsight_only=[[mean_share / n] * n] * len(steps))
        for cost in (0, 10, 25):
            table = dict(target_exposure=mean_share)
            out["scenarios"][f"lag{lag}_{cost}bp"] = table
            daily = {}
            for arm, targets in schedules.items():
                daily[arm], turn = simulate(targets, moves, cost)
                table[arm] = dict(**summarize(daily[arm]), turnover=turn)
            delta = [log1p(x) - log1p(y) for x, y in zip(daily["timing"], daily["static"], strict=True)]
            table["log_excess_bp"] = fsum(delta) * 10000 / len(delta)
            if lag == 1 and cost == 10:
                out["daily_log_excess"] = delta
    out["screen"] = screen(out)
    return out


def replay(base):
    source, hashes = candles(base, names())
    dates = sorted(source[BASKET[0]])
    prices = [[source[a][d][3] for a in BASKET] for d in dates]
    return dict(assets=list(BASKET), inputs=hashes, windows=[
        evaluate(dates, prices, date(2022, 1, 1), date(2025, 12, 31)),
        evaluate(dates, prices, date(2026, 1, 1), date(2026, 11, 30)),
    ])


def verify():
    receipt = json.loads(RESULTS.read_bytes())
    if (receipt["assets"] != list(BASKET) or set(receipt["inputs"]) != {f for _, _, f in names()}
            or [len(w["daily_log_excess"]) for w in receipt["windows"]] != [1461, 334]):
        raise ValueError("Basket coverage mismatch")
    checks = [screen(w) for w in receipt["windows"]]
    if checks != [w["screen"] for w in receipt["windows"]]:
        raise ValueError("Timing screen mismatch")
    return checks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--download", action="store_true", help="Fetch 372 archives and checksum files")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.download:
        retrieve(args.work, names())
    result = replay(args.work)
    if args.check:
        if result != json.loads(RESULTS.read_bytes()):
            raise ValueError("Replay mismatch")
    else:
        save(args.work / RESULTS.name, result)
    print(json.dumps([w["screen"] for w in result["windows"]], indent=2))
