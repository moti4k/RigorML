"""C93. Reproduce the six-rule transfer test on checked daily spot archives."""
import argparse
from datetime import date
import json
from pathlib import Path

from .spot_archive import SYMBOLS, candles, retrieve
from .trading_panel import BASE, save

RESULTS = BASE / "trading-c93-results.json"


def names():
    for a in SYMBOLS:
        for year in range(2021, 2026):
            for month in range(10 if year == 2021 else 1, 13):
                yield a, month, f"{a}USDT-1d-{year}-{month:02d}.zip"


def replay(base):
    from ml_system.trading_rules import evaluate
    source, hashes = candles(base, names())
    dates = sorted(source[SYMBOLS[0]])
    prices = [[source[a][d][3] for a in SYMBOLS] for d in dates]
    report, pairs = evaluate(dates, list(SYMBOLS), prices, date(2022, 1, 1))
    return dict(**report, inputs=hashes, daily_excess=pairs)


def verify():
    from ml_system.trading_rules import screen
    report = json.loads(RESULTS.read_bytes())
    pairs = report["daily_excess"]
    if (set(report["inputs"]) != {f for _, _, f in names()} or len(pairs) != 6
            or any(len(v) != 1461 for v in pairs.values())
            or screen(report, pairs) != report["family"]):
        raise ValueError("Family screen mismatch")
    for a, record in report["family"].items():
        if abs(report["scenarios"]["lag1_10bp"][a]["excess_bp"] - record["mean_bp"]) > 1e-10:
            raise ValueError("Published mean disagrees with the paired series")
    return report["family"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--download", action="store_true", help="Fetch 306 archives and checksum files")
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
    print(json.dumps(result["family"], indent=2))
