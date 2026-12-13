"""C92 accounting counterfactual on the pinned C91 monthly inputs."""
import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path

from ml_system.trading_barriers import day_open, evaluate
from .spot_archive import SYMBOLS, candles
from .trading_panel import BASE, DATES, RECEIPT, names, save

RESULTS = BASE / "trading-c92-results.json"


def audit(base):
    data, hashes = candles(base, names())
    if hashes != json.loads(RECEIPT.read_bytes())["inputs"]:
        raise ValueError("The study uses C91 data only")
    bars = {a: [dict(start=day_open(d).isoformat(), open=o, high=h, low=low, close=c)
                for d, (o, h, low, c, _) in seq.items()] for a, seq in data.items()}
    terms, naive = [], {}
    for d in DATES:
        end = day_open(d) + timedelta(days=1)
        for a in SYMBOLS:
            entry = 0.98 * data[a][d][3]
            k = f"{d}/{a}"
            stop, target = entry * 0.96, entry * 1.04
            terms.append(dict(id=k, available=end.isoformat(), decision=(end + timedelta(minutes=15)).isoformat(),
                              start=(end + timedelta(days=1)).isoformat(), days=7, symbol=a, p_target=0.5,
                              side="long", entry=entry, stop=stop, target=target))
            naive[k] = "open"
            for step in range(2, 9):
                _, h, low, _, _ = data[a][d + timedelta(days=step)]
                if low <= stop or h >= target:
                    naive[k] = "stop" if low <= stop else "target"
                    break
    report = evaluate(dict(through="2026-12-01T00:00:00Z", cost_bp=10, bars=bars, calls=terms))
    records = report.pop("records")
    report["naive"] = dict(Counter(naive.values()))
    report["transition"] = dict(Counter(f"{v} to {records[k]['status']}" for k, v in naive.items()))
    report["cases"] = {k: [naive[k], row["status"], *row["target_bounds"]] for k, row in records.items()}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = audit(args.work)
    if args.check:
        if result != json.loads(RESULTS.read_bytes()):
            raise ValueError("Replay mismatch")
    else:
        save(args.work / RESULTS.name, result)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))
