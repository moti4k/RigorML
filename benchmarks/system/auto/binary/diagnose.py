"""Perturb unavailable records in each matched window without changing its forecasts."""

import json
from pathlib import Path
from .evaluate import assemble, epoch, forecasts
from .fetch import groups


def diagnose(root):
    days, _, _ = assemble(root)
    pairs = nonbinary = only_nonbinary = multiple = binary = 0

    def read(stem):
        return json.loads((root / (stem + ".json")).read_bytes())

    for day, rows in days.items():
        tickers = {
            epoch(x["open_time"]): x["ticker"] for x in read("k-" + day)["markets"]
        }
        approved = {r["t"]: r for r in rows}
        for key, times in groups(day):
            if not approved.keys() & set(times):
                continue
            candles = {
                e["market_ticker"]: e["candlesticks"]
                for e in read("c-" + key)["markets"]
            }
            for t in times:
                if t not in approved:
                    continue
                original = {z: approved[t][z] for z in ("k", "p", "fresh")}
                k = candles[tickers[t]]
                h = read("h-" + str(t))
                zero = [
                    float(v["price"]) for v in h["data"] if v["resolution_seconds"] == 0
                ]
                has_binary = any(x in (0, 1) for x in zero)
                nonbinary += sum(x not in (0, 1) for x in zero)
                binary += has_binary
                only_nonbinary += bool(zero) and not has_binary
                multiple += len(zero) > 1
                for v in h["data"]:
                    if v["resolution_seconds"] == 0 or v["timestamp"] > t + 300:
                        v["price"] = 1 - float(v["price"])
                h["data"].append(
                    dict(timestamp=t + 300, price=0.85, resolution_seconds=0)
                )
                for seconds in (600, 300):
                    for v in k:
                        if v["end_period_ts"] > t + seconds:
                            v["yes_bid"]["close_dollars"] = "0.77"
                            v["yes_ask"]["close_dollars"] = "0.78"
                    updated = forecasts(k, h, t)
                    if seconds == 600 and updated != original:
                        raise ValueError("A future record changed a forecast")
                    if seconds == 300 and any(
                        updated[x] != original[x] for x in ("k", "p")
                    ):
                        raise ValueError("Later candles changed a primary forecast")
                pairs += 1
    if sum(map(len, days.values())) != pairs:
        raise ValueError("Some pairs were not tested")
    return dict(
        unchanged_pairs=pairs,
        any_binary_zero=binary,
        only_nonbinary_zero=only_nonbinary,
        multiple_zero=multiple,
        nonbinary_zero_records=nonbinary,
    )


if __name__ == "__main__":
    print(json.dumps(diagnose(Path("raw")), indent=2))
