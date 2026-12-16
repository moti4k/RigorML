"""One forecast per scheduled window, with separate settlement labels."""

from collections import Counter
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from ml_system.trading_history import midpoint, prices
from .fetch import DATES, groups, slug


def epoch(value):
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.microsecond:
        raise ValueError("Expected an exact timezone-aware whole second")
    return int(stamp.timestamp())


def indexed(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError("Duplicate market key")
        result[k] = row
    return result


def metadata(k, p, t):
    if (
        epoch(k["open_time"]) != t
        or epoch(k["close_time"]) != t + 900
        or epoch(p["eventStartTime"]) != t
        or epoch(p["endDate"]) != t + 900
        or p["slug"] != slug(t)
        or not k["ticker"].startswith("KXBTC15M-")
    ):
        return "window"
    if not all(x in k["rules_primary"] for x in ("sixty seconds", "BRTI", "at least")):
        return "kalshi_rule"
    if not all(
        x in p["description"]
        for x in ("Bitcoin", "Chainlink", "greater than or equal", "TWAP")
    ):
        return "polymarket_rule"
    statuses = {
        p[key] for key in ("umaResolutionStatus", "resolutionStatus") if p.get(key)
    }
    if not (
        k["status"] == "finalized"
        and k["result"] in ("yes", "no")
        and p["closed"] is True
        and statuses == {"resolved"}
    ):
        return "unresolved"
    return None


def labels(k, p):
    names = json.loads(p["outcomes"])
    payouts = list(map(float, json.loads(p["outcomePrices"])))
    if sorted(names) != ["Down", "Up"] or sorted(payouts) != [0, 1]:
        raise ValueError("Nonbinary settlement")
    actual = int(k["result"] == "yes")
    if float(k["settlement_value_dollars"]) != actual:
        raise ValueError("Inconsistent Kalshi payout")
    return actual, int(payouts[names.index("Up")])


def forecasts(candles, history, t):
    observed = prices(history, start=t, cutoff=t + 630, width=300)
    p = next((x["price"] for x in observed if x["timestamp"] == t + 300), None)
    k = midpoint(candles, t + 300)
    fresh = midpoint(candles, t + 600)
    if p is None or not 0 < p < 1:
        return "polymarket_price"
    if k is None:
        return "kalshi_quote"
    return dict(k=k, p=p, fresh=fresh)


def assemble(root):
    days = {}
    exclusions = {}
    rules = Counter()
    for day in DATES:

        def read(name):
            return json.loads((root / (name + ".json")).read_bytes())

        page = read("k-" + day)
        if page.get("cursor"):
            raise ValueError("Incomplete metadata")
        contracts = indexed(page["markets"], lambda m: epoch(m["open_time"]))
        rows = []
        excluded = Counter()
        for group, keys in groups(day):
            candlesticks = (
                indexed(read("c-" + group)["markets"], lambda m: m["market_ticker"])
                if any(t in contracts for t in keys)
                else {}
            )
            poly = indexed(read("p-" + group), lambda m: m["slug"])
            for t in keys:
                if t not in contracts or slug(t) not in poly:
                    excluded[
                        "kalshi_missing" if t not in contracts else "polymarket_missing"
                    ] += 1
                    continue
                k, p = contracts[t], poly[slug(t)]
                error = metadata(k, p, t)
                if error:
                    excluded[error] += 1
                    continue
                rules[sha256(p["description"].encode()).hexdigest()] += 1
                candles = candlesticks.get(k["ticker"], {}).get("candlesticks", [])
                values = forecasts(candles, read("h-" + str(t)), t)
                if isinstance(values, str):
                    excluded[values] += 1
                    continue
                ky, py = labels(k, p)
                rows.append(dict(t=t, ky=ky, py=py, **values))
        if sum(excluded.values()) + len(rows) != 48:
            raise ValueError("Lost scheduled pairs")
        days[day] = rows
        exclusions[day] = dict(excluded)
    return days, exclusions, dict(rules)


def metrics(rows, venue, newer=False):
    if not rows:
        return None
    k = np.array([r["fresh" if newer else "k"] for r in rows], dtype=float)
    p = np.array([r["p"] for r in rows])
    a, b = (k, p) if venue == "k" else (p, k)
    y = np.array([r[venue + "y"] for r in rows])
    if not np.isfinite(k).all():
        raise ValueError("Missing later quotes in freshness control")
    forecasts = {
        "own": a,
        "blend": (a + b) / 2,
        "other": b,
        "neutral": 0.5,
        "shrink": 0.9 * a + 0.05,
    }
    losses = {key: float(np.mean((v - y) ** 2)) for key, v in forecasts.items()}
    return dict(n=len(rows), brier=losses, gain=losses["own"] - losses["blend"])


def review(days, venue):
    daily = {day: metrics(rows, venue) for day, rows in days.items()}
    all_rows = [r for rows in days.values() for r in rows]
    if not all_rows:
        raise ValueError("No matching windows")
    stat = metrics(all_rows, venue)
    half = len(days) // 2
    halves = [
        metrics([r for rows in block for r in rows], venue)
        for block in (list(days.values())[:half], list(days.values())[half:])
    ]
    interval = None
    if all(daily.values()):
        index = np.random.default_rng(3601).integers(len(days), size=(10000, len(days)))
        n = np.array([v["n"] for v in daily.values()])
        sums = np.array([v["gain"] for v in daily.values()]) * n
        boot = sums[index].sum(axis=1) / n[index].sum(axis=1)
        interval = np.quantile(boot, [0.025, 0.975]).tolist()
    lead = bool(
        len(all_rows) >= 0.90 * 48 * len(days)
        and interval
        and interval[0] > 0
        and all(h["gain"] > 0 for h in halves)
    )
    common = [r for r in all_rows if r["fresh"] is not None]
    return dict(
        primary=stat,
        daily=daily,
        halves=halves,
        interval=interval,
        replication_lead=lead,
        days_better=sum(1 for v in daily.values() if v and v["gain"] > 0),
        days_worse=sum(1 for v in daily.values() if v and v["gain"] < 0),
        common_early=metrics(common, venue),
        common_later=metrics(common, venue, True),
        disagreement=metrics([r for r in all_rows if r["ky"] != r["py"]], venue),
        agreement=metrics([r for r in all_rows if r["ky"] == r["py"]], venue),
    )


def report(root):
    days, excluded, rules = assemble(root)
    return dict(
        requested=48 * len(days),
        excluded=excluded,
        polymarket_rule_hashes=rules,
        paired_sha256=sha256(
            json.dumps(days, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        kalshi=review(days, "k"),
        polymarket=review(days, "p"),
    )


if __name__ == "__main__":
    result = report(Path("raw"))
    Path("report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for venue in ("kalshi", "polymarket"):
        r = result[venue]
        print(venue, r["primary"], r["interval"], r["replication_lead"])
