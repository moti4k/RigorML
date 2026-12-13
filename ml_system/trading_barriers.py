"""Replay finite-lived resting limits with daily UTC bars. No live execution."""
from collections import Counter
from datetime import datetime, time, timedelta, timezone
from statistics import mean

from .trading_panel import number, utc


def day_open(d):
    return datetime.combine(d, time.min, timezone.utc)


def candles(data, cutoff):
    result = {}
    for symbol, history in data.items():
        seen = {}
        for bar in history:
            t = utc(bar["start"])
            if (t != day_open(t.date()) or t + timedelta(days=1) > cutoff
                    or (seen and t <= next(reversed(seen)))):
                raise ValueError(f"{symbol} requires ordered completed UTC days")
            o, h, low, c = [number(bar[k]) for k in ("open", "high", "low", "close")]
            if not (0 < low <= min(o, c) <= max(o, c) <= h):
                raise ValueError(f"Bad OHLC for {symbol} on {t}")
            seen[t] = o, h, low, c
        result[symbol] = seen
    return result


def trace(days, side, entry, stop, target, fee):
    """Normalize direction so preferred prices are high. Record every feasible exit."""
    sign = 1 if side == "long" else -1
    e, s, t = sign * entry, sign * stop, sign * target
    exits = []
    filled = None
    alternatives = []

    def exit_at(kind, px, when):
        gross = (px - paid) / abs(paid)
        net = gross - fee * (1 + abs(px / paid))
        alternatives.append(dict(status=kind, day=when.date().isoformat(),
                                 price=px * sign, net=net))
        exits.append(int(kind == "target"))

    for when, (o, h, low, c) in days:
        o, c = sign * o, sign * c
        hi, lo = max(sign * h, sign * low), min(sign * h, sign * low)
        touched_after_open = False
        if filled is None:
            if lo > e:
                continue
            filled = when.date().isoformat()
            paid = min(o, e)
            touched_after_open = o > e
        # A gap through the stop exits at the open. An already resting target
        # is credited at its limit. Ignore any pre-entry target at the open.
        if o <= s:
            exit_at("stop", o, when)
            break
        if not touched_after_open and o >= t:
            exit_at("target", t, when)
            break
        if hi >= t:
            exit_at("target", t, when)
        if lo <= s:
            # Even if the low crossed the stop, the price could have visited
            # entry, then target, then low. Two canonical OHLC paths miss it.
            exit_at("stop", s, when)
            break
        if hi >= t and (not touched_after_open or c >= t):
            break
        # If the high preceded a touch from above, also carry the live
        # branch to the next day. Closing through target rules it out.
    else:
        if filled is None:
            return dict(status="unfilled", entry_day=None, exits=[], net=[0, 0],
                        target_bounds=[0, 0])
        exit_at("expiry", c, when)
    values = [a["net"] for a in alternatives]
    return dict(status="ambiguous" if len(alternatives) > 1 else alternatives[0]["status"],
                entry_day=filled, fill=paid * sign, exits=alternatives,
                net=[min(values), max(values)], target_bounds=[min(exits), max(exits)])


def resolve(call, history, cutoff, fee):
    start = utc(call["start"])
    decision = utc(call["decision"])
    horizon = call["days"]
    if (start != day_open(start.date()) or not utc(call["available"]) <= decision < start
            or type(horizon) is not int or not 1 <= horizon <= 3660):
        raise ValueError("Check timestamps and horizon in whole UTC days")
    side = call["side"]
    entry, stop, target = [number(call[k]) for k in ("entry", "stop", "target")]
    if not ((side == "long" and 0 < stop < entry < target)
            or (side == "short" and 0 < target < entry < stop)):
        raise ValueError("Invalid side or barrier levels")
    probability = number(call["p_target"], 0, 1)
    if start + timedelta(days=horizon) > cutoff:
        return dict(status="censored")
    slots = [start + timedelta(days=i) for i in range(horizon)]
    if not all(t in history for t in slots):
        raise ValueError(f"Missing completed daily bars for {call['id']}")
    out = trace([(t, history[t]) for t in slots], side, entry, stop, target, fee)
    out["brier"] = sorted((probability - y) ** 2 for y in out["target_bounds"])
    return out


def evaluate(ledger):
    cutoff = utc(ledger["through"])
    prices = candles(ledger["bars"], cutoff)
    fee = number(ledger["cost_bp"], 0, 9999) / 10000
    calls = ledger["calls"]
    if not calls:
        raise ValueError("No calls")
    records = {}
    for call in calls:
        k = call["id"]
        if not isinstance(k, str) or not k.strip() or k in records:
            raise ValueError("Missing or repeated call ID")
        records[k] = resolve(call, prices[call["symbol"]], cutoff, fee)
    mature = [r for r in records.values() if r["status"] != "censored"]

    def bounds(name):
        return [mean(r[name][i] for r in mature) for i in (0, 1)] if mature else None

    return dict(calls=len(calls), mature=len(mature), filled=sum(r["entry_day"] is not None for r in mature),
                statuses=dict(Counter(r["status"] for r in records.values())),
                certain_targets=sum(r["target_bounds"][0] for r in mature),
                possible_targets=sum(r["target_bounds"][1] for r in mature),
                ambiguous_outcomes=sum(r["target_bounds"] == [0, 1] for r in mature),
                target_rate=bounds("target_bounds"), brier=bounds("brier"),
                mean_return_per_call=bounds("net"), records=records)
