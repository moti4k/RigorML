"""Audit funding over a fixed-quantity holding interval on an hourly mark grid."""

import math

HOUR = 3600000


def _positive_number(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite mark")
    return value


def long_mark(marks, payments, start, stop, *, haircut=0.0):
    """Integer UTC ms, marks keyed by hour. Payments in (start, stop].

    Each payment is (timestamp, interval_hours, signed_rate). Require evidence
    of coverage at both ends. Return funding as a debit per initial notional.
    At a boundary request a second estimate using the actual position clock.
    """
    if not 0 <= haircut < 1 or start >= stop or start % HOUR or stop % HOUR:
        raise ValueError("Need ordered hourly endpoints and a fractional haircut")
    if any(t not in marks for t in range(start, stop + 1, HOUR)):
        raise ValueError("Missing marks during holding window")
    base = _positive_number(marks[start])
    last = _positive_number(marks[stop])
    price = last * (1 - haircut) / base - 1
    paid = []
    ambiguous = 0
    offset = 0
    prev = None
    interval = None
    for t, hours, rate in payments:
        if not math.isfinite(rate) or not math.isfinite(hours) or hours <= 0:
            raise ValueError("Invalid funding event")
        if prev is not None and t <= prev:
            raise ValueError("Duplicate or unordered funding events")
        if min(abs(t - start), abs(t - stop)) <= 300000:
            ambiguous += 1
        if t <= start:
            prev = t
            continue
        if t > stop:
            break
        if prev is None or abs(t - prev - hours * HOUR) > 300000:
            raise ValueError("Missing or irregular funding event")
        closest = ((t + HOUR // 2) // HOUR) * HOUR
        offset = max(offset, abs(closest - t))
        interval = hours
        paid.append(rate * _positive_number(marks[closest]) / base)
        prev = t
    if prev is None or not paid or stop - prev > interval * HOUR + 300000:
        raise ValueError("Insufficient funding coverage")
    debit = math.fsum(paid)
    return dict(
        gross=price,
        debit=debit,
        net=price - debit,
        count=len(paid),
        boundary_events=ambiguous,
        max_offset_ms=offset,
    )


def reconcile(raw, aggregate, cutoff, candle_count):
    """Match post-cutoff aggregate trade ID ranges against individual rows.

    Inputs are raw (time, id, price, quantity) and aggregate
    (time, first_id, last_id, price, quantity) tuples for the same instrument.
    An unpaired row cannot establish available liquidity.
    """
    lookup = {}
    last = None
    for t, key, price, qty in raw:
        if t < cutoff:
            continue
        if key in lookup:
            raise ValueError("Duplicate raw ID")
        lookup[key] = (_positive_number(price), _positive_number(qty))
        last = t if last is None else max(t, last)
    matched = set()
    groups = 0
    last_match = None
    for t, lo, hi, px, qty in aggregate:
        if t < cutoff:
            continue
        if hi < lo or hi - lo + 1 > len(lookup):
            raise ValueError("Invalid range")
        batch = range(lo, hi + 1)
        if any(k not in lookup or k in matched or lookup[k][0] != px for k in batch):
            raise ValueError("Missing, reused or mispriced trade")
        if not math.isclose(math.fsum(lookup[k][1] for k in batch), qty, rel_tol=1e-10):
            raise ValueError("Aggregate quantity differs")
        matched.update(batch)
        groups += 1
        last_match = t if last_match is None else max(t, last_match)
    return dict(
        raw=len(lookup),
        groups=groups,
        matched=len(matched),
        unpaired=len(lookup) - len(matched),
        agrees_with_candles=len(matched) == candle_count,
        unpaired_prices=len({v[0] for k, v in lookup.items() if k not in matched}),
        last_ms=None if last is None else last - cutoff,
        last_aggregate_ms=None if last_match is None else last_match - cutoff,
    )
