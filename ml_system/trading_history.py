"""Conservative archive cutoffs. An archive timestamp is not proof of receipt."""

import math


def _second(value):
    if type(value) is not int or value < 0:
        raise ValueError("Use nonnegative integer epoch seconds")
    return value


def _price(value):
    if type(value) not in (int, float, str):
        raise ValueError("Invalid price")
    p = float(value)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Expected a finite price between zero and one")
    return p


def prices(page, *, start, cutoff, width):
    """Filter one complete Polymarket v2 page for a single outcome token.

    Zero-resolution payouts are excluded even when the API clamps them to
    an earlier request boundary. Require a full bucket of slack. A consumer
    must separately verify the requested token, market and local feed delay.
    """
    if _second(cutoff) < _second(start) or _second(width) == 0:
        raise ValueError("Invalid window or bucket width")
    if not isinstance(page, dict) or not isinstance(page.get("pagination"), dict):
        raise ValueError("Missing or invalid pagination")
    pagination = page["pagination"]
    if (
        pagination.get("has_more") is not False
        or pagination.get("next_cursor") is not None
        or pagination.get("offset") not in (0, None)
    ):
        raise ValueError("Supply one complete first page with no continuation")
    data = page["data"]
    if not isinstance(data, list):
        raise ValueError("Expected a list of price history points")
    observed = {}
    for point in data:
        if not isinstance(point, dict):
            raise ValueError("Invalid history record")
        resolution = _second(point["resolution_seconds"])
        if resolution == 0:
            continue
        t = _second(point["timestamp"])
        if t < start or t + resolution > cutoff:
            continue
        if resolution != width:
            raise ValueError("Unexpected resolution inside the observation window")
        if t in observed:
            raise ValueError("Ambiguous observation timestamp")
        observed[t] = _price(point["price"])
    return [
        {"timestamp": t, "price": observed[t], "resolution_seconds": width}
        for t in sorted(observed)
    ]


def midpoint(candles, end):
    """Kalshi one-minute archived YES quotes at a single declared period end."""
    _second(end)
    matches = [row for row in candles if _second(row["end_period_ts"]) == end]
    if len(matches) > 1:
        raise ValueError("Ambiguous candle end")
    if not matches:
        return None
    bid, ask = (matches[0][key].get("close_dollars") for key in ("yes_bid", "yes_ask"))
    if bid is None or ask is None:
        return None
    bid, ask = _price(bid), _price(ask)
    if not 0 < bid <= ask < 1:
        return None
    return (bid + ask) / 2
