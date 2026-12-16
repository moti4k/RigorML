"""One recorded book and a trade window. Public prints cannot certify a user's fills."""

from itertools import groupby


def integer(value, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer of at least {minimum}")
    return value


def levels(rows, high, reverse):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Both sides need price and size levels")
    result = {}
    for pair in rows:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected [price units, size units] per level")
        p, q = map(integer, pair)
        if p >= high or p in result:
            raise ValueError("Duplicate or boundary price in the displayed book")
        result[p] = q
    return sorted(result.items(), reverse=reverse)


def crossing(book, quantity, scale):
    cost = used = 0
    last = None
    for p, q in book:
        take = min(quantity - used, q)
        cost += p * take
        used += take
        last = p
        if used == quantity:
            break
    return dict(
        displayed_units=used,
        complete=used == quantity,
        marginal=last / scale,
        vwap=cost / (scale * used),
    )


def coverage(tape, side, quote, queue, quantity):
    exact = [r for r in tape if r[2] == quote]
    counts = dict(
        touch=any((r[2] - quote) * (1 if side == "BUY" else -1) <= 0 for r in tape),
        exact=bool(exact),
        ahead=queue,
    )
    for convention in ("resting", "aggressor"):
        volume = sum(r[3] for r in exact if (r[4] == side) == (convention == "resting"))
        counts[convention] = dict(
            volume=volume,
            compatible=volume > 0,
            alone=volume >= quantity,
            partial=queue < volume < queue + quantity,
            cleared=volume >= queue + quantity,
        )
    return counts


def audit(obj):
    """Integer exchange and receipt clocks, normalized to one binary outcome."""
    keys = {
        "instrument",
        "observed_ms",
        "close_ms",
        "delay_ms",
        "duration_ms",
        "quantity",
        "scale",
        "bids",
        "asks",
        "prints",
    }
    if not isinstance(obj, dict) or set(obj) != keys:
        raise ValueError(
            "Expected one normalized instrument and complete snapshot and print fields"
        )
    name = obj["instrument"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing instrument")
    start = integer(obj["observed_ms"])
    arrival = start + integer(obj["delay_ms"], minimum=0)
    end = arrival + integer(obj["duration_ms"])
    if end >= integer(obj["close_ms"]):
        raise ValueError("Require the full window strictly before close")
    size, scale = integer(obj["quantity"]), integer(obj["scale"])
    bid = levels(obj["bids"], scale, True)
    ask = levels(obj["asks"], scale, False)
    b, a = bid[0][0], ask[0][0]
    if b >= a:
        raise ValueError("Locked or crossed book")
    seen = set()
    rows = []
    if not isinstance(obj["prints"], list):
        raise ValueError("Expected a list of prints")
    for x in obj["prints"]:
        if not isinstance(x, list) or len(x) != 7:
            raise ValueError(
                "Expected [instrument, id, event_ms, receipt_ms, price, size, side]"
            )
        instrument, uid, event, receive, price, lots, side = x
        if (
            instrument != name
            or not isinstance(uid, str)
            or not uid.strip()
            or uid in seen
        ):
            raise ValueError("Inconsistent instrument or missing or duplicate trade ID")
        seen.add(uid)
        if (
            integer(receive) < integer(event)
            or integer(price) >= scale
            or side not in ("BUY", "SELL")
        ):
            raise ValueError("Invalid clock, price or print side")
        rows.append((event, receive, price, integer(lots), side))
    # A sign diagnostic, independent of the larger execution window. Ignore ambiguous first timestamps.
    first = "missing"
    for _, grp in groupby(
        sorted(
            r for r in rows if start < r[0] <= min(end, start + 250) and r[2] in (b, a)
        ),
        key=lambda r: r[0],
    ):
        pair = {(r[2], r[4]) for r in grp}
        if len(pair) == 1:
            p, tag = pair.pop()
            first = "resting" if (p == b) == (tag == "BUY") else "aggressor"
        else:
            first = "ambiguous"
        break

    def measure(tape):
        return dict(
            prints=len(tape),
            bid=coverage(tape, "BUY", *bid[0], size),
            ask=coverage(tape, "SELL", *ask[0], size),
        )

    tape = [r for r in rows if arrival < r[0] <= end]
    return dict(
        first=first,
        arrival_ms=arrival,
        until_ms=end,
        event=measure(tape),
        received=measure([r for r in tape if r[1] <= end]),
        snapshot=dict(sell=crossing(bid, size, scale), buy=crossing(ask, size, scale)),
        interpretation="Historical volume and snapshot scenarios only. No queue updates, execution confirmation or profit.",
    )
