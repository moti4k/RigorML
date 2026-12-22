"""Read a local aggregate from a scheduled study without reading observations or logs."""

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
import time


# Exact fractions avoid an extra required observation at decimal boundaries.
def fraction(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0?\.\d{1,8}|1(?:\.0{1,8})?)", value):
        raise ValueError("Choose a fraction above zero and at most one (for example 0.95)")
    value = Fraction(Decimal(value))
    if value <= 0:
        raise ValueError("Coverage must be positive")
    return value


def count(value):
    if type(value) is not int or not 0 <= value <= 2**53 - 1:
        raise ValueError("Expected a non-negative integer within browser precision")
    return value


def calculate(summary, planned, minimum):
    """Bound final coverage even when some forecasts have not matured yet."""
    if not isinstance(summary, dict) or not count(planned) or count(summary["planned"]) != planned:
        raise ValueError("Changed or empty schedule")
    target = fraction(minimum)
    required = -(-planned * target.numerator // target.denominator)
    # End-of-study observation reads can follow the last forecast origin.
    due = min(count(summary["slots"]), planned)
    issued = count(summary["forecasts"])
    paired = count(summary["paired"])
    expired = count(summary.get("expired", 0))
    if not paired + expired <= issued <= due:
        raise ValueError("Inconsistent forecast counts")
    missed = due - issued
    if "missed" in summary:
        reasons = summary["missed"]
        if not isinstance(reasons, dict) or sum(count(n) for n in reasons.values()) != missed:
            raise ValueError("Gaps disagree with the schedule")
    if "unresolved" in summary and count(summary["unresolved"]) != issued - paired:
        raise ValueError("Inconsistent count of unmatched forecasts")
    pending = issued - paired - expired
    future = planned - due
    ceiling = paired + pending + future
    slack = ceiling - required
    needed = max(0, required - paired)
    if not needed:
        state = "met"
    elif slack < 0:
        state = "impossible"
    elif not future:
        state = "awaiting"
    elif (missed + expired) * planned > (planned - required) * due:
        state = "at_risk"
    else:
        state = "open"
    return dict(
        planned=planned,
        due=due,
        issued=issued,
        paired=paired,
        missed=missed,
        pending=pending,
        expired=expired,
        future=future,
        required=required,
        minimum=float(target),
        ceiling=ceiling,
        slack=slack,
        needed=needed,
        min_future=max(0, needed - pending),
        state=state,
    )


def read(spec, now=None):
    """Only numeric counts and the explicitly assigned public label enter Studio."""
    path = Path(spec["file"])
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked coverage file")
    with path.open("rb") as file:
        raw = file.read(65537)
    if len(raw) > 65536:
        raise ValueError("Coverage requires a small aggregate snapshot")
    data = json.loads(raw)
    at = count(data["at"])
    now = int(time.time() * 1000) if now is None else now
    if at < 1_000_000_000_000 or at > now + 15000:
        raise ValueError("Expected a UTC timestamp in milliseconds")
    minutes = count(spec["stale_minutes"])
    if not 1 <= minutes <= 525600:
        raise ValueError("Choose a freshness limit of 1–525600 minutes")
    return dict(
        **calculate(data["summary"], spec["planned"], spec["minimum"]),
        at=at,
        stale=now - at > minutes * 60000,
        label=spec["label"],
    )


def snapshot(spec):
    try:
        return read(spec)
    except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError):
        return {"error": True}
