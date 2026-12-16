"""Search depth is independent of permission to occupy a machine."""

import math
import re
from threading import TIMEOUT_MAX


def duration(value):
    """Integer seconds or one duration unit. Never round a deadline upward."""
    match = re.fullmatch(r"([0-9]+)([smhdw]?)", value)
    if not match:
        raise ValueError("Use seconds or one duration, e.g. 3d, 1w, 30d")
    seconds = (
        int(match[1])
        * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}[match[2]]
    )
    if not 0 < seconds <= TIMEOUT_MAX:
        raise ValueError("Outside the system timer range")
    return seconds


def valid_limits(seconds, trials):
    return (
        type(seconds) in (int, float)
        and 0 < seconds <= TIMEOUT_MAX
        and math.isfinite(seconds)
        and type(trials) is int
        and trials >= 0
    )


MODES = ("fast", "card", "quality")


def options(card, policy):
    if policy in ("strong", "direct", "panel") or not card["trials"]:
        return ("card",)
    if card["domain"] == "market":
        return (
            ("card", "quality")
            if card["contract"].get("fit_sessions", 0) > 1
            else ("card",)
        )
    reserve = int(bool(card.get("specialist")))
    return MODES if card["trials"] >= 3 + reserve else ("fast", "card")


def allocation(card, policy, mode, workers=1):
    if not valid_limits(card["seconds"], card["trials"]):
        raise ValueError("Check positive finite seconds and nonnegative proposal count")
    if mode not in options(card, policy):
        raise ValueError(
            "Effort unavailable. Quality needs three free proposals or two market training sessions. "
            "Use card for strong, direct, panel or zero trials."
        )
    market = card["domain"] == "market"
    extra = mode == "quality" and not market
    if type(workers) is not int or not 1 <= workers <= (3 if extra else 1):
        raise ValueError("Use 1–3 fold workers for quality searches and 1 otherwise")
    limit = (
        0
        if policy == "strong"
        else (min(card["trials"], 1) if mode == "fast" else card["trials"])
    )
    # Preserve the original Quality comparison. Deeper trials only see inner folds.
    expansion = max(0, limit - 12) if extra else 0
    return dict(
        mode=mode,
        workers=workers,
        proposals=limit,
        ordinary=limit - 3 * extra - expansion,
        expansion=expansion,
        seconds=card["seconds"],
        quality_trials=3 * extra,
    )


def flags(parser):
    parser.add_argument(
        "--effort",
        choices=MODES,
        default="card",
        help="Search depth within card limits",
    )
    parser.add_argument(
        "--fit-workers",
        type=int,
        default=1,
        help="Parallel inner folds in quality mode (1–3)",
    )
