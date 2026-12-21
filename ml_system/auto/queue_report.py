"""Audit how displayed depth changes passive bid scenarios on a single token."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .queue_evidence import TokenTape


def summarize(study, payout_ticks):
    """Report partial quantities and bounds on marked bid differences per unit."""
    if type(payout_ticks) is not int or not 1 < payout_ticks < 2**53:
        raise ValueError("Invalid binary contract payout")
    for snap in (study.decision, study.arrival, study.mark):
        if (snap.ask > payout_ticks).any():
            raise ValueError("Check price units against payout")
    limit = study.decision.bid.astype(float)
    future = study.mark.bid.astype(float)
    midpoint = (future + study.mark.ask) / 2
    marked = study.mark.usable
    out = {}
    for key in ("none", "half", "full", "full_extra_100ms"):
        q = (
            study.quantity("full", strict=True)
            if key == "full_extra_100ms"
            else study.quantity(key)
        )
        complete = q == study.size
        m = complete & marked
        w = np.nan_to_num(q, nan=0.0)
        observed = w * marked

        def average(values, weights):
            if not weights.any():
                return None
            return float(np.average(values, weights=weights) / payout_ticks)

        out[key] = dict(
            complete=int(complete.sum()),
            partial=int(((q > 0) & ~complete).sum()),
            zero=int((q == 0).sum()),
            quantity=sum(int(v) for v in q[q > 0]),
            marked_complete=int(m.sum()),
            complete_mid_change=average(midpoint - limit, m),
            complete_bid_change=average(future - limit, m),
            marked_quantity=sum(int(v) for v in q[(q > 0) & marked]),
            quantity_bid_change=average(future - limit, observed),
            quantity_bid_bounds=[
                average(np.where(marked, future, value) - limit, w)
                for value in (0, payout_ticks)
            ]
            if w.any()
            else None,
        )
    return dict(
        scheduled=len(limit),
        decision_quotes=int(study.decision.usable.sum()),
        known=int(study.known.sum()),
        unknown=int((~study.known).sum()),
        moved=int(study.changed.sum()),
        scenarios=out,
        execution_demonstrated=False,
    )


def audit(data):
    fields = {
        "books",
        "prints",
        "decisions",
        "size",
        "delay_ms",
        "ttl_ms",
        "mark_ms",
        "max_age_ms",
        "payout_ticks",
    }
    if not isinstance(data, dict) or set(data) != fields:
        raise ValueError("Expected exactly " + ", ".join(sorted(fields)))
    raw = data["prints"]
    if not isinstance(raw, list) or any(
        not isinstance(x, list) or len(x) != 6 for x in raw
    ):
        raise ValueError("Use six fields per print including its identifier")
    for grid in (data["books"], [x[:5] for x in raw], [data["decisions"]]):
        if not isinstance(grid, list) or any(
            not isinstance(row, list) or any(type(v) is not int for v in row)
            for row in grid
        ):
            raise ValueError("Use integer times, prices, sizes and signs")
    tape = TokenTape(data["books"], [v[:5] for v in raw], [v[5] for v in raw])
    payout = data["payout_ticks"]
    if (
        type(payout) is not int
        or (tape.books[:, [2, 4]] > payout).any()
        or any(v[2] > payout for v in raw)
    ):
        raise ValueError("Inconsistent payout and price ticks")
    study = tape.replay(
        **{k: data[k] for k in fields - {"books", "prints", "payout_ticks"}}
    )
    return dict(
        schema="passive_queue_v1",
        discarded_prints=tape.discarded,
        **summarize(study, payout),
    )


def unique(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate input field")
    return result


def bind(cmds):
    p = cmds.add_parser("passive-queue", help=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--expect", help="Expected SHA256 of input")


def main(args):
    raw = args.file.read_bytes()
    receipt = hashlib.sha256(raw).hexdigest()
    if args.expect is not None and receipt != args.expect:
        raise ValueError("Input hash changed")
    result = audit(json.loads(raw, object_pairs_hook=unique))
    print(json.dumps(dict(input_sha256=receipt, **result), indent=2, allow_nan=False))
