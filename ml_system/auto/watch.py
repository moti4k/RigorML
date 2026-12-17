"""Track fixed paired contrasts on new observations under a conditional-mean null."""

import hashlib
import json
import math
from pathlib import Path

FRACTIONS = (.05, .15, .35, .6, .85)


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and -1 <= x <= 1


def update(logs, gain, margin):
    # If E[gain | past] <= margin, each multiplier has conditional mean <= 1.
    # Bounded gains keep the multiplier strictly positive even on a maximal loss.
    for i, fraction in enumerate(FRACTIONS):
        logs[i] += math.log1p(fraction * (gain - margin) / (1 + margin))
    peak = max(logs)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in logs) / len(logs))


def unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Repeated field")
    return out


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line, object_pairs_hook=unique)
            if not isinstance(row, dict):
                raise ValueError("Expected one object per line")
            yield row


def valid_id(value):
    return isinstance(value, str) and value.strip() == value and value.isprintable() and 0 < len(value) <= 200


def replay(records, expected=None):
    records = iter(records)
    plan = next(records, None)
    if not isinstance(plan, dict) or set(plan) != {"unit", "contract", "alpha", "margin", "arms", "scope"}:
        raise ValueError("Supply the frozen plan first")
    arms, alpha, margin = plan["arms"], plan["alpha"], plan["margin"]
    if (not valid_id(plan["unit"]) or not valid_id(plan["contract"])
            or plan["scope"] not in ("historical", "prospective")
            or not isinstance(arms, list) or not arms or not all(map(valid_id, arms))
            or len(set(arms)) != len(arms) or not number(alpha) or not 0 < alpha < 1
            or not number(margin) or not 0 <= margin < 1):
        raise ValueError("Invalid unit, comparison family, scope, margin or alpha")
    state = hashlib.sha256(b"paired-watch-v1\n")

    def commit(record):
        state.update(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        return state.hexdigest()

    registered = commit(plan)
    matched = expected == registered
    boundary = math.log(len(arms)) - math.log(alpha)
    logs = {k: [0.] * len(FRACTIONS) for k in arms}
    results = {k: dict(total=0., wins=0, ties=0, log_e=0., peak_log_e=0., first_crossing=None) for k in arms}
    seen = set()
    for i, row in enumerate(records, 1):
        if (not isinstance(row, dict) or set(row) != {"step", "id", "gain"}
                or type(row["step"]) is not int or row["step"] != i or not valid_id(row["id"])
                or row["id"] in seen or not isinstance(row["gain"], dict)
                or row["gain"].keys() != logs.keys() or not all(map(number, row["gain"].values()))):
            raise ValueError(f"Check sequence, unique unit and complete bounded gains at step {i}")
        seen.add(row["id"])
        for k, x in row["gain"].items():
            record = results[k]
            record["total"] += x
            record["wins"] += int(x > 0)
            record["ties"] += int(x == 0)
            level = update(logs[k], x, margin)
            record["log_e"] = level
            record["peak_log_e"] = max(level, record["peak_log_e"])
            if record["first_crossing"] is None and level >= boundary:
                record["first_crossing"] = i
        matched |= commit(row) == expected
    if seen and expected is None:
        raise ValueError("Register the plan alone, then supply --expect with the external receipt")
    if expected is not None and not matched:
        raise ValueError("Changed plan, altered observations or truncated series")
    for record in results.values():
        record["mean"] = record.pop("total") / len(seen) if seen else None
    return dict(plan=plan, registration=registered, receipt=state.hexdigest(), units=len(seen),
                log_boundary=boundary, results=results, automatic_promotion=False,
                interpretation=("Historical diagnostic only. No prospective inference."
                                if plan["scope"] == "historical" else
                                "Conditional on fresh observations, frozen rules and the conditional-mean null. "
                                "Check the assumptions independently before interpreting any crossing."))


def bind(cmds):
    p = cmds.add_parser("watch", help=__doc__)
    p.add_argument("stream", type=Path)
    p.add_argument("--expect")


def main(a):
    print(json.dumps(replay(rows(a.stream), a.expect), indent=2, allow_nan=False))
