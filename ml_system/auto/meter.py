"""Audit comparable trials offline, including resumed and independent agent sessions."""

import hashlib
import json
import math
import re
from pathlib import Path


COUNTERS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
LIMITS = (
    "calls",
    "tokens",
    "output_tokens",
    "wall_seconds_per_call",
    "validation_panels",
    "audit_panels",
    "cpu_seconds_per_panel",
    "wall_seconds_per_panel",
)


def digest(value):
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def number(x, *, count=False, minimum=0):
    if (
        type(x) not in (int, float)
        or (count and type(x) is not int)
        or x < minimum
        or x > 2**53 - 1
        or not math.isfinite(x)
    ):
        raise ValueError("Invalid resource counter")
    return x


def fingerprint(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


def increment(current, prior=None):
    """Codex exec resume reports a running total for that thread, not a new bill."""
    before = prior if prior is not None else {k: 0 for k in COUNTERS}
    result = {}
    for key in COUNTERS:
        value = number(current[key], count=True) - number(before[key], count=True)
        if value < 0:
            raise ValueError("Counter decreased during resume")
        result[key] = value
    if (
        result["input_tokens"] < result["cached_input_tokens"]
        or not result["input_tokens"]
        or result["output_tokens"] < result["reasoning_output_tokens"]
    ):
        raise ValueError("Input cache or reasoning usage outside token totals")
    return result


def audit(plan, record, expected):
    """Check all arms against one pre-existing assignment. Never discard an expensive failure."""
    if digest(plan) != expected or record["registration"] != expected:
        raise ValueError("Trial registration changed")
    limits, names = plan["limits"], plan["arms"]
    if (
        not isinstance(names, list)
        or len(names) < 2
        or not all(isinstance(n, str) and n for n in names)
        or len(set(names)) != len(names)
        or set(record["arms"]) != set(names)
    ):
        raise ValueError("Supply each registered arm exactly once")
    if not plan["model"] or not plan["effort"]:
        raise ValueError("Missing common model or effort")
    for key in LIMITS:
        number(limits[key], count=True, minimum=0 if key == "validation_panels" else 1)
    if set(limits) != set(LIMITS):
        raise ValueError("Unsupported budget dimension")
    tasks = set(plan["metrics"])
    if (
        not tasks
        or {"source", "stage"}.intersection(tasks)
        or limits["audit_panels"] != len(tasks)
        or limits["validation_panels"] != len(tasks) * (limits["calls"] - 1)
    ):
        raise ValueError("Each round must cover every task")
    claims, owners = {}, {}
    for arm in names:
        calls = record["arms"][arm]
        if not isinstance(calls, list) or len(calls) > limits["calls"]:
            raise ValueError("Unexpected calls or retries")
        issues, seen = [], {}
        usage = {k: 0 for k in COUNTERS}
        seconds = cpu = worker = 0.0
        checks = failures = finals = 0
        for seq, row in enumerate(calls):
            if row["round"] != seq or type(row["round"]) is not int:
                raise ValueError("Round numbers must start at zero and follow the registered order")
            if (row["model"], row["effort"], row["profile"]) != (
                plan["model"],
                plan["effort"],
                plan["profile"],
            ):
                raise ValueError("Different model, effort or data packet")
            fingerprint(row["profile"])
            thread = fingerprint(row["thread"])
            if owners.setdefault(thread, arm) != arm:
                raise ValueError("Agent context shared between arms")
            fingerprint(row["prompt"])
            seconds += number(row["seconds"])
            if row["seconds"] > limits["wall_seconds_per_call"]:
                issues.append("turn time")
            if row.get("failure"):
                issues.append("failed turn")
                if row.get("usage") is None:
                    issues.append("unknown token use")
                    continue
            delta = increment(row["usage"], seen.get(thread))
            seen[thread] = row["usage"]
            for key, value in delta.items():
                usage[key] += value
            if row.get("failure"):
                continue
            result = row["evaluation"]
            final = seq == limits["calls"] - 1
            if result["stage"] != ("audit" if final else "check"):
                raise ValueError("Check and audit rounds cannot be exchanged")
            if fingerprint(row["source"]) != result["source"]:
                raise ValueError("Different source executed")
            if set(result) != tasks | {"source", "stage"}:
                raise ValueError("Missing or unexpected task")
            for task in tasks:
                item = result[task]
                cpu += number(item["cpu_s"])
                worker += number(item["elapsed_s"])
                if (
                    item["cpu_s"] > limits["cpu_seconds_per_panel"]
                    or item["elapsed_s"] > limits["wall_seconds_per_panel"]
                ):
                    issues.append("worker time")
                if item.get("failure"):
                    if "score" in item:
                        raise ValueError("A failed evaluation cannot have a score")
                    failures += 1
                    if final:
                        issues.append("failed audit")
                else:
                    if (
                        type(item["score"]) not in (float, int)
                        or abs(item["score"]) > 1e150
                        or not math.isfinite(item["score"])
                    ):
                        raise ValueError("Invalid measured score")
                if final:
                    finals += 1
                else:
                    checks += 1
        total = usage["input_tokens"] + usage["output_tokens"]
        if total > limits["tokens"] or usage["output_tokens"] > limits["output_tokens"]:
            issues.append("token budget")
        if (len(calls), checks, finals) != (
            limits["calls"],
            limits["validation_panels"],
            limits["audit_panels"],
        ):
            issues.append("incomplete")
        claims[arm] = dict(
            calls=len(calls),
            threads=len(seen),
            tokens=total,
            **usage,
            agent_seconds=round(seconds, 4),
            worker_seconds=round(worker, 4),
            cpu_seconds=round(cpu, 4),
            checks=checks,
            audits=finals,
            failures=failures,
            issues=sorted(set(issues)),
        )
    return dict(
        registration=expected,
        receipt=digest(record),
        arms=claims,
        comparable=all(not a["issues"] for a in claims.values()),
    )


def bind(subparsers):
    parser = subparsers.add_parser("meter", help="Audit agent budgets and session counters offline")
    parser.add_argument("plan", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--expect", required=True, help="Pretrial SHA-256 of canonical JSON")


def main(args):
    def pairs(items):
        values = dict(items)
        if len(values) != len(items):
            raise ValueError("Duplicate JSON field")
        return values

    try:
        result = audit(
            json.loads(args.plan.read_bytes(), object_pairs_hook=pairs),
            json.loads(args.record.read_bytes(), object_pairs_hook=pairs),
            args.expect,
        )
    except (AttributeError, OverflowError) as error:
        raise ValueError("Malformed metering file") from error
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["comparable"]:
        raise SystemExit(1)
