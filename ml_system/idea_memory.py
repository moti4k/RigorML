"""Scoped development comparisons. A source's reputation never becomes a trial."""
from collections import defaultdict
from hashlib import sha256
import json
from math import exp, isfinite
import os
from pathlib import Path
import re

ZERO = "0"*64
SCOPE = ("domain", "metric", "direction", "baseline")
FIELDS = {*SCOPE, "family", "method", "control", "candidate", "half_width", "margin",
          "split_sha256", "traits", "report", "panel"}
TOKEN = re.compile(r"[^\s\x00-\x1f]{1,180}")


def fingerprint(row):
    return sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def number(x):
    return type(x) in (float, int) and isfinite(x)


def context(row):
    if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not TOKEN.fullmatch(row[k]) for k in SCOPE):
        raise ValueError("Provide domain, metric, direction and a versioned baseline ID")
    if row["direction"] not in ("min", "max"):
        raise ValueError("direction must be min or max")
    t = row.get("traits", {})
    if not isinstance(t, dict) or len(t) > 80 or any(not TOKEN.fullmatch(k) or not number(v)
                                                    or not 0 <= v <= 1 for k, v in t.items()):
        raise ValueError("traits must be a named [0,1] vector")
    return tuple(row[k] for k in SCOPE)


def verdict(r):
    if not isinstance(r, dict) or set(r) != FIELDS:
        raise ValueError("Expected exactly the paired development fields in the example")
    context(r)
    if r["panel"] != "paired-development" or not re.fullmatch("[a-f0-9]{64}", str(r["split_sha256"])):
        raise ValueError("Only paired development measurements with a split hash are eligible")
    if any(not isinstance(r[k], str) or not TOKEN.fullmatch(r[k]) for k in ("method", "family", "report")):
        raise ValueError("Invalid method, task family or report reference")
    if not all(number(r[k]) for k in ("candidate", "control", "half_width", "margin")) or min(
            r["margin"], r["half_width"]) < 0:
        raise ValueError("Require finite metrics, paired uncertainty and a practical margin")
    from decimal import Decimal
    delta = Decimal(str(r["candidate"])) - Decimal(str(r["control"]))
    gain = delta if r["direction"] == "max" else -delta
    threshold = Decimal(str(r["margin"])) + Decimal(str(r["half_width"]))
    return int(gain > threshold) - int(gain < -threshold)


def identity(row):
    return (*context(row), row["method"], row["family"].casefold(), row["split_sha256"])


def _read(stream):
    head = ZERO
    seen, rows = set(), []
    for line in stream:
        rec = json.loads(line)
        if not line.endswith("\n") or set(rec) != {"previous", "trial", "sha256"} or rec["previous"] != head:
            raise ValueError("Broken comparison chain")
        trial = rec["trial"]
        verdict(trial)
        head = fingerprint([head, trial])
        key = identity(trial)
        if head != rec["sha256"] or key in seen:
            raise ValueError("Edited or repeated comparison")
        seen.add(key)
        rows.append(trial)
    return rows, head


def ledger(path, *, append=(), expected=None):
    """Lock across writers. Save the head externally to detect a rollback or truncation."""
    import fcntl
    flags = os.O_RDWR | os.O_CREAT if append else os.O_RDONLY
    fd = os.open(Path(path), flags | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "r+" if append else "r", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX if append else fcntl.LOCK_SH)
        rows, head = _read(file)
        if expected is not None and head != expected:
            raise ValueError("Different history head")
        seen = set(map(identity, rows))
        changes = []
        for trial in append:
            verdict(trial)
            if identity(trial) in seen:
                raise ValueError("One comparison per method, context, family and split")
            seen.add(identity(trial))
            new = fingerprint([head, trial])
            changes.append(json.dumps(dict(previous=head, trial=trial, sha256=new), allow_nan=False)+"\n")
            rows.append(trial)
            head = new
        if changes:
            file.seek(0, 2)
            file.write("".join(changes))
            file.flush()
            os.fsync(file.fileno())
        return rows, head


def similarity(a, b):
    if not a and not b:
        return 1.
    common = set(a) & set(b)
    if not common:
        return 0.
    distance = sum(abs(a[k]-b[k]) for k in common) / len(common)
    return len(common)/len(set(a) | set(b)) * exp(-4*distance)


def summarize(query, rows, blocked=()):
    """Equal cap per task family. Neutral observations have zero statistical weight."""
    from .semantic_catalog import exclusion_keys, _key
    scope = context(query)
    hidden = set(exclusion_keys(blocked))
    votes = defaultdict(lambda: defaultdict(list))
    for row in rows:
        result = verdict(row)
        if context(row) != scope or hidden.intersection(exclusion_keys([row["family"], row["report"]])):
            continue
        w = similarity(query.get("traits", {}), row["traits"])
        if w:
            votes[row["method"]][_key(row["family"])].append((result, w))
    summary = {}
    for method, families in votes.items():
        total, mass = 0., 0.
        counts = [0, 0, 0]
        for observations in families.values():
            # Repeated wins on overlapping splits cannot outvote another dataset.
            positive = max((w for sign, w in observations if sign > 0), default=0.)
            negative = max((w for sign, w in observations if sign < 0), default=0.)
            total += positive - negative
            mass += max(positive, negative)
            for sign, _ in observations:
                counts[sign] += 1
        summary[method] = dict(wins=counts[1], losses=counts[-1], neutral=counts[0],
                               families=len(families), adjustment=round(.24*total/(2+mass), 8))
    return summary


def order(methods, evidence):
    """Stable order on ties. Input order is the preregistered fallback."""
    return sorted(methods, key=lambda m: -evidence.get(m, {}).get("adjustment", 0.))
