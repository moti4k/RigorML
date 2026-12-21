"""Aggregate volunteer exports locally. Never reproduce participant IDs or raw answers."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

VERSION = "6a006095542f7a11d7866ca688fca81a7d7ec51f"
COUNTS = ("questionsCount", "approvals", "manual")
KEYS = {"metric": 2, "evidence": 3, "transfer": 1}


def validate(r):
    if not isinstance(r, dict) or type(r.get("done")) is not bool:
        raise ValueError("Invalid response")
    base = {"id", "version", "done", "language", "seconds", *COUNTS}
    if set(r) != base | ({"score", *KEYS} if r["done"] else {"reason"}):
        raise ValueError("Unexpected response fields")
    if (
        r["language"] not in ("ru", "en")
        or r["version"] != VERSION
        or type(r["id"]) is not str
        or not re.fullmatch("[0-9a-f]{24}", r["id"])
    ):
        raise ValueError("Wrong language, study revision or response ID")
    for k in ("seconds", *COUNTS):
        if type(r[k]) is not int or not 0 <= r[k] <= (
            604800 if k == "seconds" else 999
        ):
            raise ValueError("Bad duration or count")
    for k in (KEYS if r["done"] else ["reason"]):
        if type(r[k]) is not int or not 1 <= r[k] <= (5 if k == "reason" else 4):
            raise ValueError("Invalid answer")
    if r["done"] and r["score"] is not None:
        if type(r["score"]) not in (int, float) or not 0 <= r["score"] < 1000000:
            raise ValueError("Invalid score")


def stats(rows):
    reports = [r for r in rows if r["done"]]
    return {
        "responses": len(rows),
        "reported_success": len(reports),
        "reported_score_present": sum(r["score"] is not None for r in reports),
        "stopped_by_reason": dict(Counter(r["reason"] for r in rows if not r["done"])),
        "median_seconds_all": median(r["seconds"] for r in rows) if rows else None,
        "median_seconds_success": (
            median(r["seconds"] for r in reports) if reports else None
        ),
        "action_totals_all": {k: sum(r[k] for r in rows) for k in COUNTS},
        "correct_among_reports": {
            k: sum(r[k] == v for r in reports) for k, v in KEYS.items()
        },
        "all_correct": sum(all(r[k] == v for k, v in KEYS.items()) for r in reports),
    }


def summary(rows, started):
    if type(started) is not int or started < len(rows):
        raise ValueError("Include abandoned starts in the observed denominator")
    ids = set()
    for r in rows:
        validate(r)
        if r["id"] in ids:
            raise ValueError("Duplicate response")
        ids.add(r["id"])
    return {
        "version": VERSION,
        "observed_starts": started,
        "no_export": started - len(rows),
        "self_report_only": True,
        "responses": stats(rows),
        "by_language": {
            lang: stats([r for r in rows if r["language"] == lang])
            for lang in ("ru", "en")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--started", type=int, required=True)
    parser.add_argument("responses", type=Path, nargs="*")
    args = parser.parse_args()
    print(
        json.dumps(
            summary([json.loads(p.read_bytes()) for p in args.responses], args.started),
            indent=2,
        )
    )
