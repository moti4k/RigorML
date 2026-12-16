"""Audit the daily score arithmetic offline. Optionally require the original archive."""

from hashlib import sha256
import json
from pathlib import Path
import math
import sys
import numpy as np
from .evaluate import DATES, report

HERE = Path(__file__).parent


def close(a, b):
    if not math.isclose(a, b, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Inconsistent daily scores")


def verify(summary):
    expected = 48 * len(DATES)
    if summary["requested"] != expected:
        raise ValueError("Changed schedule")
    if set(summary["excluded"]) != set(DATES) or any(
        type(count) is not int or count < 0
        for counts in summary["excluded"].values()
        for count in counts.values()
    ):
        raise ValueError("Invalid exclusions")
    n = np.array([48 - sum(summary["excluded"][d].values()) for d in DATES])
    if not np.all((0 < n) & (n <= 48)) or sum(n) != sum(
        summary["polymarket_rule_hashes"].values()
    ):
        raise ValueError("Invalid daily coverage")
    for venue in ("kalshi", "polymarket"):
        data = summary[venue]
        if set(data["daily"]) != set(DATES):
            raise ValueError("Changed evaluation dates")
        daily = [data["daily"][d] for d in DATES]
        if [r["n"] for r in daily] != n.tolist() or data["primary"]["n"] != sum(n):
            raise ValueError("Mismatched paired windows")
        for k in ("own", "blend", "other", "neutral", "shrink"):
            losses = [d["brier"][k] for d in daily]
            if not all(0 <= x <= 1 for x in losses):
                raise ValueError("Invalid loss")
            close(data["primary"]["brier"][k], float(np.average(losses, weights=n)))
        gain = np.array([d["brier"]["own"] - d["brier"]["blend"] for d in daily])
        if data["days_better"] != sum(gain > 0) or data["days_worse"] != sum(gain < 0):
            raise ValueError("Inconsistent daily wins")
        for g, d in zip(gain, daily):
            close(g, d["gain"])
        close(data["primary"]["gain"], float(np.average(gain, weights=n)))
        half = [
            float(np.average(gain[s], weights=n[s])) for s in (slice(4), slice(4, 8))
        ]
        for i, v in enumerate(half):
            close(data["halves"][i]["gain"], v)
        samples = np.random.default_rng(3601).integers(8, size=(10000, 8))
        bounds = np.quantile(
            np.average(gain[samples], axis=1, weights=n[samples]), [0.025, 0.975]
        )
        for i, v in enumerate(bounds):
            close(data["interval"][i], v)
        if data["replication_lead"] != bool(
            n.sum() >= expected * 0.90 and min(half) > 0 and bounds[0] > 0
        ):
            raise ValueError("Inconsistent decision")
    return int(n.sum())


def compare(actual, expected):
    """Check all diagnostics, allowing only floating-point roundoff."""
    if (
        isinstance(expected, dict)
        and isinstance(actual, dict)
        and actual.keys() == expected.keys()
    ):
        for key in expected:
            compare(actual[key], expected[key])
    elif (
        isinstance(expected, list)
        and isinstance(actual, list)
        and len(actual) == len(expected)
    ):
        for a, b in zip(actual, expected):
            compare(a, b)
    elif type(expected) is float and type(actual) is float:
        close(actual, expected)
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError("Replay differs from stored results")


def check_raw(root, summary):
    files = json.loads((HERE / "raw-hashes.json").read_bytes())
    observed = {f.name: sha256(f.read_bytes()).hexdigest() for f in root.glob("*.json")}
    if files != observed:
        raise ValueError("Different raw responses. Compare as a new snapshot.")
    current = report(root)
    if current["paired_sha256"] != summary["paired_sha256"]:
        raise ValueError("Changed pair identities or values")
    verify(current)
    compare(current, summary)
    return len(files)


if __name__ == "__main__":
    summary = json.loads((HERE / "report.json").read_bytes())
    print(verify(summary), "windows. Daily summaries and primary decisions checked.")
    if "--raw" in sys.argv:
        print(check_raw(Path("raw"), summary), "original responses checked.")
