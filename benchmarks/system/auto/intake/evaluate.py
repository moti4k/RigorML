"""Audit suggested fields on synthetic, independently written requests. No network."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from ml_system.auto import intake
from . import initial

HERE = Path(__file__).parent
BASE = dict(domain="general", purpose="general", data="ready")


def evaluate(tasks, method):
    counts, estimates, failures, abstain = {}, [], [], []
    for number, row in enumerate(tasks, 1):
        result = method(row["goal"])
        guess = {k: v["value"] for k, v in result.items()}
        estimates.append(guess)
        abstain.append([k for k in BASE if result[k].get("origin") == "unknown"])
        if any(guess[k] != row[k] for k in BASE):
            failures.append(dict(id=number, guess=guess))
    for language in ("ru", "en", "all"):
        pairs = [
            (r, g)
            for r, g in zip(tasks, estimates)
            if language == "all" or r["lang"] == language
        ]
        totals = {k: sum(g[k] == r[k] for r, g in pairs) for k in BASE}
        totals.update(
            joint=sum(all(g[k] == r[k] for k in BASE) for r, g in pairs),
            n=len(pairs),
            missing_called_ready=sum(
                r["data"] == "missing" and g["data"] == "ready" for r, g in pairs
            ),
        )
        totals["no_signal"] = {
            k: sum(
                k in keys
                for r, keys in zip(tasks, abstain)
                if language == "all" or r["lang"] == language
            )
            for k in BASE
        }
        totals["per_label"] = {
            k: {
                v: dict(Counter(g[k] for r, g in pairs if r[k] == v))
                for v in sorted({r[k] for r, g in pairs})
            }
            for k in BASE
        }
        counts[language] = totals
    breakdown = {}
    for key in BASE:
        breakdown[key] = {
            value: dict(
                Counter(g[key] for r, g in zip(tasks, estimates) if r[key] == value)
            )
            for value in sorted({r[key] for r in tasks})
        }
    return dict(counts=counts, by_true_label=breakdown, errors=failures)


def run():
    raw = (HERE / "requests.json").read_bytes()
    tasks = json.loads(raw)
    assert len({r["goal"] for r in tasks}) == len(tasks) == 100
    assert Counter(r["lang"] for r in tasks) == {"ru": 50, "en": 50}
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        previous=evaluate(tasks, lambda _: {k: {"value": v} for k, v in BASE.items()}),
        first=evaluate(tasks, initial.hints),
        development=evaluate(tasks, intake.hints),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
