"""Audit dataset vs task identity and the price of acquiring additional training feedback."""

from collections import Counter
import json
from statistics import mean

from ml_system.auto import seal
from . import replay, sparse

SUITES = {"OpenML-CC18": 99, "amlb-classification-all": 271, "tabarena-v0.1": 457}


def inspect():
    root = replay.HERE
    tasks = json.loads((root / "openml.json").read_bytes())
    audit = seal.load(root / "audit.json", (root / "audit.sha256").read_text().strip())
    rows = audit["records"]
    names = audit["seed_tasks"] + [r["name"] for r in rows]
    if (
        len(tasks) != 35
        or replay.order(x["name"] for x in tasks) != names
        or len({t["task"] for t in tasks}) != 35
    ):
        raise ValueError("Check the OpenML task index")
    lookup = {t["name"]: t for t in tasks}
    if any(lookup[r["name"]]["task"] != r["task"] for r in rows):
        raise ValueError("Mismatched task identifier")
    related = {}
    for suite, number in SUITES.items():
        counts = Counter(t[suite] for t in tasks)
        if set(counts) - {"none", "task", "data"}:
            raise ValueError("Unknown coverage flag")
        related[suite] = dict(
            suite=number, task=counts["task"], dataset=counts["task"] + counts["data"]
        )
    extra = seal.load(
        root / "sparse.json", (root / "sparse.sha256").read_text().strip()
    )
    if extra["source"] != sparse.source():
        raise ValueError("Changed sensitivity study")
    costs = {}
    for group, records in extra["records"].items():
        if set(records) != {r["name"] for r in rows}:
            raise ValueError("Missing comparisons")
        base = sum(r["seconds"] for r in records.values())
        feedback = sum(r["extra"] for r in records.values())
        costs[group] = dict(
            test=mean(r["test"] for r in records.values()),
            base=base,
            feedback=feedback,
            multiplier=1 + feedback / base,
        )
    return dict(
        related=related,
        metadata_labels=Counter(t["license"] for t in tasks),
        sparse=costs,
    )


if __name__ == "__main__":
    print(json.dumps(inspect(), sort_keys=True, allow_nan=False, indent=2))
