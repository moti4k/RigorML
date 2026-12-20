"""Audit two-fold resource allocations from measured costs. Does not launch jobs."""

import json
from math import ceil, isfinite, sqrt
from pathlib import Path

from ml_system.auto.allocate import select
from .compute import BRANCHES, SOURCE

CONTROL = "local-ridge"


def check(batch, start):
    ref = batch[CONTROL]["measurements"]
    if [v["fold"] for v in ref] != [start, start + 1]:
        raise ValueError("Missing or repeated pilot or follow-up fold")
    for route, row in batch.items():
        if (
            row["source"] != SOURCE
            or route != row["host"] + "-" + row["method"]
            or not isfinite(row["wall"])
            or row["wall"] <= 0
        ):
            raise ValueError("Invalid source, route or time")
        for a, b in zip(row["measurements"], ref, strict=True):
            if any(a[k] != b[k] for k in ("fit", "test", "fold", "rows")):
                raise ValueError("Unequal folds")
            if a["rows"] <= 0 or not isfinite(a["rmse"]) or a["rmse"] <= 0:
                raise ValueError("Invalid evaluation")


def plan(pilot):
    check(pilot, 0)
    offers = []
    for key, row in pilot.items():
        if key == CONTROL:
            continue
        gains = [
            100 * (1 - a["rmse"] / b["rmse"])
            for a, b in zip(
                row["measurements"], pilot[CONTROL]["measurements"], strict=True
            )
        ]
        # The allocator requires integer cost units. Here one unit is one ms.
        offers.append(
            dict(
                id=key,
                branch=BRANCHES[row["method"]],
                seconds=ceil(1250 * row["wall"]),
                utility=min(gains),
                gains=gains,
            )
        )
    return offers, {
        str(limit): [x["id"] for x in select(offers, limit * 1000)]
        for limit in (10, 60)
    }


def audit(record):
    pilot, later = record["pilot"], record["confirmation"]
    offers, schedule = plan(pilot)
    if offers != record["offers"] or schedule != record["schedule"]:
        raise ValueError("Selection differs from the frozen pilot")
    if pilot.keys() != later.keys():
        raise ValueError("Incomplete follow-up")
    check(later, 2)
    if (
        len(
            {
                v["test"]
                for batch in (pilot, later)
                for v in batch[CONTROL]["measurements"]
            }
        )
        != 4
    ):
        raise ValueError("Repeated split")

    def pooled(row):
        m = row["measurements"]
        return sqrt(
            sum(v["rmse"] ** 2 * v["rows"] for v in m) / sum(v["rows"] for v in m)
        )

    return dict(
        schedule=schedule,
        pilot_seconds=sum(r["wall"] for r in pilot.values()),
        selected_seconds={
            k: sum(later[x]["wall"] for x in v) for k, v in schedule.items()
        },
        follow_up_seconds=sum(r["wall"] for r in later.values()),
        follow_up_rmse={k: pooled(v) for k, v in later.items()},
    )


def policies(offers, seconds):
    """Choose routes from pilot estimates alone."""
    cap = seconds * 1000

    def greedy(rate):
        def key(x):
            benefit = x["utility"] / (x["seconds"] if rate else 1)
            return (-benefit, x["seconds"], x["id"])

        paths = {}
        room = cap
        for item in sorted(offers, key=key):
            family = item["branch"]
            if family not in paths and item["seconds"] <= room and item["utility"] > 0:
                paths[family] = item["id"]
                room -= item["seconds"]
        return list(paths.values())

    return dict(
        portfolio=[x["id"] for x in select(offers, cap)],
        largest=greedy(False),
        rate=greedy(True),
    )


def constrained(record):
    offers, _ = plan(record["pilot"])
    frozen = {budget: policies(offers, budget) for budget in (2, 4, 6, 10)}
    audit(record)
    later = record["confirmation"]

    def result(ids):
        cost = sum(later[key]["wall"] for key in ids)
        gain = sum(
            min(
                100 * (1 - a["rmse"] / b["rmse"])
                for a, b in zip(
                    later[key]["measurements"],
                    later[CONTROL]["measurements"],
                    strict=True,
                )
            )
            for key in ids
        )
        return dict(routes=ids, seconds=cost, sum_of_gains=gain)

    return {
        budget: {name: result(ids) for name, ids in choices.items()}
        for budget, choices in frozen.items()
    }


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("hardware.json").read_bytes())
    print(json.dumps(dict(**audit(data), constrained=constrained(data)), indent=2))
