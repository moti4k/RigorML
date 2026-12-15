"""Analyze a prequential archive, counting each dataset exactly once."""

import json
from statistics import mean, median
import numpy as np
from ml_system.auto import seal
from . import replay


def contrast(rows, key, control):
    deltas = {
        row["name"]: row["results"][key]["test"] - row["results"][control]["test"]
        for row in rows
    }
    values = list(deltas.values())
    draws = (
        np.random.default_rng(3121)
        .choice(values, size=(10000, len(values)))
        .mean(axis=1)
    )
    return dict(
        mean=mean(values),
        median=median(values),
        wins=sum(v > 0 for v in values),
        ties=values.count(0),
        losses=sum(v < 0 for v in values),
        interval975=np.quantile(draws, [0.0125, 0.9875]).tolist(),
        lowest_delta=min(values),
        worst_task=min(deltas, key=deltas.get),
        per_task=deltas,
    )


def summarize(data):
    rows = data["records"]
    names = data["seed_tasks"] + [r["name"] for r in rows]
    if (
        len(rows) != 25
        or len(set(names)) != 35
        or names != replay.order(names)
        or replay.sources() != data["sources"]
    ):
        raise ValueError("Changed sample or procedure")
    pairs = {
        k + "_vs_" + c: contrast(rows, k, c)
        for k, c in (
            ("growing", "fixed"),
            ("anchor", "rank"),
            ("growing", "rank"),
            ("anchor", "fixed_anchor"),
            ("fixed", "rank"),
        )
    }
    averages = {k: mean(r["results"][k]["test"] for r in rows) for k in replay.NAMES}
    costs = {k: sum(r["results"][k]["seconds"] for r in rows) for k in replay.NAMES}
    brier = {k: mean(r["brier"][k] for r in rows) for k in ("fixed", "growing")}
    full = sum(r["complete_seconds"] for r in rows)
    first = pairs["growing_vs_fixed"]
    second = pairs["anchor_vs_rank"]
    return dict(
        contrasts=pairs,
        mean_accuracy=averages,
        archived_seconds=costs,
        brier=brier,
        initial_seconds=data["initial_seconds"],
        all_feedback_seconds=full,
        extra_complete_seconds=full - costs["growing"],
        further_replication=dict(
            growing=first["interval975"][0] > 0
            and brier["growing"] < brier["fixed"]
            and averages["growing"] > averages["rank"]
            and pairs["growing_vs_rank"]["lowest_delta"] >= -0.01,
            anchor=second["interval975"][0] > 0 and second["lowest_delta"] >= -0.01,
        ),
    )


def report():
    return summarize(
        seal.load(
            replay.HERE / "audit.json",
            (replay.HERE / "audit.sha256").read_text().strip(),
        )
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
