"""Verify the decisions independently of the models and summarize paired test scores."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def summarize(choices, results):
    if hashlib.sha256(choices).hexdigest() != results["receipt"]:
        raise ValueError("Missing or altered development receipt")
    plan = json.loads(choices)["tasks"]
    names = sorted({r["name"] for r in plan.values()})
    if (
        len(names) != 12
        or "ionosphere" not in names
        or plan.keys() != results["tasks"].keys()
        or set(plan) != {f"{k}-{s}" for k in names for s in (731, 732)}
    ):
        raise ValueError("Unexpected task panel")
    policies = ("original", "shrink", "weight", "gap_only", "loss_only", "history")
    costs = dict(training=0.0, audit=0.0, cli_wall=0.0)
    counts = dict(
        losses=0, proposed_weight=0, changed_vs_shrink=0, changed_vs_weight=0, refits=0
    )
    rows = {}
    for key, row in plan.items():
        score = row["development"]
        audit = results["tasks"][key]
        winner = max(("linear", "rbf"), key=score.get)
        more = "weight" if row["loss"] and row["gap"] >= 0.1 else "shrink"
        kept = {
            k: k if score[k] > score[winner] else "original"
            for k in ("shrink", "weight")
        }
        kept["history"] = kept[more]
        if (
            type(row["loss"]) is not bool
            or not -1 <= row["gap"] <= 1
            or row["incumbent"] != winner
            or row["proposal"] != more
            or row["choices"] != kept
            or key != f"{row['name']}-{row['seed']}"
            or set(audit["scores"]) != set(kept.values()) | {"original"}
        ):
            raise ValueError("Inconsistent choices")
        if not all(0 <= v <= 1 for v in [*score.values(), *audit["scores"].values()]):
            raise ValueError("Invalid accuracy")
        if not all(
            math.isfinite(v) and v >= 0
            for v in [*row["cpu"].values(), audit["cpu"], row["review_seconds"]]
        ):
            raise ValueError("Invalid cost")
        costs["training"] += sum(row["cpu"].values())
        costs["audit"] += audit["cpu"]
        costs["cli_wall"] += row["review_seconds"]
        counts["refits"] += len(audit["scores"])
        if row["name"] == "ionosphere":
            continue
        # Exploratory removals after the registered comparison.
        kept["gap_only"] = kept["weight" if row["gap"] >= 0.1 else "shrink"]
        kept["loss_only"] = kept["weight" if row["loss"] else "shrink"]
        counts["losses"] += row["loss"]
        counts["proposed_weight"] += more == "weight"
        for k in ("shrink", "weight"):
            counts["changed_vs_" + k] += kept[k] != kept["history"]
        rows.setdefault(row["name"], {})[row["seed"]] = [
            audit["scores"][kept.get(k, k)] for k in policies
        ]
    values = np.array([[r[731], r[732]] for r in rows.values()])
    means = values.mean(axis=1)
    contrasts = {}
    for i, k in enumerate(policies[:-1]):
        delta = means[:, -1] - means[:, i]
        draws = np.random.default_rng(73).choice(delta, (10000, len(delta))).mean(1)
        contrasts[k] = dict(
            gain=float(delta.mean()),
            interval=np.quantile(draws, [0.025, 0.975]).tolist(),
            by_seed=(values[:, :, -1] - values[:, :, i]).mean(axis=0).tolist(),
            wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            losses=int((delta < 0).sum()),
            nonzero={name: float(v) for name, v in zip(rows, delta) if v != 0},
        )
    return dict(
        counts=counts,
        costs=costs,
        means=dict(zip(policies, means.mean(axis=0).tolist())),
        contrasts=contrasts,
    )


if __name__ == "__main__":
    folder = Path(__file__).parent
    print(
        json.dumps(
            summarize(
                (folder / "choices.json").read_bytes(),
                json.loads((folder / "results.json").read_bytes()),
            ),
            indent=2,
        )
    )
