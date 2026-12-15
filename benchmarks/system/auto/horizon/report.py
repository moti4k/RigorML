"""Audit the pinned replay and summarize policy and prediction quality per task."""

from collections import defaultdict
import json
from statistics import mean, median
from math import log
import numpy as np

from ml_system.auto import seal
from . import policy


def archives(root=policy.HERE):
    pins = json.loads((root / "receipts.json").read_bytes())
    curves, decisions, audit = [
        seal.load(root / (k + ".json"), pins[k])
        for k in ("curves", "selected", "audit")
    ]
    if (
        curves["sources"] != policy.sources()
        or decisions["curves"] != pins["curves"]
        or audit["selected"] != pins["selected"]
        or policy.freeze(curves)[0] != decisions["cases"]
        or decisions["max_cpu"] > policy.ALLOWANCE
        or curves["parity"] > 1e-6
    ):
        raise ValueError("Check pins, policy and continuation")
    return curves, decisions, audit


def contrast(deltas):
    diff = list(deltas.values())
    samples = (
        np.random.default_rng(3111).choice(diff, size=(10000, len(diff))).mean(axis=1)
    )
    return dict(
        mean=mean(diff),
        median=median(diff),
        wins=sum(x < 0 for x in diff),
        ties=diff.count(0),
        losses=sum(x > 0 for x in diff),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        largest_regression=max(diff),
        worst_task=max(deltas, key=deltas.get),
        per_task=deltas,
    )


def brier(c, d):
    level = log(c["classes"])
    best = min(
        r[str(n)]["loss"] for r in c["curves"].values() for n in policy.STEPS[:2]
    )
    outcomes = {
        k: (best - min(r[str(n)]["loss"] for n in policy.STEPS[2:])) / level
        > policy.SCOPE["margin"]
        for k, r in c["curves"].items()
    }
    return {
        f: mean((d["probability"][k][f] - v) ** 2 for k, v in outcomes.items())
        for f in ("estimated_rate", "historical_rate")
    }


def evaluate(curves, decisions, audit):
    groups = defaultdict(list)
    overlap = {}
    for c, d, a in zip(
        curves["cases"], decisions["cases"], audit["cases"], strict=True
    ):
        if (d["name"], d["seed"]) != (a["name"], a["seed"]):
            raise ValueError("Unpaired audit")
        groups[c["name"]].append((c, d, a, brier(c, d)))
        if a["removed"]:
            overlap[c["name"]] = a["removed"]
    all_rows = [row for rows in groups.values() for row in rows]
    mse = {
        k: mean(r[3][k] for r in all_rows)
        for k in ("estimated_rate", "historical_rate")
    }
    report = {}
    for seconds in policy.CAPS:
        cap = str(seconds)

        def aggregate(key, field):
            return {
                name: mean(row[2]["results"][cap][key][field] for row in pair)
                for name, pair in groups.items()
                if all(row[2]["results"][cap][key][field] is not None for row in pair)
            }

        losses = {k: aggregate(k, "loss") for k in policy.POLICIES}
        clean = {k: aggregate(k, "clean") for k in policy.POLICIES}
        comparisons = {
            k: contrast({n: losses["forecast"][n] - v for n, v in vals.items()})
            for k, vals in losses.items()
            if k != "forecast"
        }
        report[cap] = dict(
            mean_loss={k: mean(rows.values()) for k, rows in losses.items()},
            per_task=losses,
            vs=comparisons,
            clean_vs_rank=contrast(
                {n: clean["forecast"][n] - v for n, v in clean["rank"].items()}
            )
            if clean["rank"]
            else None,
            cpu={
                k: mean(row[1]["choices"][cap][k]["used"] for row in all_rows)
                for k in losses
            },
            unfinished_pilots=sum(
                not r[1]["choices"][cap]["rank"]["ready"] for r in all_rows
            ),
            timeouts={
                k: sum(r[1]["choices"][cap][k]["timeout"] is not None for r in all_rows)
                for k in losses
            },
        )
    primary = report["8"]["vs"]["rank"]
    gates = dict(
        upper_below_zero=primary["ci95"][1] < 0,
        brier=mse["estimated_rate"] < mse["historical_rate"],
        breadth=report["8"]["vs"]["breadth"]["mean"] < 0,
        cut=report["8"]["vs"]["cut"]["mean"] < 0,
        regression=primary["largest_regression"] <= 0.05,
    )
    cpu = {
        k: sum(
            r[k]
            for c in curves["cases"]
            for t in c["curves"].values()
            for r in t.values()
        )
        for k in ("train", "init", "validate", "save")
    }
    cpu.update(setup=sum(c["setup"] for c in curves["cases"]), audit=audit["audit_cpu"])
    return dict(
        budgets=report,
        brier=mse,
        gates=gates,
        eligible_for_replication=all(gates.values()),
        overlaps=overlap,
        measured_cpu=cpu,
        parity=curves["parity"],
        max_planner=decisions["max_cpu"],
        missing_check_classes=sorted(
            {c["name"] for c in curves["cases"] if c["check_classes"] < c["classes"]}
        ),
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(*archives()), indent=2, sort_keys=True, allow_nan=False))
