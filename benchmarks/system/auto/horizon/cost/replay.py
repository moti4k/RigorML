"""Replay a common CPU budget on development curves without opening outer labels."""

import argparse
import json
from pathlib import Path
from time import process_time_ns as now
from ml_system.auto import seal, horizon, horizon_review
from .curves import INPUTS, STAGES

SCOPE = dict(
    domain="table",
    metric="log_loss",
    direction="min",
    baseline="prefix12",
    design="forest-replay32",
    stages=STAGES,
    margin=0.005,
)


def prefix(r):
    return {k: x[:2] for k, x in r["scores"].items()}


def pilot(r):
    return dict(
        family=r["name"],
        split_sha256=r["split"],
        seed=32,
        panel="development",
        scores=prefix(r),
        seconds={k: sum(r["ns"][k][:2]) / 1e9 for k in r["scores"]},
        unit=r["unit"],
        scope=SCOPE,
        exclude=[],
    )


def rank(scores):
    return sorted(scores, key=lambda k: (scores[k][1], k))


def purchase(r, order, budget):
    if set(order) != set(r["scores"]) or len(set(order)) != len(order):
        raise ValueError("Invalid continuation order")
    if budget < 0:
        raise ValueError("Planning exceeded allowance")
    remaining = budget
    scores = prefix(r)
    paid = []
    for k in order:
        # The policy has committed to the order before any continuation.
        remaining -= r["ns"][k][2]
        if remaining < 0:
            remaining = 0
            break
        scores[k].append(r["scores"][k][2])
        paid.append(k)
    _, key, step = min(
        (q, k, j) for k, values in scores.items() for j, q in enumerate(values)
    )
    return dict(order=order, paid=paid, charge=budget - remaining, choice=[key, step])


def replay(data):
    archive = dict(scope=SCOPE, races=[])
    rows = data["records"]
    expected = [
        (t["name"], t["task"], f)
        for t in json.loads(INPUTS.read_bytes())
        for f in range(3)
    ]
    if [(r["name"], r["task"], r["fold"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered collection")
    bank = 0
    decisions = []
    for i, r in enumerate(rows):
        prefix_cost = sum(sum(a[:2]) for a in r["ns"].values())
        tic = now()
        baseline = rank(prefix(r))
        rank_ns = now() - tic
        tic = now()
        query = pilot(r)
        view = horizon.estimate(query, archive)
        if i < 15:
            obs = {k: query[k] for k in horizon.FIELDS}
            obs["scores"] = r["scores"]
            _, archive = horizon_review.review(
                query, archive, view, dict(scope=SCOPE, race=obs)
            )
            learn_ns = now() - tic
            full = sum(a[2] for a in r["ns"].values())
            few = sum(r["ns"][k][2] for k in baseline[:2])
            a = purchase(r, baseline, full)
            b = purchase(r, baseline, few)
            bank += full + learn_ns - few - rank_ns
            decisions.append(
                dict(
                    set="history",
                    archive=a,
                    rank=b,
                    common=r["prep"] + prefix_cost,
                    rank_ns=rank_ns,
                    archive_ns=learn_ns,
                    cap=full + learn_ns,
                )
            )
            continue
        if not view["order"]:
            raise ValueError("Insufficient independent histories")
        leader = rank(query["scores"])[0]
        order = [leader] + [k for k in view["order"] if k != leader]
        learn_ns = now() - tic
        room = prefix_cost * 8 // 10
        decisions.append(
            dict(
                set="transfer",
                common=r["prep"] + prefix_cost,
                cap=room,
                archive=purchase(r, order, room - learn_ns),
                rank=purchase(r, baseline, room + bank // 15 - rank_ns),
                sunk=purchase(r, baseline, room - rank_ns),
                rank_ns=rank_ns,
                archive_ns=learn_ns,
            )
        )
    return dict(savings=bank, rows=decisions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("curves", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--expect", required=True)
    a = cli.parse_args()
    data = seal.load(a.curves, a.expect)
    from . import curves

    if data["files"] != [seal.sha(INPUTS), seal.sha(curves.__file__)]:
        raise ValueError("Mismatched study")
    print(
        seal.save(
            a.out, dict(curves=a.expect, replay=seal.sha(__file__), **replay(data))
        )
    )
