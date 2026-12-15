"""Seal equal-budget allocation policies using Card development context and timing quotes only."""

import argparse
from hashlib import sha256
from math import ceil
from pathlib import Path

from ml_system.auto import odds, allocate, seal
from .freeze import panel, identity


def signature():
    return dict(
        code=seal.sha(__file__),
        history=seal.sha(odds.CATALOG),
        odds=seal.sha(odds.__file__),
        optimizer=seal.sha(allocate.__file__),
    )


def policies(bids, cap, followup):
    def greedy(seq):
        spent, picks = 0, []
        for b in seq:
            if spent + b["seconds"] <= cap:
                spent += b["seconds"]
                picks.append(b["id"])
        return picks

    result = dict(
        history=[b["id"] for b in allocate.select(bids, cap)],
        cheapest=greedy(sorted(bids, key=lambda x: x["seconds"])),
        fixed=greedy(sorted(bids, key=lambda x: sha256(x["id"].encode()).hexdigest())),
        card=[],
        unlimited=[b["id"] for b in bids],
    )

    if followup:
        # Offer each family one representative before buying more seeds.
        first = allocate.select(
            [dict(b, branch=b["id"].rsplit("-", 1)[0]) for b in bids], cap
        )
        chosen = [b["id"] for b in first]
        remaining = cap - sum(b["seconds"] for b in first)
        extra = allocate.select([b for b in bids if b["id"] not in chosen], remaining)
        result["coverage"] = chosen + [b["id"] for b in extra]
    return result


def plan(root, expect, followup=False):
    _, _, CASES = panel(followup)
    lock = seal.load(root / "lock.json", expect)
    if lock["source"] != identity(followup) or len(lock["cases"]) != len(CASES):
        raise ValueError("Unexpected experiment")
    index = odds.index(odds.corpus())
    bids = []
    for i, case in enumerate(lock["cases"]):
        name, seed = CASES[i]
        if [name, seed] != case["task"]:
            raise ValueError("Task changed")
        record = seal.load(
            root / str(i) / "card/decision.json", case["arms"]["card"]["receipt"]
        )
        samples = record["decision"]["comparisons"]
        sample = samples[0] if samples else dict(family=record["config"]["family"])
        if sample["family"] != name:
            raise ValueError("Family mismatch")
        context = dict(sample, baseline="arena16-ordinary8")
        evidence = (
            odds.estimate(index, context, "quality11.stack")
            if samples
            else dict(mass=0, probability=None)
        )
        prob = evidence["probability"]
        key = f"{name}-{seed}"
        # The time quote is known to every policy. A repeat pays for a full new run.
        bids.append(
            dict(
                id=key,
                branch=key,
                seconds=ceil(case["arms"]["quality"]["cpu"] * 1000),
                utility=prob["win"] if prob else 0.1,
                support=evidence["mass"],
            )
        )
    cap = sum(i["seconds"] for i in bids) // 2
    return dict(
        lock=expect,
        source=signature(),
        budget_ms=cap,
        bids=bids,
        followup=followup,
        picks=policies(bids, cap, followup),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--expect", required=True)
    cli.add_argument("--followup", action="store_true")
    args = cli.parse_args()
    print(
        seal.save(
            args.root / "choices.json", plan(args.root, args.expect, args.followup)
        )
    )
