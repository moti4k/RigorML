"""Post-study sensitivity. Pay for randomized feedback on 5 or 25 of the 125 menus per task."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from ml_system.auto import horizon, horizon_review, seal
from . import replay, extract

COUNTS = (5, 25)
PIN = "e5df443e3606ed19e12878fc58e855e10109ed561503366e1f87da9c40a04237"


def sampled(name, n):
    if n not in COUNTS:
        raise ValueError("Unregistered sample size")
    return set(
        sorted(
            range(125), key=lambda j: sha256(f"extra31/{name}/{j}".encode()).digest()
        )[:n]
    )


def schedule(data, n):
    tasks = data["tasks"]
    names = replay.order(tasks)
    groups = replay.menus()
    histories = [
        dict(
            scope=replay.contract(menu),
            races=[
                replay.observed(replay.pilot(name, tasks[name], menu), tasks[name])
                for name in names[:10]
            ],
        )
        for menu in groups
    ]
    result = {}
    for name in names[10:]:
        row = tasks[name]
        extra = sampled(name, n)
        decisions = []
        for i, menu in enumerate(groups):
            p = replay.pilot(name, row, menu)
            profile = horizon.estimate(p, histories[i])
            leader = min(menu, key=lambda m: (-p["scores"][m][1], m))
            pair = [leader, next(m for m in profile["order"] if m != leader)]
            choice = replay.freeze(p, row, pair)
            choice["extra"] = 0
            if i in extra:
                _, histories[i] = horizon_review.review(
                    p,
                    histories[i],
                    profile,
                    dict(scope=p["scope"], race=replay.observed(p, row)),
                )
                # Feedback arrives after the choice. Never charge the two finalists twice.
                choice["extra"] = sum(
                    row["seconds"][int(m[1:])][1] - p["seconds"][m]
                    for m in menu
                    if m not in pair
                )
            decisions.append(choice)
        result[name] = decisions
    return result


def source():
    return dict(script=seal.sha(__file__), original=replay.sources(), validation=PIN)


def audit(prediction, archive, expected):
    locked = seal.load(prediction, expected)
    if locked["source"] != source():
        raise ValueError("Sparse policy changed")
    scores = extract.project(archive, test=True)
    records = {}
    for key, plans in locked["plans"].items():
        records[key] = {}
        for name, choices in plans.items():
            value = mean(
                float(
                    scores[name][int(c["model"][1:]), extract.EPOCHS.index(c["epoch"])]
                )
                for c in choices
            )
            records[key][name] = dict(
                test=value,
                seconds=sum(c["seconds"] for c in choices),
                extra=sum(c["extra"] for c in choices),
            )
    return dict(source=source(), decision=expected, records=records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("validation", type=Path)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--expect")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if a.archive or a.out or a.expect:
        if not (a.archive and a.out and a.expect):
            cli.error("Supply all three grading arguments")
        print(seal.save(a.out, audit(a.predictions, a.archive, a.expect)))
    else:
        d = seal.load(a.validation, PIN)
        print(
            seal.save(
                a.predictions,
                dict(source=source(), plans={str(n): schedule(d, n) for n in COUNTS}),
            )
        )
