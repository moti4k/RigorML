"""Simulate bounded training using the validation projection. The raw archive is never needed here."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from ml_system.auto import horizon, horizon_review, seal
from ml_system.idea_memory import fingerprint
from .extract import ARCHIVE, EPOCHS, COUNT

HERE = Path(__file__).parent
NAMES = ("rank", "fixed", "growing", "anchor", "fixed_anchor")
SIZE = 16


def sources():
    return dict(
        raw=ARCHIVE,
        files={
            p.name: seal.sha(p)
            for p in (
                HERE / "PROTOCOL.md",
                HERE / "extract.py",
                HERE / "replay.py",
                HERE / "grade.py",
                HERE / "summary.py",
                Path(horizon.__file__),
                Path(horizon_review.__file__),
            )
        },
    )


def order(names):
    return sorted(names, key=lambda x: sha256(f"rigor31/{x}".encode()).digest())


def menus():
    ids = sorted(range(COUNT), key=lambda x: sha256(f"menu31/{x}".encode()).digest())
    return [[f"c{j:04d}" for j in ids[k : k + SIZE]] for k in range(0, COUNT, SIZE)]


def contract(menu):
    return dict(
        domain="lcbench",
        baseline="menu-" + fingerprint(menu)[:20],
        design="LCBench-v1-MLP",
        metric="balanced_accuracy",
        direction="max",
        stages=EPOCHS,
        margin=0.005,
    )


def pilot(name, row, menu):
    return dict(
        scope=contract(menu),
        family=name,
        seed=0,
        unit=1,
        panel="development",
        exclude=[],
        split_sha256=fingerprint([ARCHIVE, name, row["task"]]),
        scores={m: row["scores"][int(m[1:])][:2] for m in menu},
        seconds={m: row["seconds"][int(m[1:])][0] for m in menu},
    )


def observed(p, row):
    result = {k: p[k] for k in horizon.FIELDS}
    result["scores"] = {m: row["scores"][int(m[1:])] for m in p["scores"]}
    return result


def choices(p, static, growing):
    rank = sorted(p["scores"], key=lambda m: (-p["scores"][m][1], m))
    a = static["order"]
    b = growing["order"]

    def anchor(r):
        return [rank[0], next(m for m in r if m != rank[0])]

    return dict(
        rank=rank[:2],
        fixed=a[:2],
        growing=b[:2],
        anchor=anchor(b),
        fixed_anchor=anchor(a),
    )


def freeze(p, row, pair):
    if len(set(pair)) != 2 or set(pair) - set(p["scores"]):
        raise ValueError("Invalid pair")
    scores = p["scores"].copy()
    elapsed = sum(p["seconds"].values())
    for name in pair:
        i = int(name[1:])
        elapsed += row["seconds"][i][1] - row["seconds"][i][0]
        scores[name] = row["scores"][i]
    _, model, index = min(
        (-s, k, j) for k, v in scores.items() for j, s in enumerate(v)
    )
    return dict(pair=pair, model=model, epoch=EPOCHS[index], seconds=elapsed)


def run(data):
    tasks = data["tasks"]
    names = order(tasks)
    groups = menus()
    initial = []
    for group in groups:
        rows = [observed(pilot(n, tasks[n], group), tasks[n]) for n in names[:10]]
        initial.append(dict(scope=contract(group), races=rows))
    history = initial.copy()
    decisions = {}
    for pos, name in enumerate(names[10:], start=10):
        row = tasks[name]
        # All choices for the task precede extending any archive with this task.
        pending = []
        for i, menu in enumerate(groups):
            p = pilot(name, row, menu)
            fixed = horizon.estimate(p, initial[i])
            growing = horizon.estimate(p, history[i])
            if fixed["families"] != 10 or growing["families"] != pos:
                raise ValueError("Unexpected family overlap")
            pending.append((p, fixed, growing, choices(p, fixed, growing)))
        result = []
        for i, (p, fixed, growing, pairs) in enumerate(pending):
            final = {key: freeze(p, row, choice) for key, choice in pairs.items()}
            truth = dict(scope=p["scope"], race=observed(p, row))
            report, history[i] = horizon_review.review(p, history[i], growing, truth)
            outcomes = report["realized"]

            def error(snapshot):
                return mean(
                    (v["estimated_rate"] - outcomes[k]) ** 2
                    for k, v in snapshot["forecasts"].items()
                )

            result.append(
                dict(
                    selected=final,
                    fixed_brier=error(fixed),
                    growing_brier=error(growing),
                    forecast=fingerprint(growing),
                    feedback=report["observed"],
                )
            )
        decisions[name] = dict(
            menus=result,
            task=row["task"],
            complete_seconds=sum(x[1] for x in row["seconds"]),
        )
    return dict(
        seed_tasks=names[:10],
        initial_seconds=sum(x[1] for n in names[:10] for x in tasks[n]["seconds"]),
        order=names[10:],
        configs=data["configurations"],
        decisions=decisions,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--expect", required=True)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    start = sources()
    study = run(seal.load(a.data, a.expect))
    if sources() != start:
        raise ValueError("Procedure changed")
    print(seal.save(a.out, dict(sources=start, projection=a.expect, study=study)))
