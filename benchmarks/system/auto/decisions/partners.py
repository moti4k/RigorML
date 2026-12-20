"""Cross-family development replay using only the two pinned full-fit curve files."""

from collections import defaultdict
from itertools import combinations
from statistics import fmean, median
import json

from benchmarks.system.auto.horizon import policy
from ml_system.auto import challenger, seal

GROUPS = (
    ("ECG200", "MedicalImages", "DistalPhalanxOutlineCorrect"),
    ("CricketX", "UWaveGestureLibraryX"),
    ("SyntheticControl", "TwoPatterns"),
    (
        "Wafer",
        "FordA",
        "ChlorineConcentration",
        "ElectricDevices",
        "Trace",
        "Earthquakes",
    ),
    ("OSULeaf", "SwedishLeaf", "Fish", "Yoga", "Ham", "Strawberry"),
)


def pairs(pilot, archive):
    """No target endpoint, runtime after the pilot or sibling traces are inputs."""
    result = challenger.recommend(pilot, archive)
    leader = result["leader"]
    scores = pilot["scores"]
    others = sorted(set(scores) - {leader})
    history = [
        challenger.ranks({k: v[-1] for k, v in row["scores"].items()})
        for row in archive["races"]
    ]
    # Exactly two seeds per training task. No target family rows are in this archive.
    blind = min(
        combinations(sorted(scores), 2),
        key=lambda pair: fmean(min(row[k] for k in pair) for row in history),
    )
    fastest = min(others, key=lambda k: (scores[k][1] / scores[k][0], k))
    return dict(
        top=[leader, result["next_by_score"]],
        slope=[leader, fastest],
        history=list(blind),
        individual=[leader, result["next_by_single_forecast"]],
        uniform=[leader, result["next_without_similarity"]],
        paired=result["pair"],
    )


def inputs(step):
    if step not in (64, 256):
        raise ValueError("Use one of the recorded pilot lengths")
    old, long = [
        seal.load(policy.PREV / f"{name}.json", policy.INPUTS[name])["cases"]
        for name in ("curves", "long")
    ]
    groups = {t: block for block in GROUPS for t in block}
    times = (step // 4, step, 1024)
    scope = dict(policy.SCOPE, stages=list(times))
    rows = {}
    costs = {}
    for c, later in zip(old, long, strict=True):
        task, seed = key = c["name"], c["seed"]
        if key in rows or (later["name"], later["seed"]) != key:
            raise ValueError("Duplicate or misaligned curves")
        curves = {
            k: {**v["curve"], **later["recipes"][k]["endpoints"]}
            for k, v in c["curves"]["full"].items()
        }
        costs[key] = {
            k: (v[str(step)]["cpu"], v["1024"]["cpu"]) for k, v in curves.items()
        }
        rows[key] = dict(
            family=task,
            seed=seed,
            panel="development",
            unit=policy.log(len(c["classes"])),
            split_sha256=policy.fingerprint([task, c["split"]]),
            scores={k: [v[str(t)]["loss"] for t in times] for k, v in curves.items()},
        )
    if set(rows) != {(name, seed) for name in groups for seed in (3001, 3002)}:
        raise ValueError("Require both seeds of each recorded task")
    for key, row in rows.items():
        blocked = groups[key[0]]
        pilot = dict(
            row,
            scores={k: s[:2] for k, s in row["scores"].items()},
            seconds={k: v[0] for k, v in costs[key].items()},
            scope=scope,
            exclude=list(blocked),
        )
        history = dict(
            scope=scope,
            races=[r for r in rows.values() if r["family"] not in blocked],
        )
        yield pilot, history, row, costs[key]


def assess(step):
    records = []
    for pilot, archive, target, costs in inputs(step):
        picks = pairs(pilot, archive)
        losses = {k: v[-1] for k, v in target["scores"].items()}
        optimum = min(losses.values())
        bills = {}
        for rule, selected in picks.items():
            if len(set(selected)) != 2:
                raise ValueError("Require two distinct finalists")
            loss = min(losses[k] for k in selected)
            bills[rule] = dict(
                pair=selected,
                loss=loss,
                regret=100 * (loss / optimum - 1),
                seconds=sum(v[int(k in selected)] for k, v in costs.items()),
            )
        records.append(dict(task=pilot["family"], seed=pilot["seed"], rules=bills))
    summary = {}
    for rule in records[0]["rules"]:
        group = defaultdict(list)
        for row in records:
            group[row["task"]].append(row["rules"][rule]["regret"])
        by_task = {k: fmean(values) for k, values in group.items()}
        worst = max(by_task, key=by_task.get)
        base = summary["top"]["by_task"] if rule != "top" else by_task
        gaps = [v - base[name] for name, v in by_task.items()]
        deleted = [fmean(gaps[:i] + gaps[i + 1 :]) for i in range(len(gaps))]
        summary[rule] = dict(
            mean=fmean(by_task.values()),
            median=median(by_task.values()),
            worst=by_task[worst],
            worst_task=worst,
            misses=sum(row["rules"][rule]["regret"] > 1 for row in records),
            seconds=sum(row["rules"][rule]["seconds"] for row in records),
            wins=sum(d < 0 for d in gaps),
            ties=gaps.count(0),
            losses=sum(d > 0 for d in gaps),
            omit_one_change=[min(deleted), max(deleted)],
            omit_block_change=[
                fmean(g for k, g in zip(by_task, gaps, strict=True) if k not in block)
                for block in GROUPS
            ],
            mean_raw_loss_change=fmean(
                row["rules"][rule]["loss"] - row["rules"]["top"]["loss"]
                for row in records
            ),
            by_task=by_task,
        )
    a, b = summary["paired"], summary["top"]
    return dict(
        qualifies=a["mean"] < b["mean"]
        and a["misses"] < b["misses"]
        and a["worst"] <= b["worst"],
        changed_by_similarity=sum(
            row["rules"]["uniform"]["pair"] != row["rules"]["paired"]["pair"]
            for row in records
        ),
        summary=summary,
        races=records,
    )


if __name__ == "__main__":
    results = {step: assess(step) for step in (64, 256)}
    print(json.dumps(results, indent=2, allow_nan=False))
