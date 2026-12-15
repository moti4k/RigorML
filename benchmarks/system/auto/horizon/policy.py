"""Frozen rules. The scheduler sees completed observations only."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
from time import process_time

from ml_system.auto import horizon, seal
from ml_system.idea_memory import fingerprint

HERE = Path(__file__).parent
PREV = HERE.parent / "fidelity"
STEPS = [16, 64, 256, 1024]
CAPS = [4, 8, 16]
POLICIES = ["breadth", "cut", "rank", "forecast"]
SEEDS = [3101, 3102]
ALLOWANCE = 0.05
SCOPE = dict(
    domain="offline-trace",
    metric="log_loss",
    direction="min",
    baseline="ucr-eight-v1",
    design="adam16-whole-trace-nats-log-classes-v1",
    stages=STEPS,
    margin=0.005,
)
INPUTS = {
    "curves": "43b2a443dae88355c93f60b4eb6574657cf11ffa860a82edfa69ca51e90ec7f9",
    "long": "a79789fb85775ab22da9be9336db420e4c8acecc175e40c25de7282a82bc9ba9",
}


def history():
    old, extra = [
        seal.load(PREV / (k + ".json"), v)["cases"] for k, v in INPUTS.items()
    ]
    rows = []
    for c, later in zip(old, extra, strict=True):
        if (c["name"], c["seed"]) != (later["name"], later["seed"]):
            raise ValueError("Mismatched history")
        scores = {}
        for k, r in c["curves"]["full"].items():
            checkpoints = {**r["curve"], **later["recipes"][k]["endpoints"]}
            scores[k] = [checkpoints[str(n)]["loss"] for n in STEPS]
        rows.append(
            dict(
                family=c["name"],
                panel="development",
                seed=c["seed"],
                split_sha256=fingerprint([c["name"], c["split"]]),
                unit=log(len(c["classes"])),
                scores=scores,
            )
        )
    return dict(scope=SCOPE, races=rows)


def pilot(meta, prefix):
    return dict(
        scope=SCOPE,
        family=meta["name"],
        panel="development",
        seed=meta["seed"],
        exclude=[],
        split_sha256=meta["split"],
        unit=log(meta["classes"]),
        scores={k: [r[str(n)]["loss"] for n in STEPS[:2]] for k, r in prefix.items()},
        seconds={
            k: sum(r[str(n)]["seconds"] for n in STEPS[:2]) for k, r in prefix.items()
        },
    )


def trial_order(meta, menu):
    return sorted(
        menu,
        key=lambda k: sha256(f"{meta['name']}-{meta['seed']}-{k}".encode()).digest(),
    )


def schedule(policy, meta, menu):
    """Yield the next block. Send only completed loss and elapsed CPU back."""
    if policy not in POLICIES:
        raise ValueError("Unknown strategy")
    order = trial_order(meta, menu)
    prefix = {k: {} for k in order}
    for n in STEPS[:2]:
        for k in order:
            prefix[k][str(n)] = yield k, n
    ranking = sorted(order, key=lambda k: (prefix[k]["64"]["loss"], k))
    if policy == "breadth":
        for n in STEPS[2:]:
            for k in order:
                yield k, n
    elif policy == "cut":
        reached = {}
        for k in ranking[:2]:
            reached[k] = yield k, 256
        yield min(reached, key=lambda k: (reached[k]["loss"], k)), 1024
    else:
        if policy == "forecast":
            ranking = horizon.estimate(pilot(meta, prefix), history())["order"]
            if set(ranking) != set(order):
                raise ValueError("Unavailable or incomplete forecast")
        for k in ranking:
            yield k, 256
            yield k, 1024


def replay(c, policy, cap, timed=False):
    begin = process_time()
    meta = {k: c[k] for k in ("name", "seed", "classes", "split")}
    driver = schedule(policy, meta, list(c["curves"]))
    receipt = None
    spent = c["setup"] + ALLOWANCE
    if spent >= cap:
        raise ValueError("Setup alone exceeded the budget")
    loss, key, step = float("inf"), None, 0
    visited = []
    timeout = None
    while True:
        try:
            k, n = driver.send(receipt)
        except StopIteration:
            break
        row = c["curves"][k][str(n)]
        cost = row["seconds"]
        if not 0 < cost < 1e6:
            raise ValueError("Invalid CPU time")
        if spent + cost > cap:
            timeout = [k, n]
            spent = cap
            break
        spent += cost
        receipt = dict(loss=row["loss"], seconds=cost)
        visited.append([k, n])
        if (row["loss"], k, n) < (loss, key, step):
            loss, key, step = row["loss"], k, n
    measurement = process_time() - begin
    if timed and measurement > ALLOWANCE:
        raise ValueError(
            f"{policy} scheduler exceeded overhead allowance: {measurement}"
        )
    record = dict(
        used=spent,
        visited=visited,
        timeout=timeout,
        ready=len(visited) >= 2 * len(c["curves"]),
        checkpoint=[key, step],
        loss=loss if key else log(c["classes"]),
    )
    return record, measurement


def freeze(curves, timed=False):
    panel = json.loads((HERE / "panel.json").read_bytes())
    if [(c["name"], c["seed"]) for c in curves["cases"]] != [
        (n, s) for n in panel for s in SEEDS
    ]:
        raise ValueError("Missing or reordered cases")
    choices = []
    duration = []
    for c in curves["cases"]:
        # For diagnostic Brier evaluation, outside the simulated budget.
        pred = horizon.estimate(pilot(c, c["curves"]), history())
        menu = {
            k: {field: f[field] for field in ("estimated_rate", "historical_rate")}
            for k, f in pred["forecasts"].items()
        }
        policy_rows = {}
        for cap in CAPS:
            sub = {}
            for key in POLICIES:
                entry, cost = replay(c, key, cap, timed)
                sub[key] = entry
                duration.append(cost)
            policy_rows[str(cap)] = sub
        choices.append(
            dict(name=c["name"], seed=c["seed"], probability=menu, choices=policy_rows)
        )
    return choices, max(duration)


def sources():
    return dict(
        panel=seal.sha(HERE / "panel.json"),
        protocol=seal.sha(HERE / "PROTOCOL.md"),
        files={
            p.name: seal.sha(p)
            for p in (
                HERE / "collect.py",
                HERE / "policy.py",
                HERE / "grade.py",
                HERE / "report.py",
                PREV / "fit.py",
                Path(horizon.__file__),
            )
        },
        history=INPUTS,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--expect", required=True)
    a = cli.parse_args()
    traces = seal.load(a.folder / "curves.json", a.expect)
    if traces["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    choices, duration = freeze(traces, True)
    print(
        seal.save(
            a.folder / "selected.json",
            dict(curves=a.expect, cases=choices, max_cpu=duration),
        )
    )
