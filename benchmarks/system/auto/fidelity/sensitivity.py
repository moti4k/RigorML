"""Run from the RigorML checkout with the checkout on PYTHONPATH. Read TRAIN only."""

import json
from hashlib import sha256
from statistics import mean, median

from ml_system.auto.seal import load
from .report import PINS, HERE


def inputs():
    curves = load(HERE / "curves.json", PINS["curves"])
    panel = load(HERE / "panel.json", curves["source"]["panel"])
    return curves, panel


methods = ["deep", "late", "successive", "diverse"]


def simulate(case, method, budget):
    records = {
        k: {int(n): r for n, r in d["curve"].items()}
        for k, d in case["curves"]["full"].items()
    }
    prefix = {k: 0 for k in records}
    elapsed = 0
    best = float("inf")
    seen = {}

    def step(k, n):
        nonlocal elapsed, best
        t = prefix[k]
        delta = records[k][n]["cpu"] - (records[k][t]["cpu"] if t else 0)
        assert delta > 0
        if elapsed + delta > budget:
            elapsed = budget
            raise TimeoutError
        elapsed += delta
        prefix[k] = n
        best = min(best, records[k][n]["loss"])
        seen[k] = records[k][n]["loss"]

    def rank(keys):
        return sorted(keys, key=lambda k: (seen[k], k))

    try:
        # Fixed, seeded order independent of the losses.
        for k in sorted(
            records,
            key=lambda k: sha256(
                f"{case['name']}-{case['seed']}-{k}".encode()
            ).digest(),
        ):
            step(k, 16)
        order = rank(records)
        if method == "late":
            second = order
        elif method == "successive":
            second = order[:4]
        elif method == "diverse":
            second = [
                k
                for i, k in enumerate(order)
                if not any(j.split("-")[0] == k.split("-")[0] for j in order[:i])
            ]
        else:
            assert method == "deep"
            second = []
        for k in second:
            step(k, 64)
        for k in rank(second):
            step(k, 256)
        for k in order:
            if k not in second:
                step(k, 64)
                step(k, 256)
    except TimeoutError:
        pass
    ref = min(r[n]["loss"] for r in records.values() for n in (16, 64, 256))
    assert best >= ref and best < float("inf") and elapsed <= budget
    return dict(
        name=case["name"],
        seed=case["seed"],
        seconds=elapsed,
        steps=prefix,
        best=best,
        ref=ref,
        gap=best - ref,
    )


def replay():
    curves, panel = inputs()
    report = []
    for side in ("development", "replication"):
        for cap in (1, 2, 4):
            for method in methods:
                cases = [
                    simulate(c, method, cap)
                    for c in curves["cases"]
                    if panel[c["name"]]["subset"] == side
                ]
                gaps = [
                    mean(x["gap"] for x in cases if x["name"] == n)
                    for n in sorted(set(x["name"] for x in cases))
                ]
                report.append(
                    dict(
                        side=side,
                        cap=cap,
                        policy=method,
                        mean=mean(gaps),
                        median=median(gaps),
                        hits=sum(c["gap"] == 0 for c in cases),
                        cases=cases,
                    )
                )
    return report


def linear():
    _, panel = inputs()
    rows = load(
        HERE / "ridge.json",
        "a1b188a1e2da70f0137e598e8500582e61c64ca09d2933b909674f952c31138d",
    )
    if [r["family"] for r in rows] != list(panel):
        raise ValueError("Wrong linear panel")
    comparisons = {}
    for part in ("quarter", "half"):
        records = []
        for r in rows:
            scores = r["scores"]
            order = sorted(scores, key=lambda k: (scores[k][part]["loss"], k))
            best = min(scores, key=lambda k: (scores[k]["full"]["loss"], k))
            gap = (
                min(scores[k]["full"]["loss"] for k in order[:2])
                / scores[best]["full"]["loss"]
                - 1
            )
            records.append(
                dict(name=r["family"], miss=best not in order[:2], regret=gap)
            )
        comparisons[part] = dict(
            misses=sum(t["miss"] for t in records),
            serious=sum(t["regret"] > 0.01 for t in records),
            tasks=records,
        )
    return dict(
        results=comparisons,
        monotone=sum(r["improves_both_times"] for r in rows),
        max_residual=max(
            x["residual"]
            for r in rows
            for v in r["scores"].values()
            for x in v.values()
        ),
    )


if __name__ == "__main__":
    print(json.dumps(dict(cpu=replay(), linear=linear()), indent=2, allow_nan=False))
