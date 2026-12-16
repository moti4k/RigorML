"""Recompute paired effects using exactly one difference per held-out family."""

import argparse
from pathlib import Path
import numpy as np
from .tasks import SOURCES, TARGETS, MENU, HERE, digest
from .freeze import read
from .evaluate import verify_lock

STUDY = HERE / "run"
TOLERANCE = 1e-10


def comparison(values, control):
    delta = np.asarray(control) - values
    if not np.isfinite(delta).all() or len(delta) != len(TARGETS):
        raise ValueError("Missing or invalid held-out scores")
    draws = np.random.default_rng(3903).choice(delta, size=(10000, len(delta)))
    return dict(
        loss=float(np.mean(values)),
        gain=float(delta.mean()),
        wins=int(sum(delta > TOLERANCE)),
        ties=int(sum(abs(delta) <= TOLERANCE)),
        losses=int(sum(delta < -TOLERANCE)),
        interval=np.quantile(draws.mean(1), [0.025, 0.975]).tolist(),
    )


def choices(order, development):
    if len(set(order)) != len(order) or not set(order) <= MENU.keys():
        raise ValueError("Invalid trial order")
    return order[0], min(order, key=lambda m: development[m]["loss"])


def validate(rows, columns):
    if set(rows) != set(columns):
        raise ValueError("Incomplete panel")
    for x in rows.values():
        if not (
            0 <= x["loss"] <= -np.log(1e-6) + 1e-9
            and 0 <= x["seconds"] < np.inf
            and len(x["prediction"]) == 64
        ):
            raise ValueError("Invalid measurement")


def summarize(root, lock):
    plan = verify_lock(root, lock)
    scores = read(root / "scores.json")
    if scores["lock"] != lock or tuple(scores["tasks"]) != tuple(map(str, TARGETS)):
        raise ValueError("Unmatched result set")
    inputs = read(root / "profiles.json")
    bank = inputs["bank"]
    if tuple(bank) != tuple(map(str, SOURCES)):
        raise ValueError("Unexpected history")
    for r in bank.values():
        validate(r["results"], MENU)
    for row in scores["tasks"].values():
        validate(row["development"], MENU)
        validate(row["audit"], MENU)
    methods = {}
    for policy, orders in plan["orders"].items():
        rows = []
        for i, task in scores["tasks"].items():
            dev, audit = task["development"], task["audit"]
            first, third = choices(orders[i], dev)
            rows.append(
                dict(
                    family=i,
                    first=first,
                    third=third,
                    one=audit[first]["loss"],
                    three=audit[third]["loss"],
                    one_s=audit[first]["seconds"],
                    three_s=audit[third]["seconds"]
                    + sum(dev[m]["seconds"] for m in orders[i]),
                )
            )
        methods[policy] = rows
    summary = {}
    for name, rows in methods.items():
        stats = dict(reader=plan["usage"][name], tasks=rows)
        for k in ("one", "three"):
            if name == "linear" and k == "three":
                continue
            stats[k] = comparison(
                [r[k] for r in rows], [r[k] for r in methods["global"]]
            )
            stats[k]["fit_seconds"] = sum(r[k + "_s"] for r in rows)
            stats[k]["changed"] = sum(
                r["first" if k == "one" else "third"]
                != b["first" if k == "one" else "third"]
                for r, b in zip(rows, methods["global"], strict=True)
            )
        summary[name] = stats
    cost = dict(
        source_profiles=sum(r["seconds"] for r in bank.values()),
        source_cv=sum(
            m["seconds"] for r in bank.values() for m in r["results"].values()
        ),
        target_profiles=sum(r["seconds"] for r in inputs["queries"].values()),
        target_grid=sum(
            m["seconds"]
            for row in scores["tasks"].values()
            for group in row.values()
            for m in group.values()
        ),
    )
    return dict(cost=cost, methods=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STUDY)
    opt = parser.parse_args()
    root = opt.root
    result = summarize(root, (root / "lock").read_text().strip())
    if (root / "result.sha256").exists() and digest(read(root / "scores.json")) != (
        root / "result.sha256"
    ).read_text().strip():
        raise ValueError("Measurements changed")
    print("loss / gain vs global / W-T-L / fit seconds")
    for key in ("one", "three"):
        print(key)
        for method, row in result["methods"].items():
            if key not in row:
                continue
            m = row[key]
            print(
                f"{method:12} {m['loss']:.6f} {m['gain']:+.6f} {m['wins']}-{m['ties']}-{m['losses']} {m['fit_seconds']:.2f}"
            )


if __name__ == "__main__":
    main()
