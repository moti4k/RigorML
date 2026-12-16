"""Sensitivity of the fixed three-trial decision to the development split alone."""

from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import log_loss

from .evaluate import verify_lock
from .freeze import read
from .tasks import (
    TARGETS,
    MENU,
    load,
    split,
    manifest,
    folds,
    subset,
    predict,
    save,
    digest,
)


def measure(root):
    lock = (root / "lock").read_text().strip()
    verify_lock(root, lock)
    out = {}
    for s in manifest():
        if s["id"] not in TARGETS:
            continue
        dev, _ = split(load(root / "raw", s))
        x, y, _ = dev
        by_seed = {}
        for seed in (3912, 3922):
            start = perf_counter()
            cv = folds(dev, 3, seed)
            values = {}
            for name in MENU:
                p = np.full(len(y), np.nan)
                for a, b in cv:
                    p[b] = predict(subset(dev, a), x.iloc[b], name)
                values[name] = float(log_loss(y, p))
            by_seed[str(seed)] = dict(loss=values, seconds=perf_counter() - start)
        out[str(s["id"])] = by_seed
    return dict(lock=lock, results=out)


def replay(root):
    plan = read(root / "orders.json")
    scores = read(root / "scores.json")
    extra = read(root / "stress.json")
    if extra["lock"] != digest(plan) or scores["lock"] != digest(plan):
        raise ValueError("Mismatched reader order")
    first = {}
    for seed in ("3902", "3912", "3922"):
        rows = {}
        for name, policy in plan["orders"].items():
            if name == "linear":
                continue
            chosen = []
            held = []
            for i, task in scores["tasks"].items():
                dev = (
                    {k: v["loss"] for k, v in task["development"].items()}
                    if seed == "3902"
                    else extra["results"][i][seed]["loss"]
                )
                if set(dev) != set(MENU) or not np.isfinite(list(dev.values())).all():
                    raise ValueError("Missing or nonfinite scores")
                winner = min(policy[i], key=dev.get)
                chosen.append(winner)
                held.append(task["audit"][winner]["loss"])
            first.setdefault(name, chosen)
            rows[name] = dict(
                loss=float(np.mean(held)),
                selected=chosen,
                switches=sum(a != b for a, b in zip(first[name], chosen, strict=True)),
            )
        yield seed, rows


if __name__ == "__main__":
    root = Path(".")
    save(root / "stress.json", measure(root))
