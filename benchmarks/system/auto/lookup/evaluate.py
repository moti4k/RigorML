"""Only run after storing the decision hash outside of the work directory."""

import sys
from pathlib import Path
from .freeze import prepare_orders, read
from .tasks import (
    TARGETS,
    MENU,
    manifest,
    load,
    split,
    digest,
    evaluate,
    describe,
    save,
)


def verify_lock(root, expected):
    locked = read(root / "orders.json")
    if digest(locked) != expected:
        raise ValueError("Changed orders")
    replay = prepare_orders(root)
    if any(locked[k] != v for k, v in replay.items() if k != "usage"):
        raise ValueError("Changed experiment")
    return locked


def evaluate_all(root, raw, expected):
    verify_lock(root, expected)
    panel = read(root / "profiles.json")
    results = {}
    for s in manifest():
        if s["id"] not in TARGETS:
            continue
        i = str(s["id"])
        dev, test = split(load(raw, s))
        q = panel["queries"][i]
        if (
            q["dev"] != digest(dev[2].tolist())
            or panel["splits"][i]["audit"] != digest(test[2].tolist())
            or describe(dev) != q["profile"]
        ):
            raise ValueError("Development or assessment rows changed")
        development = {m: evaluate(dev, m) for m in MENU}
        audit = {m: evaluate(dev, m, test) for m in MENU}
        results[i] = dict(development=development, audit=audit)
        print(i, "assessed", flush=True)
    return dict(lock=expected, tasks=results)


if __name__ == "__main__":
    save("scores.json", evaluate_all(Path("."), Path("raw"), sys.argv[1]))
