"""Seal three equal-update policies and the full-development selection before reading TEST."""

import argparse
from pathlib import Path
from ml_system.auto.seal import load, save, sha


def decisions(case):
    curves = case["curves"]["full"]

    def rank(keys, step):
        return sorted(keys, key=lambda k: (curves[k]["curve"][str(step)]["loss"], k))

    first = rank(curves, 16)
    families = {k.split("-")[0] for k in first}
    protected = [
        next(k for k in first if k.split("-")[0] == f) for f in sorted(families)
    ]
    choices = {}
    for name, pool, count in (
        ("late", first, 2),
        ("successive", first[:4], 3),
        ("diverse", protected, 3),
        ("exhaustive", first, len(first)),
    ):
        finalists = rank(pool, 64)[:count]
        terminal = {
            k: 256 if k in finalists else 64 if k in pool else 16 for k in first
        }
        if sum(terminal.values()) != (2048 if name == "exhaustive" else 896):
            raise ValueError("Different training budget")
        cost = sum(curves[k]["curve"][str(v)]["cpu"] for k, v in terminal.items())
        choices[name] = dict(
            selected=rank(finalists, 256)[0],
            finalists=finalists,
            through64=pool,
            updates=sum(terminal.values()),
            estimated_fit_cpu=cost,
        )
    return choices


def freeze(path, expect):
    from .fit import FILES, SEEDS, RECIPES, source

    archive = load(path / "curves.json", expect)
    if archive["source"] != source():
        raise ValueError("Training protocol changed")
    policy = []
    keys = [(name, s) for name in FILES for s in SEEDS]
    for case, (name, s) in zip(archive["cases"], keys, strict=True):
        if (case["name"], case["seed"]) != (name, s) or set(
            case["curves"]["full"]
        ) != set(RECIPES):
            raise ValueError("Wrong cases")
        policy.append(dict(name=name, seed=s, choices=decisions(case)))
    return save(
        path / "selected.json", dict(curves=expect, code=sha(__file__), cases=policy)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--expect", required=True)
    a = cli.parse_args()
    print(freeze(a.folder, a.expect))
