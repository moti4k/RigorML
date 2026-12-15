"""Reproducible route checks. All cards, data and choices are fixed before the first audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits

from examples.arena.make import example
from ml_system.auto import project
from ml_system.auto.seal import load, save, sha


def tasks():
    family = "factory"
    yield family, example().iloc[:-80], json.loads(Path("examples/arena/card.json").read_bytes())

    def build(domain, name, unit, frame, spec, goal, known, source="deterministic synthetic fixture"):
        return (
            name,
            frame,
            dict(
                domain=domain,
                goal=goal,
                unit=unit,
                known_at=known,
                failure_cost="Retain the starter if the paired check does not support a change",
                family=name,
                data_origin=source,
                trials=3,
                seconds=300,
                contract=dict(target="y", seed=181, **spec),
            ),
        )

    classification = dict(task="classification", split="iid", metric="log_loss")
    rng = np.random.default_rng(181)
    n = 504
    t = np.arange(n)
    v = np.cos(2 * np.pi * t / 12) + rng.normal(size=n)
    series = pd.DataFrame(dict(time=t[1:], observed=v[:-1], season=t[1:] % 12, y=v[1:]))
    yield build(
        "forecast",
        "season",
        "next value",
        series,
        dict(task="regression", metric="rmse", split="time", time="time", gap=2),
        "Predict the next reading",
        "Previous reading and calendar phase",
    )
    y = rng.integers(0, 2, size=n)
    s = np.where(y ^ rng.binomial(1, 0.15, size=n), "damaged", "intact")
    docs = pd.DataFrame(
        dict(note=[f"A shipment of parts arrived {v} at depot {k}" for v, k in zip(s, t)], y=y)
    )
    yield build(
        "text",
        "freight",
        "document",
        docs,
        classification,
        "Estimate a freight damage label",
        "One inspection note",
    )
    frame = pd.DataFrame(rng.normal(size=(n, 16)), columns=[f"x{i:02}" for i in range(16)])
    frame["y"] = (frame.x01 * frame.x02 + frame.x13 > 0).astype(int)
    yield build(
        "waveform",
        "sensor",
        "window",
        frame,
        classification,
        "Detect an event in a sensor window",
        "Samples observed before classification",
    )
    slate = pd.DataFrame(
        dict(group=np.repeat(np.arange(84), 6), quality=rng.normal(size=n), price=rng.normal(size=n))
    )
    slate["y"] = np.clip(np.rint(slate.quality - slate.price + rng.normal(size=n)), 0, 3)
    yield build(
        "ranking",
        "slates",
        "unseen slate",
        slate,
        dict(task="regression", split="group", group="group", metric="ndcg10"),
        "Order items by relevance",
        "Candidate attributes before display",
    )
    for loader, name, domain, unit in [
        (load_breast_cancer, "wisconsin", "table", "sample"),
        (load_digits, "digits", "image", "image"),
    ]:
        x, y = loader(return_X_y=True)
        frame = pd.DataFrame(x, columns=[f"x{i:02}" for i in range(x.shape[1])])
        frame["y"] = y
        yield build(
            domain,
            name,
            unit,
            frame,
            classification,
            "Check held-out class probabilities on " + name,
            "Numeric attributes of a single sample",
            "scikit-learn " + loader.__name__ + " bundled dataset",
        )


def run(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    locks = {}
    for name, data, card in tasks():
        src = folder / (name + ".csv")
        data.to_csv(src, index=False, mode="x")
        save(folder / (name + ".json"), card)
        receipt = project.freeze(folder / name, src, card)
        locks[name] = receipt
        print(name, receipt, flush=True)
    print(save(folder / "locks.json", locks))


def grade(folder, expect):
    locks = load(folder / "locks.json", expect)
    rows = []
    for name, _, card in tasks():
        src = folder / (name + ".csv")
        r = project.verify(folder / name, src, card, locks[name])
        a = r["audit"]
        # Reproduce the original unrestricted retrieval on the same cards.
        from ml_system.methods import rank

        query = " ".join(
            [
                card["goal"],
                card["domain"],
                card["contract"]["metric"],
                card["contract"]["split"],
                r["selected"],
            ]
        )
        old = rank(query, exclude=[card["family"]], limit=4)
        row = dict(
            unrestricted=[h["id"] for h in old],
            name=name,
            domain=card["domain"],
            metric=r["metric"],
            data=sha(src),
            choice=r["selected"],
            check=r["check"],
            audit=r["score"],
            starter=a["scores"]["strong"],
            trial_count=sum(t["fitted"] for t in a["funnel"].values()),
            changed=a["changed_predictions"],
            sources=[s["id"] for s in r["sources"]],
            seconds=r["seconds"],
            receipt=locks[name],
        )
        print(name, row["metric"], row["choice"], row["starter"], row["audit"], row["changed"], flush=True)
        rows.append(row)
    report = dict(choices=expect, rows=rows)
    path = folder / "routes.json"
    if path.exists():
        if json.loads(path.read_bytes()) != report:
            raise ValueError("Repeated measurements diverged")
    else:
        save(path, report)
    print(sha(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--expect")
    args = cli.parse_args()
    if args.expect:
        grade(args.folder, args.expect)
    else:
        run(args.folder)
