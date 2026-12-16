"""Freeze the five arms on each of four new panels and one previously scored source."""

import argparse
from pathlib import Path
import numpy as np
from ml_system.auto import angle_trial as trial, seal
from . import data
from .audit import compare, HERE


def source():
    return {
        f.name: seal.sha(f)
        for f in [
            HERE / name
            for name in [
                "PLAN.md",
                "FOLLOWUP.md",
                "data.py",
                "sources.json",
                "follow.py",
                "audit.py",
            ]
        ]
        + [Path(trial.__file__), Path(trial.panel.__file__)]
    }


def freeze(root, raw, download=False):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = source()
    paths = {}
    for key in [*data.TRANSFER, "m3"]:
        history = root / (key + ".json")
        digest = seal.save(history, data.history(raw, key, download))
        costs = {}
        for arm in trial.ARMS:
            costs[arm] = trial.run(
                history, root / (key + "-" + arm + ".json"), digest, arm
            )
        paths[key] = dict(history=digest, costs=costs)
    if source() != files:
        raise ValueError("Changed code")
    return seal.save(root / "frozen.json", dict(files=files, paths=paths))


def verify(root, raw, expected):
    locked = seal.load(root / "frozen.json", expected)
    if locked["files"] != source() or set(locked["paths"]) != set(
        [*data.TRANSFER, "m3"]
    ):
        raise ValueError("Changed experiment")
    duties = {}
    for key, record in locked["paths"].items():
        digest = record["history"]
        rows = seal.load(root / (key + ".json"), digest)
        if rows != data.history(raw, key):
            raise ValueError("Changed training rows")
        results = {}
        if set(trial.ARMS) != set(record["costs"]):
            raise ValueError("Changed set of controls")
        for arm, item in record["costs"].items():
            doc = seal.load(root / (key + "-" + arm + ".json"), item["receipt"])
            if (
                doc["arm"] != arm
                or doc["history"] != digest
                or set(doc["forecasts"]) != {r["id"] for r in rows}
            ):
                raise ValueError("Wrong arm")
            results[arm] = doc
        duties[key] = results
    return locked, duties


def score(actual, p):
    x = np.array(p)
    if x.shape != actual.shape or x.min() < 0:
        raise ValueError("Bad forecast")
    return float(trial.panel.errors(actual, x).mean())


def decision(gains):
    family = dict(
        cif=gains["cif_2016"],
        hospital=gains["hospital"],
        tourism=(gains["tourism_quarterly"] + gains["tourism_yearly"]) / 2,
    )
    mean = float(np.mean(list(family.values())))
    return dict(
        family=family,
        mean=mean,
        passes=sum(x > 0 for x in family.values()) >= 2
        and min(family.values()) >= -0.1
        and mean > 0,
    )


def audit(root, raw, expected):
    locked, duties = verify(root, raw, expected)
    reports = {}
    for key, results in duties.items():
        labels = list(data.cases(raw, key, True))
        group = np.array([r[1] for r in labels])
        scores = {}
        for arm in trial.ARMS:
            doc = results[arm]
            options = doc["forecasts"]
            out = np.array(
                [score(y, options[i]["selected"]) for i, _, _, _, _, y in labels]
            )
            if arm == "base":
                base = out
            extra = (
                None
                if arm == "base"
                else float(
                    np.mean(
                        [score(y, options[i]["extra"]) for i, _, _, _, _, y in labels]
                    )
                )
            )
            scores[arm] = dict(
                mean=float(out.mean()),
                standalone=extra,
                by_group={
                    str(k): float(out[group == k].mean()) for k in sorted(set(group))
                },
                selected={k: v["selected"] for k, v in doc["decisions"].items()},
                gain=compare(base - out, group),
            )
        reports[key] = dict(
            n=len(labels), scores=scores, costs=locked["paths"][key]["costs"]
        )
    gates = {
        a: decision(
            {k: v["scores"][a]["gain"]["mean"] for k, v in reports.items() if k != "m3"}
        )
        for a in trial.ARMS[1:]
    }
    return dict(
        receipt=expected,
        decisions=gates,
        transfer={k: reports[k] for k in data.TRANSFER},
        after_reveal=reports["m3"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--audit")
    a = p.parse_args()
    if a.audit:
        print(seal.encode(audit(a.root, a.raw, a.audit)).decode().strip())
    else:
        print(freeze(a.root, a.raw, a.fetch))
