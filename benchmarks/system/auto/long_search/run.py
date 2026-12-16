"""One arm per checkout. Keep decisions and held labels separate until all arms freeze."""

from pathlib import Path
import argparse
import time
from sklearn import datasets
import pandas as pd
from ml_system.auto import project, seal
from threadpoolctl import threadpool_limits

TASKS = ("wine", "breast_cancer", "diabetes", "digits")


def data(name, slots):
    x, y = getattr(datasets, "load_" + name)(return_X_y=True)
    records = pd.DataFrame(x, columns=[f"x{i:03}" for i in range(x.shape[1])])
    records["target"] = y
    reg = name == "diabetes"
    card = dict(
        goal="Predict the supplied response for " + name,
        unit="one observation",
        known_at="supplied predictors",
        data_origin="scikit-learn " + name,
        family=name,
        domain="image" if name == "digits" else "table",
        purpose="research",
        failure_cost="prediction loss",
        trials=slots,
        seconds=300,
        contract=dict(
            target="target",
            task="regression" if reg else "classification",
            metric="rmse" if reg else "log_loss",
            split="iid",
            seed=531,
        ),
    )
    return records, card


def run(root, slots, expected):
    if expected:
        locked = seal.load(root / "frozen.json", expected)
    else:
        root.mkdir()
    out = {}
    for name in TASKS:
        frame, card = data(name, slots)
        path = root / (name + ".csv")
        job = root / name
        start = time.monotonic()
        if not expected:
            frame.to_csv(path, mode="x", index=False)
            key = project.freeze(job, path, card, effort="quality", review=False)
            decision = seal.load(job / "choice.json", key)
            report = seal.load(job / "arena/decision.json", decision["arena"])[
                "decision"
            ]
            out[name] = dict(
                receipt=key,
                data=decision["data"],
                selected=decision["selected"],
                check=decision["check"],
                ordinary=len(report["trials"]),
                fits=report["effort"]["fold_fits"],
                status=report["effort"]["status"],
                exploration=report["effort"].get("exploration", {}),
                seconds=time.monotonic() - start,
            )
        else:
            report = project.verify(job, path, card, locked[name]["receipt"])
            out[name] = dict(
                score=report["score"],
                metric=report["metric"],
                seconds=time.monotonic() - start,
            )
        print(name, round(time.monotonic() - start, 2), flush=True)
    print(seal.save(root / ("audit.json" if expected else "frozen.json"), out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("slots", type=int)
    p.add_argument("--audit")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        run(a.root, a.slots, a.audit)
