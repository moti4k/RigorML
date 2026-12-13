"""Reproduce the development-only five-test example from the pinned OpenML file."""
import argparse
import json
from pathlib import Path

from ml_system import investigate, probe
from .planning_c86 import CASES, data, split

TASK = "Predict balance direction from paired loads and distances"


def study(base, fetch=False):
    base.mkdir(exist_ok=True, parents=True)
    prior = investigate.research(TASK, "classification", "accuracy", exclude=["balance-scale"])
    x, y, groups = data(base, CASES[0], fetch)
    dev, _, _ = split(x, y, groups, 271)
    frame = x.iloc[dev].assign(outcome=y[dev]).reset_index(drop=True)
    plan = investigate.plan(TASK, frame, "outcome", task="classification", metric="accuracy",
                            k=5, exclude=["balance-scale"], prior=prior)
    if [v["id"] for v in plan["hypotheses"]] != [
            "interactions", "locality", "partitions", "boosting", "regularization"]:
        raise ValueError("The plan changed. Register a separate study.")
    return plan, probe.run(plan, frame)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--html", type=Path)
    args = cli.parse_args()
    plan, result = study(args.base, args.fetch)
    if args.html:
        with args.html.open("x", encoding="utf-8") as out:
            out.write(investigate.html(plan, result))
    print(json.dumps(result, indent=2, allow_nan=False))
