"""Recompute the cost audit and paired scores. No model calls or submitted code execution."""

import argparse
import csv
import hashlib
import json

import numpy as np

from ml_system.auto import meter
from ml_system.paired import summarize

from . import tasks
from .design import HERE


def read(name):
    return json.loads((HERE / name).read_bytes())


def inspect(expected):
    plan = read("registration.json")
    record = read("record.json")
    budget = meter.audit(plan, record, expected)
    if not budget["comparable"]:
        raise ValueError("Unmatched allocation")
    for filename in ("design.py", "runner.py", "tasks.py"):
        if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != plan["files"][filename]:
            raise ValueError("Changed registered program")
    for arm, calls in record["arms"].items():
        if budget["arms"][arm]["threads"] != (3 if arm == "team" else 1):
            raise ValueError("Unexpected session structure")
        for i, call in enumerate(calls):
            filename = HERE / arm / f"{i}.txt"
            if hashlib.sha256(filename.read_bytes()).hexdigest() != call["source"]:
                raise ValueError("Source differs from frozen call")
            if read(f"before{i}.json") != dict(
                registration=expected,
                stage=call["evaluation"]["stage"],
                hashes={k: v[i]["source"] for k, v in record["arms"].items()},
                round=i,
            ):
                raise ValueError("Missing or inconsistent round freeze")
    return plan, record, budget


def paired(plan, record, preds):
    result = {}
    for key in ("A", "B"):
        groups = tasks.data(key, "audit")[2]
        losses = {}
        for arm in plan["arms"]:
            values = preds[key, arm]
            losses[arm] = tasks.loss(key, values, "audit")
            score = tasks.score(key, values, "audit")
            if abs(score - record["arms"][arm][-1]["evaluation"][key]["score"]) > 1e-10:
                raise ValueError("Reported score disagrees with final predictions")
        result[key] = {}
        for base, cand in (plan["primary"], ("plain", "solo"), ("plain", "team")):
            result[key][f"{base}_to_{cand}"] = summarize(
                losses[base],
                losses[cand],
                groups,
                plan["metrics"][key],
                seed=plan["seed"],
                margin=plan["tolerance"],
                draws=plan["draws"],
            )
    return result


def predictions(plan):
    keys = [(task, arm) for task in ("A", "B") for arm in plan["arms"]]
    with (HERE / "predictions.csv").open(newline="") as stream:
        r = csv.reader(stream)
        if next(r) != ["row", *(a + "_" + b for a, b in keys)]:
            raise ValueError("Prediction schema mismatch")
        rows = list(r)
    if any(len(row) != 1 + len(keys) or row[0] != str(i) for i, row in enumerate(rows)):
        raise ValueError("Prediction rows out of order")
    return {key: np.array([float(row[i + 1]) for row in rows]) for i, key in enumerate(keys)}


def replay(plan, record, preds):
    from .runner import run

    checks = []
    for arm in plan["arms"]:
        for i, call in enumerate(record["arms"][arm]):
            code = (HERE / arm / f"{i}.txt").read_bytes()
            if hashlib.sha256(code).hexdigest() != call["source"]:
                raise ValueError("Source changed during replay")
            stage = call["evaluation"]["stage"]
            for task in ("A", "B"):
                actual = run(task, tasks.inputs(task, stage), code.decode())
                original = call["evaluation"][task]
                if "failure" in original or "failure" in actual:
                    if actual.get("failure") != original.get("failure"):
                        raise ValueError("Replay failure differs")
                    continue
                values = actual["prediction"]
                if abs(tasks.score(task, values, stage) - original["score"]) > 1e-7:
                    raise ValueError(f"Different loss for {arm} round {i}, task {task}")
                if stage == "audit":
                    np.testing.assert_allclose(values, preds[task, arm], atol=1e-6, rtol=0)
                checks.append([arm, i, task])
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", required=True, help="Pretrial registration digest")
    parser.add_argument(
        "--refit-reviewed", action="store_true", help="Run the reviewed code in Linux bubblewrap"
    )
    args = parser.parse_args()
    plan, record, budget = inspect(args.expect)
    preds = predictions(plan)
    report = {"budget": budget, "paired": paired(plan, record, preds)}
    if args.refit_reviewed:
        report["refits"] = replay(plan, record, preds)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
