"""Verify the frozen six-case transfer run, then compute paired held-out log loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from . import probability_transfer as trial
from ml_system import classify, probability_guard as guard
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.temporal_run import pin

REPORT = trial.HERE / "probability-transfer-results-c81.json"


def paired(gain, units, count, seed):
    """Sample entire duplicate groups and preserve the original row weighting."""
    inverse = np.unique(units, return_inverse=True)[1]
    n = np.bincount(inverse)
    sums = np.bincount(inverse, weights=gain)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, count, 64):
        sample = rng.integers(len(n), size=(min(count-start, 64), len(n)))
        values.extend(sums[sample].sum(axis=1)/n[sample].sum(axis=1))
    return dict(mean=float(gain.mean()), interval95=np.quantile(values, [.025, .975]).tolist())


def identities(root, name, spec):
    train = root/"data/train"/(name+".csv")
    test = root/"data/test"/(name+".csv")
    table, x = classify.table(test, spec, False)
    fit, z = classify.table(train, spec, True)
    ids = table["id"]
    if not set(fit["id"]).isdisjoint(ids):
        raise ValueError("ID leakage")
    combined = pd.concat([fit, table], ignore_index=True)
    units = classify.groups_for(combined, spec, np.concatenate([z, x]))
    if units is None:
        units = np.arange(len(combined))
    if not set(units[:len(fit)]).isdisjoint(units[len(fit):]):
        raise ValueError("Identical model inputs crossed the outer split")
    return ids, sorted(fit["label"].unique()), units[len(fit):]


def evaluate(root, name, info, frozen, plan):
    ids, classes, units = identities(root, name, info["spec"])
    yfile = pd.read_csv(root/"data/answers"/(name+".csv"), dtype=str, keep_default_na=False)
    if not ids.equals(yfile["id"]) or sorted(yfile["label"].unique()) != classes or len(ids) != info["test"]:
        raise ValueError("Unexpected answers")
    y = pd.Index(classes).get_indexer(yfile["label"])
    seeds = [f"seed-{seed}" for seed in plan["seeds"]]
    arms = ["linear", "scaled-linear", *seeds, "mean", "half", "guarded"]
    if set(frozen["forecasts"]) != {f"{arm}.csv" for arm in arms}:
        raise ValueError("Unexpected predictions")
    preds, errors, stats = {}, {}, {}
    for key in arms:
        file = root/"forecasts"/name/(key+".csv")
        rows, cols, p = guard.read_forecast(file, "id")
        if not ids.equals(rows) or classes != cols or sha(file) != frozen["forecasts"][file.name]:
            raise ValueError("Export does not match the frozen task")
        preds[key] = p
        errors[key] = -np.log(np.clip(p[np.arange(len(y)), y], np.finfo(float).eps, 1))
        value = float(log_loss(y, p, labels=np.arange(len(classes))))
        if abs(value-errors[key].mean()) > 1e-12:
            raise ValueError("Loss mismatch")
        gain = errors["linear"] - errors[key]
        stats[key] = dict(log_loss=value, accuracy=float((np.argmax(p, axis=1) == y).mean()),
                          largest_increase=float(-gain.min()),
                          vs_linear=paired(gain, units, plan["bootstrap"], plan["outer_seed"]))
    raw, proposal, result = (preds[k] for k in ("linear", "mean", "guarded"))
    fixed = (raw + proposal)/2
    low = plan["base_share"] * raw
    # Check proportional redistribution separately from the training implementation.
    free = result > low
    z = (result*free).sum(axis=1)/(proposal*free).sum(axis=1)
    if (not np.array_equal(np.mean([preds[k] for k in seeds], axis=0), proposal)
            or not np.array_equal(fixed, preds["half"]) or np.any(result < low)
            or not np.allclose(result, np.maximum(low, proposal*z[:, None]), rtol=0, atol=1e-12)
            or stats["guarded"]["largest_increase"] > np.log(2)+1e-12):
        raise ValueError("Incorrect mean, fixed blend or guard")
    changed = (result != proposal).any(axis=1)
    if not np.array_equal(changed, (proposal < low).any(axis=1)):
        raise ValueError("Guard changed an eligible row")
    contrasts = {key: paired(errors[key]-errors["guarded"], units, plan["bootstrap"], plan["outer_seed"])
                 for key in ("mean", "half")}
    return dict(classes=len(classes), units=len(np.unique(units)), changed_rows=int(changed.sum()),
                scores=stats, guard_gain=contrasts)


def verdict(cases, plan):
    gains = {k: v["scores"][plan["primary"]]["vs_linear"] for k, v in cases.items()}
    # Identical exports can move by machine epsilon when averaged over three seeds.
    tol = {k: max(1e-14, 1e-12*abs(v["scores"][plan["control"]]["log_loss"])) for k, v in cases.items()}
    improvements = [k for k, g in gains.items() if g["mean"] > tol[k]]
    ties = [k for k, g in gains.items() if abs(g["mean"]) <= tol[k]]
    supported = [k for k, g in gains.items() if g["interval95"][0] > tol[k]]
    harms = [k for k, g in gains.items() if g["interval95"][1] < -tol[k]]
    both = all(set(supported).intersection(plan[t]) for t in ("numeric", "text"))
    return dict(improvements=improvements, ties=ties, supported=supported, harms=harms,
                passed=bool(len(improvements) >= plan["minimum_wins"] and both and not harms))


def grade(root):
    frozen = read(root/"frozen.json")
    if frozen != trial.snapshot(root):
        raise ValueError("Run differs from the pre-grade freeze")
    plan = read(trial.CONTRACT)
    cases = {k: evaluate(root, k, v, frozen["runs"][k], plan) for k, v in frozen["design"]["cases"].items()}
    report = dict(study="C81", evaluator=sha(Path(__file__)), frozen=frozen, cases=cases,
                  verdict=verdict(cases, plan))
    pin(root/"grades.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = grade(parser.parse_args().root.resolve())
    print(json.dumps(result["verdict"], indent=2))
