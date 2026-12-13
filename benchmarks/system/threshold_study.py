"""C108. Reuse fixed C100 probabilities. Only the operating point changes."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from ml_system import resampled, sealed, threshold
from ml_system.campaign.blind import digest
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read
from ml_system.stability import freeze
from ml_system.stacking import checked_splits

from . import stack_report


def inputs():
    return {k: v for k, v in read(Path(__file__).with_name("stack-results.json"))["panels"].items()
            if v["study"] in stack_report.FILES and v["report"]["metric"] == "f1"}


def derive(run, panel):
    public, spec = sealed.prepared(run)
    receipt = read(run / "solution/receipt.json")
    table = read(run / "decision.json")
    if (sha(run / "solve-lock.json") != panel["report"]["freeze"]
            or sha(run / "solution/receipt.json") != read(run / "solve-lock.json")["receipt"]
            or sha(run / "decision.json") != receipt["table"] or receipt["choices"]["original"] != "resampled"
            or sha(run / "solve-inputs.json") != receipt["inputs"]
            or read(run / "solve-inputs.json")["registration"] != digest(spec)):
        raise ValueError("Changed original study")
    train = pd.read_parquet(public / "train.parquet")
    task = sealed.task_from(spec["contract"])
    folds, rows = checked_splits(task, train, read(public / "development-splits.json"))
    directory = run / "search/attempts"
    records = [r for r in FitBudget(directory, 12).records() if r["phase"] == "development"]
    if digest(records) != table["development_sha256"]:
        raise ValueError("Changed OOF ledger")
    predictions = {}
    for rec in records:
        path = directory / rec["artifact"]
        if path.resolve().parent != directory.resolve() or sha(path) != rec["artifact_sha256"]:
            raise ValueError("Untrusted OOF predictions")
        predictions[rec["recipe"], rec["fold"]] = np.load(path, allow_pickle=False)
    forecasts = [np.concatenate([predictions[name, i] for i in range(len(folds))]) for name in table["recipes"]]
    rule = receipt["averaged"]["rule"]
    p = resampled.combine(task, forecasts, rule)[:, 1]
    units = train[task.group].to_numpy()[rows] if task.group else None
    y = task.target_values(train)
    labels = np.unique(y)
    if len(labels) != 2:
        raise ValueError("Expected two sorted labels")
    policy = threshold.fit(y[rows] == labels[1], p, np.repeat(np.arange(len(folds)), table["sizes"]), units)
    return dict(policy=policy, baseline=rule["threshold"], labels=labels.tolist(), source=panel["report"]["freeze"],
                predictions=panel["outputs"]["original"], targets=spec["targets_sha256"])


def grade(run, panel, lock):
    path = run / "solution/original.parquet"
    target = run / "private/targets.parquet"
    if lock["predictions"] != sha(path) or lock["targets"] != sha(target):
        raise ValueError("Changed held file")
    data = pd.read_parquet(path)
    truth = pd.read_parquet(target)
    labels = np.asarray(lock["labels"])
    if (not truth.index.equals(data.index) or list(data) != [*(f"probability_{c}" for c in labels), "decision"]
            or not truth.target.isin(labels).all()):
        raise ValueError("Label order or held identifiers changed")
    y = truth.target.to_numpy() == labels[1]
    p = data.iloc[:, 1].to_numpy()
    scores = panel["report"]["scores"]
    baseline = threshold.metrics(y, p > lock["baseline"])
    if not np.isclose(baseline["f1"], scores["original"], atol=1e-12, rtol=0):
        raise ValueError("Original F1 differs")
    return dict(lock=lock, rows=len(y), baseline=baseline, median=threshold.metrics(y, threshold.apply(lock["policy"], p)),
                codex=mean([scores["alternative0"], scores["alternative1"]]))


def summarize(rows):
    panels = inputs()
    if rows.keys() != panels.keys():
        raise ValueError("Require every F1 panel")
    tasks = defaultdict(list)
    for k, r in rows.items():
        scores = panels[k]["report"]["scores"]
        if (abs(r["baseline"]["f1"] - scores["original"]) > 1e-12
                or r["codex"] != mean([scores["alternative0"], scores["alternative1"]])
                or r["lock"]["predictions"] != panels[k]["outputs"]["original"]
                or r["lock"]["source"] != panels[k]["report"]["freeze"]):
            raise ValueError("Unmatched comparator")
        threshold.apply(r["lock"]["policy"], [.5])
        tasks[panels[k]["report"]["task"]].append(dict(baseline=r["baseline"]["f1"], median=r["median"]["f1"],
                                                     codex=r["codex"]))
    return {name: {key: mean(x[key] for x in group) for key in group[0]} for name, group in tasks.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("locks", type=Path)
    cli.add_argument("--grade", type=Path)
    args = cli.parse_args()
    panels = inputs()
    locks = {k: derive(args.runs / k / "run", row) for k, row in panels.items()}
    if not args.grade:
        freeze(args.locks, locks)
    elif read(args.locks) == locks:
        stack_report.replay()
        rows = {k: grade(args.runs / k / "run", row, locks[k]) for k, row in panels.items()}
        freeze(args.grade, dict(panels=rows, tasks=summarize(rows)))
    else:
        raise ValueError("Mismatch with frozen decision")
