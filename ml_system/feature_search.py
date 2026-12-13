"""Train variants in the registered folds and compare each to its own raw learner."""

import joblib
import numpy as np

from . import library, resampled, synthesis
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .runner import predictions
from .sealed import read
from .stacking import checked_splits
from .task import feature_frame, score

# Each individual ablation uses the standard operating point, never a retuned cutoff.
SINGLES = {"raw_linear": synthesis.BASE[0], "raw_hist": synthesis.BASE[2],
           **{k: k for k in synthesis.CONTROLS}}


def select(task, y, labels, sizes, forecasts, margin):
    """Select one representation per model before fitting the decision rule."""
    if len(y) != sum(sizes) or min(sizes) < 1 or len(sizes) < 3 or not 0 <= margin < np.inf:
        raise ValueError("Invalid feature comparison boundary")
    folds = np.split(np.arange(len(y)), np.cumsum(sizes)[:-1])
    direction = 1 if task.higher else -1
    metrics, comparisons = {}, {}
    for name in dict.fromkeys(SINGLES.values()):
        pred = forecasts[name]
        metrics[name] = dict(pooled=score(task, y, pred, labels),
                             folds=[score(task, y[i], pred[i], labels) for i in folds])
    chosen = dict.fromkeys(synthesis.BASE)
    for name, control in synthesis.CONTROLS.items():
        lhs, rhs = metrics[name], metrics[control]
        gain = direction * (lhs["pooled"] - rhs["pooled"])
        deltas = [direction * (a-b) for a, b in zip(lhs["folds"], rhs["folds"], strict=True)]
        reasons = []
        if gain <= margin:
            reasons.append("margin")
        if sum(d > 1e-12 for d in deltas) <= len(deltas)//2:
            reasons.append("majority")
        if task.split == "time" and deltas[-1] <= 1e-12:
            reasons.append("latest")
        comparisons[name] = dict(control=control, gain=gain, fold_gains=deltas, vetoes=reasons)
        if not reasons and (not chosen[control] or gain > comparisons[chosen[control]]["gain"]):
            chosen[control] = name
    return dict(models=[chosen[n] or n for n in synthesis.BASE], metrics=metrics, comparisons=comparisons)


def train_variants(location, task, train, table, models, budget, fit, *, stack=False):
    plan = read(location / "search/plan.json")
    options = plan["options"]
    if table["recipes"] != synthesis.BASE or options["candidates"] != synthesis.BASE:
        raise ValueError("Feature comparisons need the three raw tabular controls")
    x, y = feature_frame(train, task), task.target_values(train)
    labels = np.unique(y) if task.classification else None
    folds, rows = checked_splits(task, train, read(location / "public/development-splits.json"))
    seed = options["seed"]
    base = FitBudget(location / "search/attempts", plan["max_fits"])
    data = [r for r in base.records() if r["phase"] == "development"]
    if digest(data) != table["development_sha256"]:
        raise ValueError("Base forecasts changed")
    cached = {}
    for item in data:
        if item["status"] == "ok":
            path = base.directory / item["artifact"]
            if path.resolve().parent != base.directory.resolve() or sha(path) != item["artifact_sha256"]:
                raise ValueError("Changed base forecast")
            cached[item["recipe"], item["fold"]] = np.load(path, allow_pickle=False)
    forecasts = {n: np.concatenate([cached[n, i] for i in range(len(folds))]) for n in synthesis.BASE}
    trial = FitBudget(location / "feature-attempts", plan["max_fits"] - budget["attempts"])
    if fit:
        for name in synthesis.CONTROLS:
            for index, (a, b) in enumerate(folds):
                def produce(path, key=name, i=index, tr=a, val=b):
                    model = synthesis.candidate(task, key, seed+i).fit(x.iloc[tr], y[tr])
                    p = predictions(model, x.iloc[val], task, labels)
                    score(task, y[val], p, labels)
                    np.save(path, p, allow_pickle=False)
                if trial.attempt(phase="development", recipe=name, fold=index,
                                 suffix=".npy", produce=produce) is None:
                    raise ValueError(f"Failed {name} fold {index}. Inspect feature-attempts.")

    def artifacts():
        items = {}
        for record in trial.records():
            if record["status"] == "started":
                continue
            key = record["phase"], record["recipe"], record["fold"]
            if key in items or record["status"] != "ok":
                raise ValueError("Duplicate or failed feature attempt")
            path = trial.directory / record["artifact"]
            if path.resolve().parent != trial.directory.resolve() or sha(path) != record["artifact_sha256"]:
                raise ValueError("Changed feature artifact")
            items[key] = path
        return items

    items = artifacts()
    for name in synthesis.CONTROLS:
        blocks = []
        for i, (_, valid) in enumerate(folds):
            p = np.load(items["development", name, i], allow_pickle=False)
            if len(p) != len(valid):
                raise ValueError("Incomplete feature forecasts")
            blocks.append(p)
        forecasts[name] = np.concatenate(blocks)
    report = select(task, y[rows], labels, table["sizes"], forecasts, options["minimum_gain"])
    units = resampled.sampling_units(task, train, rows, folds)
    averaged = resampled.choose(task, y[rows], labels, units, [forecasts[k] for k in report["models"]],
                                [entry["rule"] for entry in table["options"]], seed=seed)
    if stack:
        names = [*synthesis.BASE, *synthesis.CONTROLS]
        averaged["stack"] = library.fit(task, y[rows], labels, [forecasts[k] for k in names], names)
    if fit:
        for name in synthesis.CONTROLS:
            def refit(path, key=name):
                model = synthesis.candidate(task, key, seed).fit(x, y)
                joblib.dump(model, path, compress=3)
            if trial.attempt(phase="refit", recipe=name, fold=None,
                             suffix=".joblib", produce=refit) is None:
                raise ValueError(f"Failed {name} refit. Inspect feature-attempts.")
    items = artifacts()
    if len(items) != len(synthesis.CONTROLS)*(len(folds)+1) or len(trial.records()) > trial.maximum:
        raise ValueError("Feature ledger coverage or budget mismatch")
    report["fields"] = {}
    for name in synthesis.CONTROLS:
        path = items["refit", name, None]
        models[name] = joblib.load(path)
        report["fields"][name] = models[name].steps[0][1].describe()
        budget["models"][name] = sha(path)
    budget.update(features=trial.summary(), feature_sha256=digest(trial.records()),
                  attempts=budget["attempts"]+len(trial.records()))
    return dict(averaged, feature_search=report)
