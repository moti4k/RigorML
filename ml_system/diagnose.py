"""Inspect a completed solve run without fitting, changing choices or loading pickled models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import confidence, decision, feature_search, resampled, sealed, solve, synthesis
from .campaign.blind import digest
from .fit_budget import sha
from .sealed import read
from .task import score


def paired(task, y, labels, units, forecasts, contrasts, draws, seed):
    """Reuse one resampled population across every arm, preserving unequal group sizes."""
    if type(draws) is not int or draws < 2:
        raise ValueError("Use at least two draws")
    if len(units) != len(y) or pd.isna(units).any():
        raise ValueError("Invalid resampling units")
    unique, inverse = np.unique(units, return_inverse=True)
    total = len(unique)
    rng = np.random.default_rng(seed)
    point = {k: score(task, y, v, labels) for k, v in forecasts.items()}
    if not np.isfinite(list(point.values())).all():
        raise ValueError("Undefined held score")
    samples = {k: [] for k in forecasts}
    block = max(1, 500_000 // len(y))
    valid = 0
    if total > 1:
        for i in range(0, draws, block):
            rows = min(block, draws - i)
            slots = rng.integers(total, size=(rows, total)) + total * np.arange(rows)[:, None]
            counts = np.bincount(slots.ravel(), minlength=rows * total).reshape(rows, total)
            weights = counts[:, inverse].astype(float)
            if task.metric in {"auc", "average_precision", "f1"}:
                positive = weights[:, y == labels[1]].sum(axis=1)
                weights = weights[(positive > 0) & (positive < weights.sum(axis=1))]
            if not len(weights):
                continue
            weights /= weights.sum(axis=1, keepdims=True)
            valid += len(weights)
            for key, output in forecasts.items():
                samples[key].append(resampled.metric_draws(task, y, labels, output, weights))
    direction = 1 if task.higher else -1
    results = {}
    for name, references in contrasts.items():
        candidate, references = references if isinstance(references, tuple) else ("selected", references)
        control = float(np.mean([point[k] for k in references]))
        lower, upper = None, None
        status = "insufficient_units"
        if valid >= 2:
            gains = direction * (np.concatenate(samples[candidate]) -
                                 np.mean([np.concatenate(samples[k]) for k in references], axis=0))
            lower, upper = np.quantile(gains, [.025, .975]).tolist()
            if not np.isfinite([lower, upper]).all():
                raise ValueError("Non-finite bootstrap score")
            status = "positive" if lower > 1e-12 else "negative" if upper < -1e-12 else "unresolved"
        results[name] = dict(reference=control, gain=direction * (point[candidate]-control),
                             interval=[lower, upper], status=status)
    return dict(selected=point["selected"], comparisons=results, seed=seed, draws=draws, valid=valid, units=total)


def inspect(location, *, draws=2000, seed=97, include_confidence=False):
    """Historical runs are read as signed-off tables. Verify local hashes, row order and grades."""
    folder = location / "solution"
    _, registration = sealed.prepared(location)
    task = sealed.task_from(registration["contract"])
    result = read(location / "result.json")
    lock = read(location / "solve-lock.json")
    receipt = read(folder / "receipt.json")
    control = sealed.check_sealed(location, registration)
    target_file = location / "private/targets.parquet"
    if (result["freeze"] != sha(location / "solve-lock.json") or lock["receipt"] != sha(folder / "receipt.json")
            or receipt["table"] != sha(location / "decision.json")
            or receipt["control"] != sha(location / "sealed/receipt.json")
            or receipt["inputs"] != sha(location / "solve-inputs.json")
            or digest(registration) != read(location / "solve-inputs.json")["registration"]
            or registration["targets_sha256"] != sha(target_file)
            or set(result["scores"]) != set(receipt["choices"])):
        raise ValueError("Run or held labels changed")
    truth = pd.read_parquet(target_file)
    labels = np.asarray(control["class_order"]) if task.classification else None
    y = truth[sealed.truth_columns(task)].to_numpy() if task.multi_target else truth.target.to_numpy()
    table = read(location / "decision.json")
    forecasts = {}
    contrasts = {"incumbent": ["incumbent"], "pooled": ["pooled"]}
    alternatives = []
    neutral = None
    probabilities = {}
    ref = next(k for k in ("calibrated", "unscaled", "original", "incumbent") if k in receipt["choices"])
    for role, index in receipt["choices"].items():
        if role not in {"incumbent", "pooled", "transfer", "selected", "original", "replacement",
                        "raw_stack", "unscaled", "calibrated", *feature_search.SINGLES}:
            if not role.startswith("alternative") or not role[len("alternative"):].isdigit():
                raise ValueError("Unrecognized forecast role")
            alternatives.append(role)
        path = folder / (role + ".parquet")
        if sha(path) != receipt["outputs"][role]:
            raise ValueError("Changed prediction table")
        df = pd.read_parquet(path)
        if not df.index.equals(truth.index):
            raise ValueError("Mismatched holdout")
        rule = solve.rule_for(table, index, receipt["averaged"])
        if task.classification:
            if list(df.columns) != [*(f"probability_{x}" for x in labels), "decision"]:
                raise ValueError("Class order changed")
            raw = df.drop(columns="decision").to_numpy()
            if not np.array_equal(labels[decision.decisions(raw, rule)], df.decision):
                raise ValueError("Wrong decisions")
            if include_confidence and role in (ref, "selected"):
                probabilities[role] = raw
            value = decision.for_metric(raw, rule)
            if role == "selected" and task.metric == "f1":
                neutral = raw
        else:
            if list(df.columns) != list(task.targets):
                raise ValueError("Target order changed")
            value = df.to_numpy() if task.multi_target else df.iloc[:, 0].to_numpy()
        if score(task, y, value, labels) != result["scores"][role]:
            raise ValueError("Inconsistent grade")
        forecasts[role] = value
    for role in ("original", "replacement", "raw_stack", "unscaled", "calibrated"):
        if role in forecasts:
            contrasts[role] = [role]
    if "raw_stack" in forecasts:
        contrasts["raw_stack_vs_original"] = ("raw_stack", ["original"])
    if "raw_linear" in forecasts:
        for name, control in synthesis.CONTROLS.items():
            ref = next(k for k, v in feature_search.SINGLES.items() if v == control)
            contrasts[f"{name}_vs_{ref}"] = (name, [ref])
    if alternatives:
        contrasts["mean_alternative_score"] = alternatives
    if "transfer" in forecasts:
        contrasts["transfer"] = ["transfer"]
    if neutral is not None:
        forecasts["cut_0.5"] = neutral
        contrasts["same_probabilities_at_0.5"] = ["cut_0.5"]
    with threadpool_limits(limits=1):
        estimates = paired(task, y, labels, truth.unit.to_numpy(), forecasts, contrasts, draws, seed)
    if probabilities:
        estimates["confidence"] = confidence.compare(y, labels, probabilities["selected"], probabilities[ref], ref)
    return dict(task=task.name, metric=task.metric, split=task.split, held_rows=len(y), freeze=result["freeze"],
                unit={"group": "group", "iid": "row", "time": "seven observed times"}[task.split],
                scope="pointwise held uncertainty conditional on frozen predictors", **estimates)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=97)
    args = cli.parse_args()
    print(json.dumps(inspect(args.directory.resolve(), draws=args.draws, seed=args.seed, include_confidence=True),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
