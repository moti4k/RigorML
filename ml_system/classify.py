"""Fit and serve calibrated class probabilities for an IID or grouped CSV task."""

import argparse
from contextlib import closing
import csv
import json
from importlib.metadata import version
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import fit_budget, probability as prob
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .sealed import read
from .temporal_run import pin


def validate(spec, shared=True):
    required = {"id", "target", "max_fits", "seeds"}
    if (not required <= spec.keys() or spec.keys() - required - {"text", "numeric", "group"}
            or ("text" in spec) == ("numeric" in spec)):
        raise ValueError("Choose one text column or a list of numeric columns")
    cols = [spec["text"]] if "text" in spec else spec["numeric"]
    if not isinstance(cols, list) or not cols:
        raise ValueError("Expected feature names")
    keys = [spec[k] for k in ("id", "target", "group") if k in spec] + cols
    if not all(isinstance(k, str) and k.strip() for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("ID, target, optional group and feature names must be distinct")
    seeds = spec["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or not all(type(s) is int and 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Use distinct integer seeds")
    minimum = 2 * len(seeds) + (2 if shared else 2 * len(seeds))
    if type(spec["max_fits"]) is not int or spec["max_fits"] < minimum:
        raise ValueError(f"Budget must cover at least {minimum} estimator attempts")


def table(path, spec, training):
    key, label = spec["id"], spec["target"]
    with path.open(newline="", encoding="utf-8-sig") as file:
        header = next(csv.reader(file), [])
    names = [key] + ([label] if training else [])
    if training and "group" in spec:
        names.append(spec["group"])
    if "text" in spec:
        names.append(spec["text"])
    columns = names + spec.get("numeric", [])
    if (len(header) != len(set(header)) or not set(columns) <= set(header)
            or (not training and label in header)):
        raise ValueError("Missing or repeated columns, or target present at prediction")
    frame = pd.read_csv(path, usecols=columns, dtype={k: str for k in names}, keep_default_na=False)
    if (not len(frame) or frame[key].duplicated().any()
            or any(frame[c].str.strip().eq("").any() for c in names)):
        raise ValueError("Empty fields or repeated IDs")
    if "text" in spec:
        x = frame[spec["text"]].to_numpy()
    else:
        x = frame[spec["numeric"]].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Expected finite numeric inputs")
    return frame, x


def groups_for(frame, spec, x):
    if "text" in spec:
        unit = frame[spec["text"]].str.casefold().str.split().str.join(" ")
    else:
        unit = pd.util.hash_pandas_object(pd.DataFrame(x), index=False)
    if "group" in spec:
        group = frame[spec["group"]]
        if group.groupby(unit).nunique().gt(1).any():
            raise ValueError("Repeated inputs span explicit groups. Merge those groups before splitting.")
        return group.to_numpy()
    return unit.to_numpy() if "text" in spec or not unit.is_unique else None


def implementation():
    return dict(code={p.name: sha(p) for p in (Path(__file__), Path(prob.__file__), Path(fit_budget.__file__))},
                packages={p: version(p) for p in ("scikit-learn", "numpy", "scipy", "pandas", "joblib")})


def train_pair(budget, text, x, y, fold, rows=None, other=None):
    """Share one fit-only representation between the two estimators."""
    development = rows is not None
    prepared = None
    cache = {}

    def produce(path):
        nonlocal prepared
        if prepared is None:
            prep = prob.encoder(text)
            train_x = prep.fit_transform(x[rows] if development else x)
            other_x = prep.transform(x[other]) if development else None
            prepared = prep, train_x, other_x
        prep, train_x, other_x = prepared
        learner = prob.estimator(name, text).fit(train_x, y[rows] if development else y)
        if development:
            np.save(path, prob.logits(learner, other_x, len(np.unique(y))), allow_pickle=False)
        else:
            joblib.dump((prep, learner), path, compress=1)

    for name in prob.MODELS:
        path = budget.attempt(phase="development" if development else "refit", recipe=name,
                              fold=fold, suffix=".npy" if development else ".joblib", produce=produce)
        if path is None:
            raise RuntimeError(f"Fit failed for {name}. Inspect the attempt ledger in {budget.directory}.")
        cache[name] = np.load(path, allow_pickle=False) if development else path.name
    return cache


def load(root):
    """Validate a trusted local fit before loading any serialized model."""
    plan = read(root / "registration.json")
    freeze = read(root / "freeze.json")
    if plan["implementation"] != implementation() or freeze["registration"] != digest(plan):
        raise ValueError("Source, package or input registration changed")
    selection = read(root / "selection.json")
    records = FitBudget(root / "fits", plan["spec"]["max_fits"]).records()
    if freeze["selection"] != digest(selection) or freeze["ledger"] != digest(records):
        raise ValueError("Selection or fit ledger changed")
    for record in records:
        if record["status"] == "ok" and sha(root / "fits" / record["artifact"]) != record["artifact_sha256"]:
            raise ValueError("Changed fit artifact")
    return plan, selection, freeze


def fit(root, spec, source, *, shared=True):
    validate(spec, shared)
    fingerprint = sha(source)
    frame, x = table(source, spec, True)
    labels, y = np.unique(frame[spec["target"]].to_numpy(), return_inverse=True)
    if len(labels) < 2 or spec["id"] in labels or np.bincount(y).min() < 5:
        raise ValueError("Require two or more classes with five examples each and no ID column collision")
    units = groups_for(frame, spec, x)
    splits = {s: prob.partition(y, units, s) for s in spec["seeds"]}
    plan = dict(spec=spec, implementation=implementation(), shared=shared, training_sha256=fingerprint,
                rows=len(frame), classes=labels.tolist(), training_ids=sorted(map(digest, frame[spec["id"]])),
                splits={str(s): [dict(rows=len(a), sha256=digest(a.tolist())) for a in parts]
                        for s, parts in splits.items()})
    root.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(root / ".lock", timeout=0)) as lock, threadpool_limits(limits=1):
        lock.execute("begin immediate")
        pin(root / "registration.json", plan)
        if (root / "freeze.json").exists():
            return load(root)[2]
        budget = FitBudget(root / "fits", spec["max_fits"])
        choices = {}
        for seed, (rows, calibration, selection) in splits.items():
            scores = train_pair(budget, "text" in spec, x, y, seed, rows, np.r_[calibration, selection])
            choices[str(seed)] = prob.decide(scores, y[calibration], y[selection])
        pin(root / "selection.json", choices)
        refits = {}
        for fold in ([None] if shared else spec["seeds"]):
            refits["shared" if fold is None else str(fold)] = train_pair(budget, "text" in spec, x, y, fold)
        if sha(source) != fingerprint:
            raise ValueError("Training file changed")
        freeze = dict(registration=digest(plan), selection=digest(choices), models=refits,
                      ledger=digest(budget.records()), budget=budget.summary(), scalar_fits=2 * len(choices))
        pin(root / "freeze.json", freeze)
        return freeze


def predict_all(root, csv_path):
    plan, selections, freeze = load(root)
    spec = plan["spec"]
    frame, x = table(csv_path, spec, False)
    ids = frame[spec["id"]]
    if not set(plan["training_ids"]).isdisjoint(map(digest, ids)):
        raise ValueError("Test IDs overlap training IDs")
    predictions = {}
    with threadpool_limits(limits=1):
        for key, models in freeze["models"].items():
            scores = {}
            for name in prob.MODELS:
                prep, learner = joblib.load(root / "fits" / models[name])
                if name == "linear":
                    matrix = prep.transform(x)
                scores[name] = prob.logits(learner, matrix, len(plan["classes"]))
            for seed, decision in selections.items():
                if key != "shared" and key != seed:
                    continue
                arms = prob.variants(scores, decision["inverse_temperature"])
                predictions[seed] = dict(arms, selected=arms[decision["selected"]])
    return spec["id"], ids, plan["classes"], predictions


def submission(key, ids, classes, values):
    result = pd.DataFrame(values, columns=classes)
    result.insert(0, key, ids.to_numpy())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("fit", help="Fit on a labeled CSV only")
    train.add_argument("run", type=Path)
    train.add_argument("--contract", type=Path, required=True)
    train.add_argument("--csv", type=Path, required=True)
    predict = commands.add_parser("predict", help="Load only a trusted run and predict on new IDs")
    predict.add_argument("run", type=Path)
    predict.add_argument("--csv", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    option = predict.add_mutually_exclusive_group(required=True)
    option.add_argument("--seed", type=int)
    option.add_argument("--mean", action="store_true", help="Average all selected probability vectors")
    args = parser.parse_args()
    if args.action == "fit":
        receipt = fit(args.run, read(args.contract), args.csv)
        print(json.dumps(dict(selections=read(args.run / "selection.json"),
                              budget=receipt["budget"], scalar_fits=receipt["scalar_fits"]), indent=2))
        return
    key, ids, classes, predictions = predict_all(args.run, args.csv)
    if args.mean:
        values = np.mean([p["selected"] for p in predictions.values()], axis=0)
    elif str(args.seed) in predictions:
        values = predictions[str(args.seed)]["selected"]
    else:
        parser.error("Seed missing from training contract")
    with args.output.open("x", encoding="utf-8", newline="") as out:
        submission(key, ids, classes, values).to_csv(out, index=False)


if __name__ == "__main__":
    main()
