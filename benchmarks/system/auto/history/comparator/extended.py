"""Additional FLAML search on the already studied rows. No changes to the first report."""

from pathlib import Path
import sys
import json
from time import process_time, monotonic
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto.seal import load, save, sha
from ml_system.auto import open_search
from ml_system.arena.models import evaluate
from ml_system.auto.memory import contrast
from .run import ROOT, recipes, TARGETS, sources, task

ORIGINAL = "18ec3e4a47d8e1bbb0f3047133b7f633fbc44f0036ded56022ad2a8bc7f7076d"


def code():
    return dict(adapter=sha(__file__), protocol=sha(ROOT / "EXTENSION.md"))


def fit(view, n, check, seed):
    from flaml import AutoML

    cpu, started = process_time(), monotonic()
    train = pd.read_csv(view / "fit.csv")
    x = train.drop(columns="target")
    query = pd.read_csv(view / "query.csv").drop(columns="token")
    schema = json.loads((view / "schema.json").read_bytes())
    y = pd.Index(schema["labels"]).get_indexer(train.target)
    numeric = list(x.select_dtypes(include="number"))
    categorical = sorted(set(x) - set(numeric))
    prep = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric,
            ),
            (
                "labels",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
    x = prep.fit_transform(x)
    query = prep.transform(query)
    model = AutoML()
    model.fit(
        X_train=x,
        y_train=y,
        X_val=query[:n].copy(),
        y_val=check.copy(),
        task="classification",
        metric="log_loss",
        eval_method="holdout",
        sample=False,
        retrain_full=False,
        max_iter=40,
        n_jobs=1,
        ensemble=False,
        seed=seed,
        verbose=0,
        log_file_name="",
        estimator_list=["lgbm", "extra_tree", "rf", "lrl2"],
    )
    pred = model.predict_proba(query)
    if (
        list(model.classes_) != list(range(len(schema["labels"])))
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Invalid probabilities or class order")
    pred = np.maximum(pred, 1e-6)
    pred /= pred.sum(axis=1, keepdims=True)
    count = dict(model._iter_per_learner)
    if not 1 <= sum(count.values()) <= 40:
        raise ValueError("Unexpected trial count")
    return pred, dict(
        cpu=process_time() - cpu,
        seconds=monotonic() - started,
        selected=model.best_estimator,
        iterations=count,
        best_iteration=int(model.best_iteration),
    )


def execute(first, root, initial, ticket=None):
    prev = load(ROOT / "scores.json", ORIGINAL)
    panel = load(first / "panel.json", initial)
    if (
        sources() != panel["source"]
        or any(version(k) != v for k, v in panel["libraries"].items())
        or set(prev["runs"]) != set(panel["runs"])
    ):
        raise ValueError("Changed original run")
    if ticket:
        new = load(root / "lock.json", ticket)
        if new["source"] != code() or new["initial"] != initial:
            raise ValueError("Changed follow-up")
    else:
        root.mkdir(mode=0o700)
        new = dict(source=code(), initial=initial, runs={})
    for key, base in panel["runs"].items():
        name, seed = key.split("-")
        source = first / key / "data.csv"
        if sha(source) != base["data"] or base["data"] != prev["runs"][key]["data"]:
            raise ValueError("Changed input")
        card = task(name, int(seed))
        d = open_search.design(source, card)
        path = root / (key + ".npy")
        if not ticket:
            view = root / key
            open_search.export(view, source, card)
            with threadpool_limits(1):
                pred, details = fit(view, len(d.check), d.y[d.check], int(seed))
            np.save(path, pred, allow_pickle=False)
            new["runs"][key] = dict(forecast=sha(path), **details)
            print(key, "sealed", flush=True)
        else:
            row = new["runs"][key]
            if sha(path) != row["forecast"]:
                raise ValueError("Changed prediction")
            pred = np.load(path, allow_pickle=False)
            row["loss"] = float(
                evaluate(d, "table", d.audit, pred[len(d.check) :]).mean()
            )
    if not ticket:
        return save(root / "lock.json", new)
    return save(root / "extended.json", dict(locked=ticket, **new))


def summary(new):
    prev = load(ROOT / "scores.json", ORIGINAL)
    if set(prev["runs"]) != set(new["runs"]) or new["source"] != code():
        raise ValueError("Unexpected runs")
    result = {}
    for seed in recipes.SEEDS:
        keys = [f"{k}-{seed}" for k in TARGETS]
        rows = [new["runs"][k] for k in keys]
        pairs = [
            (new["runs"][k]["loss"], prev["runs"][k]["loss"]["four"]) for k in keys
        ]
        result[seed] = dict(
            paired=contrast(pairs),
            cpu=sum(r["cpu"] for r in rows),
            trials={
                name: sum(r["iterations"][name] for r in rows)
                for name in rows[0]["iterations"]
            },
        )
    return result


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(json.dumps(summary(load(Path(sys.argv[2]), sys.argv[3])), indent=2))
    else:
        print(execute(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]))
