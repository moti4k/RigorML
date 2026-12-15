"""Two local classifiers and optional FLAML. Reserve separate units for learning weights."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto import mix, open_search, stacking
from ml_system.auto.seal import load, save, sha


def validation_loss(x, y, estimator, *args):
    loss = log_loss(y, estimator.predict_proba(x), labels=estimator.classes_)
    return loss, {"log_loss": loss}


def train(exchange, seed, tune, seconds):
    """The solver receives fit labels, unlabeled queries and optionally a tuning slice."""
    schema = json.loads((exchange / "schema.json").read_bytes())
    fit = pd.read_csv(exchange / "fit.csv")
    query = pd.read_csv(exchange / "query.csv", dtype={"token": str})
    labels = pd.Index(schema["labels"])
    y = labels.get_indexer(fit.pop(schema["target"]))
    if set(y) != set(range(len(labels))):
        raise ValueError("Check class order and CSV label types")
    tokens = query.pop("token")
    keys = [k for k in fit if k not in ("__unit", "__series")]
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x = prep.fit_transform(fit[keys].to_numpy(dtype=float))
    z = prep.transform(query[keys].to_numpy(dtype=float))
    models = {
        "native": LogisticRegression(max_iter=1000, random_state=seed).fit(x, y),
        "forest": ExtraTreesClassifier(
            n_estimators=160, random_state=seed, n_jobs=1
        ).fit(x, y),
    }
    if seconds:
        from flaml import AutoML

        idx, targets = tune
        model = AutoML()
        model.fit(
            X_train=x.copy(),
            y_train=y.copy(),
            X_val=z[idx].copy(),
            y_val=targets.copy(),
            task="classification",
            eval_method="holdout",
            metric=validation_loss,
            sample=False,
            retrain_full=False,
            ensemble=False,
            max_iter=512,
            time_budget=seconds,
            seed=seed,
            n_jobs=1,
            verbose=0,
            log_file_name="",
            estimator_list=["lgbm", "extra_tree", "rf", "lrl2"],
        )
        if model.best_estimator is None:
            raise RuntimeError(
                "No FLAML candidate completed. Use a fresh directory and more time."
            )
        models["external"] = model
    for name, model in models.items():
        p = np.asarray(model.predict_proba(z), dtype=float)
        if list(model.classes_) != list(range(len(labels))) or p.shape != (
            len(z),
            len(labels),
        ):
            raise ValueError("Unexpected class order or missing probabilities")
        if (
            not np.isfinite(p).all()
            or p.min() < 0
            or not np.allclose(p.sum(1), 1, atol=1e-7, rtol=0)
        ):
            raise ValueError("Invalid probabilities")
        p = np.maximum(p, 1e-6)
        p /= p.sum(axis=1, keepdims=True)
        predictions = pd.DataFrame(p, columns=schema["columns"][1:])
        predictions.insert(0, "token", tokens)
        predictions.to_csv(exchange.parent / (name + ".csv"), index=False, mode="x")
    return list(models)


def entries(root, names):
    return [(k, Path(__file__), root / (k + ".csv")) for k in names]


def freeze(data, card, root, seconds=0):
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("Use a nonnegative FLAML time budget")
    original = sha(data)
    d = open_search.design(data, card)
    if d.spec.measure != "log_loss" or d.width < 2:
        raise ValueError("Use a numeric classification table scored by log loss")
    if card["trials"] < 2 + bool(seconds):
        raise ValueError("Reserve one trial per submitted forecast")
    tune = None
    if seconds:
        idx, _ = stacking.partition(d)
        tune = (idx, d.y[d.check[idx]].copy())
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    exchange = root / "exchange"
    exported = open_search.export(exchange, data, card)
    wall, cpu = time.monotonic(), time.process_time()
    with threadpool_limits(1):
        names = train(exchange, d.spec.seed, tune, seconds)
    elapsed = dict(cpu=time.process_time() - cpu, wall=time.monotonic() - wall)
    if sha(data) != original:
        raise ValueError("Source changed during training")
    run = root / "run"
    choice = open_search.freeze(
        run, data, card, entries(root, names), "native", builtin=False
    )
    rule = "reserved-stack" if seconds else "stack"
    allocation = mix.freeze(run, data, choice, rule=rule)
    return save(
        root / "decision.json",
        dict(
            schema=exported,
            choice=choice,
            allocation=allocation,
            rule=rule,
            training=elapsed,
            names=names,
            requested_flaml_seconds=seconds,
            tuning_rows=0 if tune is None else len(tune[0]),
        ),
    )


def audit(data, root, expected):
    decision = load(root / "decision.json", expected)
    load(root / "exchange" / "schema.json", decision["schema"])
    return mix.audit(
        root / "run", data, decision["allocation"], entries(root, decision["names"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    for step in ("freeze", "audit"):
        p = steps.add_parser(step)
        p.add_argument("data", type=Path)
        p.add_argument("root", type=Path)
        if step == "freeze":
            p.add_argument(
                "--card", type=Path, default=Path(__file__).with_name("digits.json")
            )
            p.add_argument("--flaml-seconds", type=float, default=0.0)
        else:
            p.add_argument("--expect", required=True)
    a = parser.parse_args()
    if a.step == "freeze":
        print(freeze(a.data, json.loads(a.card.read_bytes()), a.root, a.flaml_seconds))
    else:
        print(json.dumps(audit(a.data, a.root, a.expect), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
