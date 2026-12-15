"""Paired development budgets. Fit all models before opening any final scores."""

from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import process_time, monotonic
from urllib.request import urlopen
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto import open_search
from ml_system.arena.discovery import masked
from ml_system.arena.models import evaluate
from ml_system.auto.memory import contrast
from ml_system.auto.seal import load, save, sha
from .. import recipes

ROOT = Path(__file__).parent
FILES = json.loads((ROOT / "data.json").read_bytes())
TARGETS = {
    "267": "class",
    "545": "Class",
    "471": "stabf",
    "109": "class",
    "850": "Class",
    "17": "Diagnosis",
    "30": "contraceptive_method",
    "73": "poisonous",
}
DROP = {"471": ["stab"], "17": ["ID"]}
METHODS = ["native", *recipes.ORDER]


def sources():
    return dict(
        files={
            p.name: sha(p)
            for p in (
                ROOT / "data.json",
                ROOT / "PROTOCOL.md",
                Path(__file__),
                Path(recipes.__file__),
            )
        },
        engine=open_search.sources(),
    )


def read(folder, name, fetch=False):
    meta = FILES[name]
    path = folder / meta["file"]
    if fetch and not path.exists():
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        with urlopen(meta["source"], timeout=120) as stream:
            raw = stream.read(8_000_000)
        if sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("Unexpected download")
        with path.open("xb") as f:
            f.write(raw)
    if sha(path) != meta["sha256"]:
        raise ValueError("Changed inputs")
    df = pd.read_csv(path, na_values=["?"])
    return df.drop(columns=DROP.get(name, [])).rename(columns={TARGETS[name]: "target"})


def external(exchange, n, check, seed):
    """No audit targets are available to FLAML."""
    from flaml import AutoML

    started, cpu = monotonic(), process_time()
    train = pd.read_csv(exchange / "fit.csv")
    x = train.drop(columns="target")
    query = pd.read_csv(exchange / "query.csv").drop(columns="token")
    schema = json.loads((exchange / "schema.json").read_bytes())
    y = pd.Index(schema["labels"]).get_indexer(train.target)
    if min(y) < 0:
        raise ValueError("Unexpected fit labels")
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
        max_iter=4,
        n_jobs=1,
        ensemble=False,
        seed=seed,
        verbose=0,
        log_file_name="",
        estimator_list=["lgbm", "extra_tree", "rf", "lrl2"],
    )
    pred = model.predict_proba(query)
    if (
        list(model.classes_) != list(range(pred.shape[1]))
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Invalid probabilities or class order")
    pred = np.maximum(pred, 1e-6)
    pred /= pred.sum(axis=1, keepdims=True)
    # Pinned FLAML 2.3.6 exposes actual per-learner trial counts here.
    count = dict(model._iter_per_learner)
    if not 1 <= sum(count.values()) <= 4:
        raise ValueError("Unexpected trial count")
    return pred, dict(
        cpu=process_time() - cpu,
        seconds=monotonic() - started,
        selected=model.best_estimator,
        iterations=count,
        best_iteration=int(model.best_iteration),
    )


def task(name, seed):
    return dict(
        goal="Class probabilities",
        unit="one record with replicated predictor vectors grouped",
        known_at="Static benchmark features",
        data_origin=FILES[name]["source"],
        failure_cost="Final log loss",
        domain="table",
        family="uci-" + name,
        seconds=120,
        trials=4,
        purpose="competition",
        contract=dict(
            target="target",
            task="classification",
            metric="log_loss",
            split="iid",
            seed=seed,
        ),
    )


def train(raw, root):
    libs = {
        k: version(k) for k in ("flaml", "lightgbm", "scikit-learn", "numpy", "pandas")
    }
    if libs["flaml"] != "2.3.6" or libs["lightgbm"] != "4.6.0":
        raise ValueError("Use the registered external versions")
    root.mkdir(mode=0o700)
    panel = dict(libraries=libs, source=sources(), runs={})
    for name in TARGETS:
        frame = read(raw, name)
        for seed in recipes.SEEDS:
            label = f"{name}-{seed}"
            folder = root / label
            folder.mkdir(mode=0o700)
            source = folder / "data.csv"
            frame.to_csv(source, index=False)
            card = task(name, seed)
            view = folder / "exchange"
            open_search.export(view, source, card)
            d = open_search.design(source, card)
            fits = {k: recipes.fit(view, k, seed) for k in METHODS}
            bank = {
                k: open_search.native(
                    (k, Path(recipes.__file__), folder / (k + ".csv")), d
                )[1]
                for k in METHODS
            }
            n = len(d.check)
            dev = masked(d, d.check)

            def choose(keys):
                return open_search.select(
                    dev, card, {k: bank[k][:n] for k in keys}, "native"
                )["selected"]

            choices = dict(
                single="native",
                two=choose(METHODS[:2]),
                four=choose(METHODS),
                external="external",
            )
            with threadpool_limits(1):
                bank["external"], details = external(view, n, d.y[d.check], seed)
            if bank["external"].shape != bank["native"].shape:
                raise ValueError("Unexpected external forecast shape")
            path = folder / "predictions.npz"
            np.savez(path, **bank)
            panel["runs"][label] = dict(
                data=sha(source),
                forecasts=sha(path),
                selected=choices,
                fits=fits,
                external=details,
                rows=[len(d.search), n, len(d.audit)],
            )
            print(label, "sealed", flush=True)
    if panel["source"] != sources():
        raise ValueError("Code changed")
    return save(root / "panel.json", panel)


def grade(root, receipt):
    panel = load(root / "panel.json", receipt)
    if panel["source"] != sources():
        raise ValueError("Changed evaluator")
    for label, row in panel["runs"].items():
        name, seed = label.split("-")
        source = root / label / "data.csv"
        path = root / label / "predictions.npz"
        if sha(source) != row["data"] or sha(path) != row["forecasts"]:
            raise ValueError("Changed data or forecast")
        d = open_search.design(source, task(name, int(seed)))
        with np.load(path, allow_pickle=False) as bank:
            row["loss"] = {
                k: float(evaluate(d, "table", d.audit, bank[v][len(d.check) :]).mean())
                for k, v in row["selected"].items()
            }
    report = dict(locked=receipt, **panel)
    summarize(report)
    return save(root / "scores.json", report)


def summarize(report):
    if (
        set(report["runs"]) != {f"{k}-{s}" for k in TARGETS for s in recipes.SEEDS}
        or report["source"]["files"] != sources()["files"]
    ):
        raise ValueError("Incomplete or changed design")
    out = {}
    for seed in recipes.SEEDS:
        rows = [report["runs"][f"{k}-{seed}"] for k in TARGETS]

        def compare(k):
            return contrast([(row["loss"]["external"], row["loss"][k]) for row in rows])

        out[seed] = dict(
            single=compare("single"),
            two=compare("two"),
            four=compare("four"),
            cpu_external=sum(r["external"]["cpu"] for r in rows),
            cpu_four=sum(v["cpu"] for r in rows for v in r["fits"].values()),
            attempts=sum(sum(r["external"]["iterations"].values()) for r in rows),
        )
    return out


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "download":
        for k in TARGETS:
            read(Path(args[0]), k, True)
    elif command == "train":
        print(train(*map(Path, args)))
    elif command == "grade":
        print(grade(Path(args[0]), args[1]))
    elif command == "summary":
        print(json.dumps(summarize(load(Path(args[0]), args[1])), indent=2))
    else:
        raise ValueError("Expected download, train, grade or summary")
