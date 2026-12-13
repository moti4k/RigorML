"""Fit and serve trusted user code in a child. No confirmation or audit labels enter it."""
import importlib.util
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from .recipes import build, compatible
from .runner import predictions
from .sealed import read, task_from
from .task import feature_frame


def load_entry(path):
    spec = importlib.util.spec_from_file_location("challenge_entry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.fit


def run(folder):
    job = read(folder / "job.json")
    task = task_from(job)
    labels = None if job["labels"] is None else np.asarray(job["labels"])
    fit = load_entry(folder / "entry.py") if (folder / "entry.py").is_file() else None
    data = pd.read_parquet(folder / "input.parquet")
    x = feature_frame(data, task)
    path = folder / "model.joblib"

    def predict(model, rows):
        return np.asarray(predictions(model, rows, task, labels), dtype=float)

    if job["action"] == "predict":
        output = predict(joblib.load(path), x)
    else:
        y = task.target_values(data)
        if fit is None:
            options = {r.name: r for r in compatible(task, x, include_paired=True)}
            from .lab_models import extras
            options.update({r.name: r for r in extras(task, x)})
            if job["recipe"] not in options:
                raise ValueError(f"Choose a compatible recipe from {sorted(options)}")
            recipe = options[job["recipe"]]

        def train(rows, seed):
            xx = x.iloc[rows].reset_index(drop=True)
            yy = y[rows].copy()
            if fit is None:
                if recipe.name.startswith("lab_"):
                    from .lab_models import construct
                    return construct(task, recipe, xx, seed).fit(xx, yy)
                return build(task, recipe, seed).fit(xx, yy)
            return fit(xx, yy, metric=task.metric, seed=seed)

        parts = []
        for i, (tr, val) in enumerate(job["splits"]):
            model = train(tr, job["seed"] + i + 1)
            parts.append(predict(model, x.iloc[val].reset_index(drop=True)))
        output = np.concatenate(parts)
        model = train(np.arange(len(x)), job["seed"])
        sample = x.head(64)
        native = predict(model, sample)
        joblib.dump(model, path, compress=1)
        np.testing.assert_allclose(predict(joblib.load(path), sample), native, rtol=1e-8, atol=1e-10)
    np.save(folder / "pred.npy", output, allow_pickle=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
