"""An opt-in CPU batch pilot. All data are bundled or generated locally."""

import argparse
import json

import numpy as np
from sklearn.datasets import load_digits, make_classification, make_regression
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor

from ml_system.studio import pilot
from ml_system.studio.runtime import emit


BATCHES = (16, 64, 256)


def workload(name, fresh=False):
    if name in ("digits", "small"):
        X, y = load_digits(return_X_y=True)
        X /= 16
    elif name == "binary":
        X, y = make_classification(
            n_samples=4096, n_features=48, n_informative=24, random_state=1701 if fresh else 415
        )
    elif name == "regression":
        X, y = make_regression(
            n_samples=3584, n_features=32, noise=9, random_state=1702 if fresh else 420
        )
        y /= 100
    else:
        raise ValueError("Unknown workload")
    classifier = name != "regression"
    X, valid, y, labels = train_test_split(
        X, y, test_size=0.25, random_state=1237 if fresh else 210, stratify=y if classifier else None
    )
    width = {"small": 32, "digits": 128, "binary": 72, "regression": 64}[name]
    model_class = MLPClassifier if classifier else MLPRegressor
    args = {"classes": np.unique(y)} if classifier else {}

    def prepare(batch, probing):
        model = model_class(hidden_layer_sizes=(width,), batch_size=batch, random_state=181)

        def step(epoch):
            model.partial_fit(X, y, **args)
            if classifier:
                metric, value = "log_loss", log_loss(labels, model.predict_proba(valid))
            else:
                metric, value = "mse", mean_squared_error(labels, model.predict(valid))
            if not probing:
                emit(epoch, metric, float(value), stage="Validation")
            return float(value)

        return step

    return prepare


def run(name, goal="minimize", fresh=False):
    epochs = 12 if name == "small" else 24
    score, report = pilot.fit(
        workload(name, fresh), BATCHES, steps=epochs, seconds=90, ram_gib=1, goal=goal
    )
    return dict(name=name, validation=score, report=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=["digits", "small", "binary", "regression"], default="digits")
    print(json.dumps(run(cli.parse_args().case), allow_nan=False))
