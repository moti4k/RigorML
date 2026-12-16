"""Small classification experiment for the local OpenML AutoML Benchmark interface."""

from pathlib import Path
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_system.auto.stacking import solve


def version():
    return "stable"


def candidates(x, y, future, seed):
    models = [
        make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, random_state=seed)
        ),
        RandomForestClassifier(n_estimators=64, n_jobs=1, random_state=seed),
        ExtraTreesClassifier(n_estimators=64, n_jobs=1, random_state=seed),
    ]
    outputs = []
    for learner in models:
        model = make_pipeline(SimpleImputer(strategy="median"), learner)
        p = model.fit(x, y).predict_proba(future)
        p = np.maximum(p, 1e-6)
        outputs.append(p / p.sum(axis=1, keepdims=True))
    return np.stack(outputs, axis=2)


def trial(x, y, future, seed, *, ablations=None):
    labels, counts = np.unique(y, return_counts=True)
    if (
        not np.array_equal(labels, np.arange(len(labels)))
        or counts.min() < 3
        or len(labels) < 2
    ):
        raise ValueError(
            "Need contiguous class labels with at least three examples each"
        )
    oof = np.full((len(y), len(labels), 3), np.nan)
    for fit, check in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
        oof[check] = candidates(x[fit], y[fit], x[check], seed)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete inner predictions")
    loss = -np.log(oof[np.arange(len(y)), y]).mean(axis=0)
    weights, gap = solve(oof, y, "log_loss", len(y))
    if ablations is not None:
        for i in range(3):
            keep = np.arange(3) != i
            pair, _ = solve(oof[:, :, keep], y, "log_loss", len(y))
            w = np.zeros(3)
            w[keep] = pair
            ablations[f"drop_{i}"] = w
    models = candidates(x, y, future, seed)
    return dict(models=models, loss=loss, weights=weights, gap=gap, seed=seed)


def run(dataset, config):
    from amlb.results import save_predictions
    from amlb.utils import unsparsify
    from threadpoolctl import threadpool_limits

    if config.type != "classification":
        raise ValueError("RigorPanel only supports classification")
    start = time.monotonic()
    x, future = unsparsify(dataset.train.X_enc, dataset.test.X_enc, fmt="array")
    y = np.asarray(dataset.train.y_enc).ravel().astype(int)
    ablations = {} if config.framework_params.get("ablate") else None
    with threadpool_limits(1):
        output = trial(x, y, future, config.seed, ablations=ablations)
    fit_predict = time.monotonic() - start
    start = time.monotonic()
    p = output["models"] @ output["weights"]
    prediction = p.argmax(1)
    combine = time.monotonic() - start
    path = Path(config.output_predictions_file)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".locked.npz").open("xb") as f:
        np.savez(f, **output)
    if ablations is not None:
        with path.with_suffix(".ablation.npz").open("xb") as f:
            np.savez(f, **ablations)
    truth = np.asarray(dataset.test.y_enc).ravel().astype(int)
    np.save(path.with_suffix(".held.npy"), truth, allow_pickle=False)
    save_predictions(
        dataset=dataset,
        output_file=str(path),
        predictions=prediction,
        probabilities=p,
        truth=truth,
        target_is_encoded=True,
    )
    return dict(models_count=3, training_duration=fit_predict, predict_duration=combine)
