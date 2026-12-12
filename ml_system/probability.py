"""Separate model fitting, temperature estimation and recipe selection for log loss."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ("linear", "partner")
ARMS = ("linear", "scaled-linear", "partner", "scaled-partner", "blend")


def partition(y, groups, seed):
    """Fold 0 selects. Fold 1 calibrates. No unit contributes to two roles."""
    x = np.arange(len(y))
    splitter = (StratifiedKFold if groups is None else StratifiedGroupKFold)(
        n_splits=5, shuffle=True, random_state=seed
    )
    folds = [rows for _, rows in splitter.split(x, y, groups)]
    parts = (np.sort(np.concatenate(folds[2:])), folds[1], folds[0])
    if not np.array_equal(np.sort(np.concatenate(parts)), x):
        raise ValueError("Invalid split coverage")
    for rows in parts:
        if not np.array_equal(np.unique(y[rows]), np.unique(y)):
            raise ValueError("A class is missing from fit, calibration or selection")
    if groups is not None:
        occupied = set()
        for rows in parts:
            ids = set(groups[rows])
            if occupied.intersection(ids):
                raise ValueError("Overlapping groups")
            occupied.update(ids)
    return parts


def encoder(text):
    if not text:
        return StandardScaler()
    return FeatureUnion([
        ("word", CountVectorizer(ngram_range=(1, 2), max_features=65000, min_df=2, binary=True)),
        ("char", CountVectorizer(analyzer="char", ngram_range=(3, 5), max_features=80000,
                                 min_df=2, binary=True)),
    ], n_jobs=1)


def estimator(name, text):
    if name not in MODELS:
        raise ValueError("Unknown estimator")
    if name == "partner":
        if text:
            return MultinomialNB(alpha=0.1)
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    control = LogisticRegression(C=4.0 if text else 20.0, max_iter=250 if text else 500,
                                 solver="lbfgs", random_state=0)
    return make_pipeline(TfidfTransformer(), control) if text else control


def logits(model, x, n_classes):
    if not np.array_equal(model.classes_, np.arange(n_classes)):
        raise ValueError("Estimator class order changed")
    if hasattr(model, "decision_function"):
        values = model.decision_function(x)
        if values.ndim == 1:
            values = np.column_stack((np.zeros(len(values)), values))
    else:
        values = model.predict_log_proba(x)
    if values.shape != (x.shape[0], n_classes) or not np.isfinite(values).all():
        raise ValueError("Invalid class scores")
    return values.astype(np.float64, copy=False)


def scale(scores, y):
    """Minimize stable multiclass NLL over one positive inverse temperature."""
    if (scores.ndim != 2 or scores.shape[1] < 2 or not scores.shape[0]
            or not np.isfinite(scores).all() or y.shape != (len(scores),)
            or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= scores.shape[1]):
        raise ValueError("Invalid calibration rows")
    rows = np.arange(len(y))

    def loss(beta):
        return float(-log_softmax(scores * beta, axis=1)[rows, y].mean())

    result = minimize_scalar(loss, bounds=(0.01, 8.0), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Temperature optimization failed")
    return float(result.x) if result.fun < loss(1.0) - 1e-12 else 1.0


def variants(scores, scales):
    arms = {}
    for key in MODELS:
        beta = scales[key]
        if not 0.01 <= beta <= 8.0:
            raise ValueError("Invalid inverse temperature")
        arms[key] = softmax(scores[key], axis=1)
        arms["scaled-" + key] = softmax(scores[key] * beta, axis=1)
    arms["blend"] = (arms["scaled-linear"] + arms["scaled-partner"]) / 2
    for p in arms.values():
        if (p.shape != scores["linear"].shape or not np.isfinite(p).all()
                or not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-12)):
            raise ValueError("Invalid probability distribution")
    return arms


def row_loss(p, y):
    eps = np.finfo(np.float64).eps
    return -np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0 - eps))


def decide(scores, calibration_y, selection_y):
    """Inputs contain calibration scores first and selection scores second."""
    n = len(calibration_y)
    if not len(selection_y) or any(len(scores[k]) != n + len(selection_y) for k in MODELS):
        raise ValueError("Mismatched calibration and selection lengths")
    scales = {k: scale(scores[k][:n], calibration_y) for k in MODELS}
    values = variants({k: scores[k][n:] for k in MODELS}, scales)
    loss = {k: float(row_loss(p, selection_y).mean()) for k, p in values.items()}
    choice = min(ARMS, key=loss.get)
    if loss["linear"] - loss[choice] <= 0.001:
        choice = "linear"
    return dict(inverse_temperature=scales, selection_loss=loss, selected=choice)
