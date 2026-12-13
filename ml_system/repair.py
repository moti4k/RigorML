"""Learn a conservative classification repair on development errors. No holdout data required."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks.system.repair_first import SEED, control, encode, crossfit, write_once


class Patterns(TransformerMixin, BaseEstimator):
    """Fixed contrasts, train-only thresholds and timing summaries of complete waveforms."""

    def __init__(self, differences=False):
        self.differences = differences

    def _views(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < 10 or not np.isfinite(x).all():
            raise ValueError("Need complete finite waveforms with at least 10 ordered measurements")
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Changed waveform length")
        yield x
        if self.differences:
            yield np.diff(x, axis=1)

    @staticmethod
    def _responses(x):
        # A small deterministic sample of balanced 9-tap contrasts, without padding.
        masks = np.array(list(combinations(range(9), 3)))
        chosen = np.random.default_rng(SEED).choice(len(masks), 16, replace=False)
        bank = np.full((len(chosen), 9), -1.)
        bank[np.arange(len(chosen))[:, None], masks[chosen]] = 2.
        for d in np.unique(np.geomspace(1, max(1, (x.shape[1]-1)//8), 5).astype(int)):
            windows = np.lib.stride_tricks.sliding_window_view(x, int(8*d+1), axis=1)[:, :, ::d]
            yield windows @ bank.T

    def fit(self, x, y=None):
        self.n_features_in_ = x.shape[1]
        self.thresholds_ = []
        for v in self._views(x):
            sample = v[np.linspace(0, len(v)-1, min(64, len(v)), dtype=int)]
            for r in self._responses(sample):
                self.thresholds_.append(np.quantile(r, [.15, .5, .85], axis=(0, 1)))
        return self

    def _chunk(self, x):
        columns = []
        thresholds = iter(self.thresholds_)
        for v in self._views(x):
            columns.extend([v.mean(1, keepdims=True), v.std(1, keepdims=True)])
            for r in self._responses(v):
                columns.extend([(r > cut).mean(1) for cut in next(thresholds)])
                columns.append(r.max(1))
                columns.append(r.argmax(1)/max(1, r.shape[1]-1))
        return np.hstack(columns)

    def transform(self, x):
        return np.vstack([self._chunk(np.asarray(x[i:i+64])) for i in range(0, len(x), 64)])


def variants(kind):
    if kind == "series":
        return ["levels", "levels_changes"]
    if kind == "table":
        return ["forest"]
    raise ValueError("Unknown problem type")


def build(name, x):
    if name == "linear":
        return control(x)
    if name == "forest":
        return make_pipeline(encode(x, scale=False), ExtraTreesClassifier(n_estimators=160,
                             random_state=SEED, n_jobs=1))
    if name in ("levels", "levels_changes"):
        return make_pipeline(Patterns(name == "levels_changes"), StandardScaler(),
                             LogisticRegression(C=.05, max_iter=1500, random_state=SEED))
    raise ValueError("Unknown model")


def alternatives(x, y, kind, initial):
    rows, folds, p = initial
    probs = {"linear": p}
    for name in variants(kind):
        rid, fid, q = crossfit(x, y, lambda fit: build(name, fit))
        if not (np.array_equal(rows, rid) and np.array_equal(folds, fid)):
            raise ValueError("OOF rows must match exactly")
        probs[name] = q
    best_candidate = variants(kind)[-1]
    probs["half"] = (p+probs[best_candidate])/2
    return probs


def choose(y, labels, folds, probs):
    """Require two corrected mistakes net, a majority of fold wins and no large macro recall loss."""
    if len(y) != len(folds) or len(np.unique(folds)) < 2 or not np.isin(y, labels).all():
        raise ValueError("Invalid development split")
    correct = {}
    for key, p in probs.items():
        if (p.shape != (len(y), len(labels)) or not np.isfinite(p).all()
                or (p < 0).any() or not np.allclose(p.sum(1), 1.)):
            raise ValueError("Invalid probabilities")
        correct[key] = labels[p.argmax(1)] == y
    base = correct["linear"]
    results = {}
    choice = "linear"
    for key, win in correct.items():
        changes = win.astype(int)-base.astype(int)
        by_fold = [int(changes[folds == k].sum()) for k in np.unique(folds)]
        macro = float(np.mean([changes[y == c].mean() for c in np.unique(y)]))
        eligible = (changes.sum() >= 2 and sum(n > 0 for n in by_fold)*2 > len(by_fold)
                    and macro >= -.01)
        results[key] = dict(accuracy=float(win.mean()), corrected=int((win & ~base).sum()),
                            broken=int((base & ~win).sum()), fold_net=by_fold,
                            macro_change=macro, eligible=bool(eligible))
        if eligible and win.sum() > correct[choice].sum():
            choice = key
    return {"selected": choice, "development": results}


def predictions(x, y, unseen, kind, selected):
    if not x.columns.equals(unseen.columns):
        raise ValueError("Predictor schema or order changed")
    names = ["linear", variants(kind)[-1]] if selected == "half" else [selected]
    outputs = [build(k, x).fit(x, y).predict_proba(unseen) for k in names]
    return np.mean(outputs, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--kind", choices=("series","table"), required=True)
    parser.add_argument("--predict", type=Path, help="Optional unlabeled rows in training column order")
    parser.add_argument("--independent-rows", action="store_true", required=True,
                        help="Assert row-level stratification is appropriate, no groups or time dependency")
    args = parser.parse_args()
    x = pd.read_csv(args.fit)
    y = x.pop(args.target)
    if y.isna().any() or y.nunique() < 2 or y.value_counts().min() < 2:
        parser.error("Provide complete labels with at least two records per class")
    y = y.astype(str).to_numpy()
    args.out.mkdir(parents=True, exist_ok=False)
    initial = crossfit(x, y, control)
    rows, folds, p = initial
    labels = np.unique(y)
    np.savez_compressed(args.out/"first.npz", rows=rows, folds=folds, proba=p, classes=labels)
    result = choose(y[rows], labels, folds, alternatives(x, y, args.kind, initial))
    write_once(args.out/"decision.json", result)
    if args.predict:
        scores = predictions(x, y, pd.read_csv(args.predict), args.kind, result["selected"])
        pd.DataFrame(scores, columns=labels).to_csv(args.out/"probabilities.csv", index=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
