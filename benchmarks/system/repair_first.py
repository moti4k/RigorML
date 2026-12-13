"""One initial attempt per task. Read only the fit partition. Persist predictions before review."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .repair_data import SEED, TASKS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_once(path, record):
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def data(root, task, part="fit"):
    meta = json.loads((root / "meta" / (task + ".json")).read_text())
    path = root / part / (task + ".parquet")
    if digest(path) != meta[part]:
        raise ValueError(f"{task}: input changed")
    x = pd.read_parquet(path)
    y = x.pop("__class").astype(str).to_numpy()
    return x, y, meta


def encode(x, scale=True):
    numeric = list(x.select_dtypes(include=np.number))
    category = [c for c in x if c not in numeric]
    num = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                        StandardScaler() if scale else "passthrough")
    return ColumnTransformer([("num", num, numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), category)])


def control(x):
    return make_pipeline(encode(x), LogisticRegression(C=1., max_iter=1500, random_state=SEED))


def splits(y):
    # A class with a single member cannot be held out while keeping it in training.
    _, ids, counts = np.unique(y, return_counts=True, return_inverse=True)
    eligible = np.flatnonzero(counts[ids] >= 2)
    k = min(3, int(counts[ids[eligible]].min()))
    for _, held in StratifiedKFold(k, shuffle=True, random_state=SEED).split(eligible, y[eligible]):
        yield np.setdiff1d(np.arange(len(y)), eligible[held]), eligible[held]


def crossfit(x, y, make):
    rows, folds, probabilities = [], [], []
    labels = np.unique(y)
    for i, (train, test) in enumerate(splits(y)):
        model = make(x.iloc[train]).fit(x.iloc[train], y[train])
        if not np.array_equal(model.classes_, labels):
            raise ValueError("Class order changed")
        probabilities.append(model.predict_proba(x.iloc[test]))
        rows.extend(test)
        folds.extend([i] * len(test))
    return np.array(rows), np.array(folds), np.vstack(probabilities)


def evaluate(root, output):
    output.mkdir(exist_ok=True, parents=True)
    records = {}
    for task in TASKS:
        x, y, meta = data(root, task)
        rows, folds, p = crossfit(x, y, control)
        labels = np.unique(y)
        mistake = labels[p.argmax(1)] != y[rows]
        file = output / (task + ".npz")
        with file.open("xb") as f:
            np.savez_compressed(f, rows=rows, folds=folds, proba=p)
        records[task] = dict(input=meta, evidence=digest(file), train_n=len(y), oof_n=len(rows),
                             width=x.shape[1], classes=len(labels), wrong=int(mistake.sum()),
                             confident_wrong=int((mistake & (p.max(1) >= .9)).sum()),
                             worst_recall=float(min(1 - mistake[y[rows] == c].mean()
                                                    for c in np.unique(y[rows]))))
        print(task, int(mistake.sum()), len(rows), flush=True)
    write_once(output / "first.json", dict(code=digest(Path(__file__)), tasks=records))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
