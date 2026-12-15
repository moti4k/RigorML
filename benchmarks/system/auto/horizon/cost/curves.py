"""Measure fit and development time. Keep all test predictions ungraded."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns as now
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from threadpoolctl import threadpool_limits

from benchmarks.system.auto.synthesis.study import fetch
from ml_system.auto import seal

HERE = Path(__file__).parent
INPUTS = HERE / "inputs.json"
STAGES = [4, 12, 36]


def split(rows, fold, y):
    side = rows[rows.fold == fold]
    if set(side.side) != {"TRAIN", "TEST"} or not np.array_equal(
        np.sort(side.row), np.arange(len(y))
    ):
        raise ValueError("Invalid partition")
    train = side.row[side.side == "TRAIN"].to_numpy()
    a, b = train_test_split(train, test_size=0.2, stratify=y[train], random_state=32)
    return a, b, side.row[side.side == "TEST"].to_numpy()


def loss(y, p):
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def prepare(data, fit, idx):
    num = data.select_dtypes(include="number")
    out = []
    if len(num.columns):
        out.append(
            SimpleImputer(strategy="median").fit(num.iloc[fit]).transform(num.iloc[idx])
        )
    cat = data.drop(columns=num.columns)
    if len(cat.columns):
        out.append(
            OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            .fit(cat.iloc[fit])
            .transform(cat.iloc[idx])
        )
    return np.column_stack(out).astype(np.float32)


def trace(frame, y, rows, fold, dest):
    tic = now()
    fit, valid, test = split(rows, fold, y)
    enc = LabelEncoder().fit(y[fit])
    train = enc.transform(y[fit])
    dev = enc.transform(y[valid])
    prior = np.bincount(train) / len(train)
    matrix = prepare(frame, fit, np.r_[fit, valid, test])
    x, v, t = np.split(matrix, [len(fit), len(fit) + len(valid)])
    common = now() - tic
    scores, ns, outputs = {}, {}, {}
    for lab, cls in (("ET", ExtraTreesClassifier), ("RF", RandomForestClassifier)):
        for leaf in [1, 5, 20]:
            k = f"{lab}{leaf}"
            scores[k], ns[k] = [], []
            for j, size in enumerate(STAGES):
                tic = now()
                if not j:
                    tree = cls(
                        warm_start=True,
                        min_samples_leaf=leaf,
                        n_jobs=1,
                        random_state=32,
                    )
                tree.set_params(n_estimators=size).fit(x, train)
                scores[k].append(loss(dev, 0.99 * tree.predict_proba(v) + 0.01 * prior))
                ns[k].append(now() - tic)
                # Independent grading cost excluded, only the prediction is retained.
                outputs[f"{k}_{j}"] = 0.99 * tree.predict_proba(t) + 0.01 * prior
    np.savez(dest, **outputs)
    return dict(
        fold=fold,
        prep=common,
        ns=ns,
        scores=scores,
        hash=seal.sha(dest),
        unit=float(np.log(len(prior))),
        split=sha256(
            fit.astype("<i8").tobytes() + valid.astype("<i8").tobytes()
        ).hexdigest(),
    )


def collect(raw, out):
    out.mkdir(mode=0o700)
    result = []
    for task in json.loads(INPUTS.read_bytes()):
        data, rows = fetch(raw, task)
        y = data.pop(task["target"]).to_numpy()
        for fold in range(3):
            r = trace(data, y, rows, fold, out / f"{task['task']}-{fold}.npz")
            result.append(dict(r, task=task["task"], name=task["name"]))
        print(task["name"], flush=True)
    print(
        seal.save(
            out / "curves.json",
            dict(files=[seal.sha(p) for p in (INPUTS, __file__)], records=result),
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        collect(a.raw, a.output)
