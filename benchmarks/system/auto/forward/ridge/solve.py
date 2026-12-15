"""Generate and validate all three submissions from the six supplied CSVs."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import KFold, StratifiedKFold


ROOT = Path(__file__).resolve().parent


def read_task(key):
    train = pd.read_csv(ROOT / f"{key}_train.csv")
    y = train.pop("target").to_numpy()
    query = pd.read_csv(ROOT / f"{key}_query.csv")
    assert train.columns.equals(query.columns)
    return train, y, query


def rmse(y, p):
    return np.sqrt(np.mean((y - p)**2))


def classify(train, y, query):
    """Quadratic discriminant with partial covariance pooling."""
    x = train.to_numpy()
    groups = [x[y == j] for j in range(3)]
    covs = [np.cov(z.T) for z in groups]
    pooled = sum((len(z) - 1) * cov for z, cov in zip(groups, covs)) / (len(y) - 3)
    scores = []
    for z, cov in zip(groups, covs):
        v = 0.65 * cov + 0.35 * pooled
        v = 0.70 * v + 0.30 * np.diag(np.diag(v))
        d = query.to_numpy() - z.mean(axis=0)
        dist = np.sum(np.linalg.solve(v, d.T).T * d, axis=1)
        scores.append(np.log(len(z)) - 0.5 * (np.linalg.slogdet(v)[1] + dist))
    # A small uniform component bounds the cost of extreme tail predictions.
    p = softmax(np.stack(scores, axis=1) / 0.75, axis=1)
    return 0.99997 * p + 0.00001


def predict_b(train, y, query):
    """Use stronger shrinkage for the second-order terms than the main effects."""
    x = train.to_numpy()
    mu, sd = x.mean(axis=0), x.std(axis=0)
    idx = np.array([1, 2, 3, 9])
    i, j = np.triu_indices(len(idx))

    def features(frame):
        u = (frame.to_numpy() - mu) / sd
        products = u[:, idx[i]] * u[:, idx[j]]
        return np.column_stack([np.ones(len(u)), u, products])

    x = features(train)
    penalty = np.diag([0.] + [14.] * train.shape[1] + [620.] * len(i))
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return np.clip(features(query) @ beta, 65, 285)


def predict_c(train, y, query):
    """A sparse quadratic based only on the sensors."""
    def features(frame):
        return np.column_stack([
            np.ones(len(frame)), (frame.s1 - frame.s2)**2, frame.s3 * frame.s4, frame.s3,
        ])

    beta = np.linalg.lstsq(features(train), y, rcond=None)[0]
    return features(query) @ beta


def forward_splits(batch):
    for start in range(21, 51, 10):
        yield (np.flatnonzero(batch < start), np.flatnonzero(batch.between(start, start + 9)))


def run(key, model):
    train, y, query = read_task(key)
    if key == "a":
        folds = StratifiedKFold(5, shuffle=True, random_state=127).split(train, y)
    elif key == "b":
        folds = KFold(4, shuffle=True, random_state=127).split(train)
    else:
        folds = forward_splits(train.batch)

    truths, predictions = [], []
    for tr, va in folds:
        p = model(train.iloc[tr], y[tr], train.iloc[va])
        predictions.append(p)
        truths.append(y[va])
        if key == "c":
            print(f"c batches {train.batch.iloc[va].min()}-{train.batch.iloc[va].max()} RMSE {rmse(y[va], p):.7f}")
    truth, p = np.concatenate(truths), np.concatenate(predictions)
    if key == "a":
        columns = ["p0", "p1", "p2"]
        loss = -np.mean(np.log(p[np.arange(len(truth)), truth]))
        print(f"a CV natural log loss {loss:.8f}")
    else:
        columns = ["prediction"]
        print(f"{key} CV RMSE {rmse(truth, p):.7f}")

    pred = model(train, y, query)
    output = pd.DataFrame(pred, columns=columns)
    filename = ROOT / f"{key}.csv"
    output.to_csv(filename, index=False)
    check = pd.read_csv(filename)
    assert check.columns.tolist() == columns
    assert check.shape == (len(query), len(columns))
    assert np.isfinite(check.to_numpy()).all()
    np.testing.assert_allclose(check.to_numpy(), output.to_numpy(), rtol=1e-10, atol=1e-12)
    if key == "a":
        assert (check.to_numpy() > 0).all()
        np.testing.assert_allclose(check.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    print(f"Verified {filename.name} with {len(check)} rows")


if __name__ == "__main__":
    run("a", classify)
    run("b", predict_b)
    run("c", predict_c)
    print(f"CPU seconds {time.process_time():.3f}")
