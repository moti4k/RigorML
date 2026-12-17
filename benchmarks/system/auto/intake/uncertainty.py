"""Descriptive resampling after observing group CV. Retain the original decisions."""

import argparse
import json
from pathlib import Path
import numpy as np
from . import transfer


def run(archive, lock, expected):
    report = transfer.run(archive, lock, expected)
    _, y, group = transfer.read(archive)
    raw = lock.read_bytes()
    if transfer.sha(raw) != expected:
        raise ValueError("Lock changed")
    predictions = {name: np.full_like(y, np.nan) for name in report["rmse"]}
    for fold in json.loads(raw)["folds"]:
        for name, vec in predictions.items():
            vec[fold["indices"]] = fold["pred"][name]
    n = np.bincount(group)
    sse = {k: np.bincount(group, weights=(v - y) ** 2) for k, v in predictions.items()}
    rng = np.random.default_rng(75)
    deltas = {key: [] for key in ["trees", "switch", "within"]}
    for _ in range(5000):
        ix = rng.integers(len(n), size=len(n))
        scores = {k: np.sqrt(v[ix].sum() / n[ix].sum()) for k, v in sse.items()}
        for k in deltas:
            deltas[k].append(scores["partial"] - scores[k])
    return dict(
        receipt=expected,
        draws=5000,
        partial_minus_reference={
            k: np.quantile(v, [0.025, 0.5, 0.975]).tolist() for k, v in deltas.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--expect", required=True)
    args = p.parse_args()
    print(
        json.dumps(run(args.archive, args.lock, args.expect), indent=2, allow_nan=False)
    )
