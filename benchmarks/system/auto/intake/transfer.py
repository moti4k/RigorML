"""Prospective nested grouped check of the correction rule on a different family."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import GroupKFold

from ml_system.auto import squared_gain, support
from .study import sha

DATA = "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"


def read(path):
    import xlrd

    raw = path.read_bytes()
    if sha(raw) != DATA:
        raise ValueError("Unexpected concrete data")
    with ZipFile(BytesIO(raw)) as z:
        book = xlrd.open_workbook(file_contents=z.read("Concrete_Data.xls"))
    sheet = book.sheet_by_index(0)
    values = np.array([sheet.row_values(i) for i in range(1, sheet.nrows)], float)
    if values.shape != (1030, 9) or not np.isfinite(values).all():
        raise ValueError("Invalid input shape or values")
    g = np.unique(values[:, :7], axis=0, return_inverse=True)[1].reshape(-1)
    return values[:, :8], values[:, 8], g


def predict(x, y, groups, q):
    a, b = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for fit, dev in GroupKFold(4).split(x, groups=groups):
        if np.intersect1d(groups[fit], groups[dev]).size:
            raise ValueError("Inner split overlap")
        result = support.models(x[fit], y[fit], groups[fit], x[dev])
        a[dev], b[dev] = result["trees"], result["within"]
    rule = squared_gain.diagnose(y, a, b)
    result = support.models(x, y, groups, q)
    z = result["trees"]
    result["switch"] = result["within"] if rule["mse_reduction"] > 0 else z
    result["partial"] = z + rule["development_factor"] * (result["within"] - z)
    return dict(rule=rule, pred={k: v.tolist() for k, v in result.items()})


def run(archive, lock, expect=None):
    x, y, g = read(archive)
    code = {
        Path(p).name: sha(Path(p).read_bytes())
        for p in (__file__, support.__file__, squared_gain.__file__)
    }
    splits = list(GroupKFold(5).split(x, groups=g))
    if expect is None:
        folds = []
        for fit, dev in splits:
            if np.intersect1d(g[fit], g[dev]).size:
                raise ValueError("Outer split overlap")
            folds.append(
                dict(indices=dev.tolist(), **predict(x[fit], y[fit], g[fit], x[dev]))
            )
        raw = json.dumps(dict(folds=folds, code=code), allow_nan=False).encode()
        with lock.open("xb") as f:
            f.write(raw)
        return sha(raw)
    raw = lock.read_bytes()
    if sha(raw) != expect:
        raise ValueError("Unexpected receipt")
    payload = json.loads(raw)
    if payload["code"] != code or len(payload["folds"]) != 5:
        raise ValueError("Changed source or fold count")
    losses = {
        k: np.full(len(y), np.nan)
        for k in ("trees", "within", "ridge", "switch", "partial")
    }
    results = []
    for (_, dev), fold in zip(splits, payload["folds"]):
        if fold["indices"] != dev.tolist():
            raise ValueError("Wrong validation rows")
        for k, err in losses.items():
            p = np.asarray(fold["pred"][k])
            if p.shape != dev.shape or not np.isfinite(p).all():
                raise ValueError("Bad predictions")
            err[dev] = (y[dev] - p) ** 2
        results.append(
            dict(
                rule=fold["rule"],
                rmse=support.scores({k: v[dev] for k, v in losses.items()}),
            )
        )
    totals = {k: np.bincount(g, weights=v) for k, v in losses.items()}
    improvements = {k: int(np.sum(v < totals["trees"])) for k, v in totals.items()}
    return dict(
        code=code,
        receipt=expect,
        rows=len(x),
        groups=len(np.unique(g)),
        folds=results,
        rmse=support.scores(losses),
        groups_better_than_trees=improvements,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--expect")
    args = p.parse_args()
    result = run(args.archive, args.lock, args.expect)
    print(json.dumps(result, indent=2, allow_nan=False) if args.expect else result)
