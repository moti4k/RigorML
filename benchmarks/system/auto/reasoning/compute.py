"""One small development replay. Explicit machine and fitter, local files only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

SOURCE = "3c1fc11025f8424f8d95802d8b7086dffd3f73a552c6dcab3d973620986194b2"
BRANCHES = {
    "ridge": "linear",
    "hist": "hist",
    "extra": "extra",
    "cat-cpu": "cat",
    "cat-gpu": "cat",
}


def train(path, host, method, cuts):
    import numpy as np
    import sklearn
    from ml_system.auto.group_folds import balanced, row_hash
    from threadpoolctl import threadpool_limits

    if sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Check the UCI 294 data.csv digest")
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    x, y = table[:, :-1], table[:, -1]
    groups = np.unique(x, axis=0, return_inverse=True)[1].reshape(-1)
    folds = list(balanced(groups, 4))
    info = dict(sklearn=sklearn.__version__, numpy=np.__version__)
    if method == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        def model():
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    elif method == "hist":
        from sklearn.ensemble import HistGradientBoostingRegressor

        def model():
            return HistGradientBoostingRegressor(
                max_iter=180, early_stopping=False, random_state=85
            )

    elif method == "extra":
        from sklearn.ensemble import ExtraTreesRegressor

        def model():
            return ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=85)

    else:
        import catboost

        info["catboost"] = catboost.__version__

        def model():
            opts = (
                dict(task_type="GPU", devices="0", gpu_ram_part=0.15)
                if method == "cat-gpu"
                else dict(task_type="CPU")
            )
            return catboost.CatBoostRegressor(
                iterations=180,
                depth=7,
                learning_rate=0.1,
                loss_function="RMSE",
                border_count=128,
                random_seed=85,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
                **opts
            )

    result = []
    with threadpool_limits(1):
        for i in cuts:
            fit, test = folds[i]
            start = time.monotonic()
            pred = model().fit(x[fit], y[fit]).predict(x[test])
            elapsed = time.monotonic() - start
            err = pred - y[test]
            result.append(
                dict(
                    fold=i,
                    rows=len(test),
                    fit=row_hash(fit),
                    test=row_hash(test),
                    rmse=float(np.sqrt(np.mean(err**2))),
                    seconds=elapsed,
                )
            )
    return dict(
        host=host, method=method, source=SOURCE, versions=info, measurements=result
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("host")
    parser.add_argument("method", choices=tuple(BRANCHES))
    parser.add_argument("folds", type=int, choices=range(4), nargs="+")
    a = parser.parse_args()
    print(json.dumps(train(a.data, a.host, a.method, a.folds), allow_nan=False))


if __name__ == "__main__":
    main()
