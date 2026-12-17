"""Post-hoc order sensitivity stress. No choice or tuning by outer labels."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ml_system.auto import split_twins
from . import inputs


def replay(root, task):
    x, y, g = inputs.data(root, task)
    fit, test, _ = inputs.split(task, g)
    matches = split_twins.audit(x[fit], x[test])
    fitted, forecasts, roots = [], [], []
    for shift in range(x.shape[1]):
        order = np.roll(np.arange(x.shape[1]), -shift)
        model = HistGradientBoostingRegressor(
            max_iter=96, max_leaf_nodes=15, random_state=76, early_stopping=False
        ).fit(x[fit][:, order], y[fit])
        fitted.append(model.predict(x[fit][:, order]))
        forecasts.append(model.predict(x[test][:, order]))
        if task in ("heating", "cooling"):
            # Inspect the implementation only in this version-specific diagnostic.
            node = model._predictors[0][0].nodes[0]
            col = int(order[node["feature_idx"]])
            threshold = float(node["num_threshold"])
            flags = x[:, col] <= threshold
            if shift == 0:
                reference = flags
            if np.mean(flags[fit] != reference[fit]) > 0.5:
                flags = ~flags
            roots.append(
                dict(
                    first_column=int(order[0]),
                    column=col,
                    cut=threshold,
                    gain=float(node["gain"]),
                    changed_fit=int((flags[fit] != reference[fit]).sum()),
                    changed_test=int((flags[test] != reference[test]).sum()),
                    group_five_mean=float(forecasts[-1][g[test] == 5].mean()),
                )
            )
    ytest = y[test]

    def rmse(p):
        return float(np.mean((p - ytest) ** 2) ** 0.5)

    median = np.median(forecasts, axis=0)
    return dict(
        audit=matches,
        roots=roots,
        max_fit_range=float(np.ptp(fitted, axis=0).max()),
        max_query_range=float(np.ptp(forecasts, axis=0).max()),
        changed_queries=int((np.ptp(forecasts, axis=0) > 1e-8).sum()),
        original=rmse(forecasts[0]),
        median=rmse(median),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    p = parser.parse_args()
    print(
        json.dumps(
            {task: replay(p.root, task) for task in inputs.TASKS},
            indent=2,
            allow_nan=False,
        )
    )
