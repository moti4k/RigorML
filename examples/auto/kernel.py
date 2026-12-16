"""An example original candidate. Run only on a trusted local exchange directory."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV


def fit_predict(root, output):
    schema = json.loads((root / "schema.json").read_bytes())
    precision = "round_trip" if schema.get("csv_precision") == "round_trip" else None
    train = pd.read_csv(root / "fit.csv", float_precision=precision)
    test = pd.read_csv(root / "query.csv", float_precision=precision)
    features = [k for k in train if k not in (schema["target"], "__unit", "__series")]
    scale = StandardScaler().fit(train[features])
    x = scale.transform(train[features])
    z = scale.transform(test[features])
    y = train[schema["target"]].to_numpy()
    if schema["labels"] is not None:
        if schema["split"] != "iid":
            raise ValueError("This example calibrates only independent classes")
        model = CalibratedClassifierCV(SVC(C=5), cv=3).fit(x, y)
        if model.classes_.tolist() != schema["labels"]:
            raise ValueError("Changed class order")
        values = model.predict_proba(z)
    else:
        gamma = 1.0 / max(1, x.shape[1])
        center = np.mean(y)
        reg = KernelRidge(kernel="rbf", gamma=gamma, alpha=0.3).fit(x, y - center)
        values = (center + reg.predict(z))[:, None]
    frame = pd.DataFrame(values, columns=schema["columns"][1:])
    frame.insert(0, "token", test.token)
    frame.to_csv(output, index=False, mode="x")


if __name__ == "__main__":
    fit_predict(Path(sys.argv[1]), Path(sys.argv[2]))
