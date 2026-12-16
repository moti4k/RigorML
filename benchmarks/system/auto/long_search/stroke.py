"""One handwritten-digit challenger. Train only on the exported fit rows."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC


def features(frame):
    pixels = frame.to_numpy(dtype=float).reshape(-1, 8, 8) / 16
    # Differences between adjacent pixels retain stroke direction. Pool local energy
    # in overlapping regions to make small displacements less expensive.
    gy, gx = np.gradient(pixels, axis=(1, 2))
    directions = np.stack(
        [gx, gy, (gx + gy) / np.sqrt(2), (gx - gy) / np.sqrt(2)], axis=3
    )
    energy = np.abs(directions)
    patches = [
        energy[:, i : i + 4, j : j + 4].mean(axis=(1, 2))
        for i in (0, 2, 4)
        for j in (0, 2, 4)
    ]
    return np.column_stack([pixels.reshape(-1, 64), 2 * np.column_stack(patches)])


def run(folder, dest):
    schema = json.loads((folder / "schema.json").read_text())
    fit = pd.read_csv(folder / "fit.csv")
    query = pd.read_csv(folder / "query.csv", dtype={"token": str})
    y = fit.pop(schema["target"])
    ids = query.pop("token")
    # Independent probability calibration within fit rows, for this IID task only.
    from sklearn.calibration import CalibratedClassifierCV

    model = CalibratedClassifierCV(SVC(C=5), method="sigmoid", cv=5, ensemble=False)
    model.fit(features(fit), y)
    if list(model.classes_) != schema["labels"]:
        raise ValueError("Check class order")
    out = pd.DataFrame(
        model.predict_proba(features(query)), columns=schema["columns"][1:]
    )
    out.insert(0, "token", ids)
    out.to_csv(dest, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    run(a.folder, a.dest)
