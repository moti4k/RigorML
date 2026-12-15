"""Retrospective slice after scoring. Never pass the realized service flag to prediction."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ml_system.auto.seal import load, save, sha
from . import seoul


def analyze(raw, root, expected):
    rec = load(root / "seoul.json", expected)
    if rec["source"] != seoul.stamp(raw):
        raise ValueError("Check snapshot")
    grid, y = seoul.read(raw)
    flags = pd.read_csv(raw, encoding="latin1", usecols=["Functioning Day"]).iloc[:, 0].to_numpy()
    if not np.isin(flags, ["Yes", "No"]).all():
        raise ValueError("Unexpected service flag")
    results = {}
    for k, (a, b) in seoul.periods(grid).items():
        path = root / (k + ".npz")
        if sha(path) != rec["files"][k]["hash"]:
            raise ValueError("Changed forecasts")
        with np.load(path, allow_pickle=False) as bank:
            loss = pd.DataFrame(
                {name: np.square(y.iloc[a:b].to_numpy() - bank[name]) for name in bank.files}
            )

        def describe(part):
            return dict(
                rows=len(part),
                rmse=np.sqrt(part.mean()).to_dict(),
                gain_sse=float((part.ab - part.abc).sum()),
            )

        result = {label: describe(part) for label, part in loss.groupby(flags[a:b])}
        result["all"] = describe(loss)
        if not all(
            np.isclose(v, rec["results"][k]["rmse"][key])
            for key, v in result["all"]["rmse"].items()
        ):
            raise ValueError("Population changed")
        results[k] = result
    return dict(
        code=sha(__file__),
        original=expected,
        scope="post-hoc by recorded service status",
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--expect", required=True)
    args = p.parse_args()
    save(args.root / "seoul-slices.json", analyze(args.archive, args.root, args.expect))
