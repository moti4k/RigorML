"""Exploratory simulation error sensitivity on the same twelve periods, no selection."""

from pathlib import Path
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits

from .study import prices, START, timedelta, outcomes, risk


def run(root):
    panel = prices(root).ffill()
    rows = []
    for base in range(5300, 6900, 100):
        scores = []
        for i in range(12):
            p = panel.loc[: START + timedelta(days=28 * i)].to_numpy()[-61:]
            x = np.diff(np.log(p), axis=0)
            y = outcomes(panel, i)
            joint = risk.forecast(x, seed=base + i)["joint"]
            relative = risk.forecast(x - x.mean(1, keepdims=True), seed=base + i)[
                "independent"
            ]
            scores.append([risk.rps(a, y) for a in (joint, relative)])
        joint, relative = np.mean(scores, axis=0)
        rows.append(dict(base=base, joint=float(joint), relative=float(relative)))
    return rows


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(Path(sys.argv[1])), indent=2))
