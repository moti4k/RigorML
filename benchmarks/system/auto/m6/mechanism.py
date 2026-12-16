"""Diagnostic ablation on both published panels after the primary analysis."""

from pathlib import Path
import sys
import json
import numpy as np
from threadpoolctl import threadpool_limits

from .study import prices, START, timedelta, outcomes, crypto, risk, grade


def ablate(p, i, y):
    x = np.diff(np.log(p[-61:]), axis=0)
    seed = 5200 + i
    scores = grade(risk.forecast(x, seed=seed), y)
    relative = x - x.mean(1, keepdims=True)
    raw = risk.forecast(relative, seed=seed)
    x -= x.mean(0)
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((4096, len(x))) @ x / np.sqrt(len(x) - 1)
    scaled = draws / np.sqrt(rng.chisquare(4, size=(4096, 1)) / 4)
    if not np.array_equal(risk.simulation(scaled, 5), risk.simulation(draws, 5)):
        raise ValueError("Common positive scale changed ranks")
    return dict(
        raw=scores["independent"],
        joint=scores["joint"],
        relative=risk.rps(raw["independent"], y),
        joint_abs_shift=abs(risk.rps(raw["joint"], y) - scores["joint"]),
    )


def summarize(rows):
    avg = {
        k: float(np.mean([r[k] for r in rows])) for k in ("raw", "relative", "joint")
    }
    return dict(
        n=len(rows),
        **avg,
        gain=avg["raw"] - avg["relative"],
        remaining=avg["relative"] - avg["joint"],
        max_joint_shift=max(r["joint_abs_shift"] for r in rows),
    )


def run(root, spot):
    panel = prices(root).ffill()
    m6 = [
        ablate(
            panel.loc[: START + timedelta(days=28 * i)].to_numpy(),
            i,
            outcomes(panel, i),
        )
        for i in range(12)
    ]
    other = {
        y: [
            ablate(p[: j + 1], i, risk.observed(p[j + 24] / p[j] - 1))
            for i, j in enumerate(range(71, 696, 24))
        ]
        for y, p in crypto(spot).items()
    }
    return dict(
        m6=summarize(m6),
        crypto=summarize(sum(other.values(), [])),
        quarters=[summarize(m6[j : j + 3]) for j in range(0, 12, 3)],
        months={k: summarize(rows) for k, rows in other.items()},
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
