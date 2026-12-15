"""One source pilot. Derived from Zhang et al., UCI Beijing Multi-Site Air Quality, CC BY 4.0."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from benchmarks.system.auto.acquisition.study import air
from ml_system.auto.seal import save


def build(raw, out):
    sites = air(raw)
    name, grid, x, _, _, y, wait = next(sites)
    peer, _, _, _, last, _, _ = next(sites)
    if (name, peer) != ("Aotizhongxin", "Changping"):
        raise ValueError("Unexpected station order")
    tick = np.arange(len(y))
    features = [
        "level",
        "change1",
        "change6",
        "change24",
        "mean24",
        "day_cos",
        "year_cos",
        "day_sin",
        "year_sin",
    ]
    local = pd.DataFrame(x, columns=features).assign(decision=tick, label_ready=tick + wait, pm6=y)
    # last[i] is the value at i-1. Reception one hour later is an assumption.
    remote = pd.DataFrame(dict(event=tick[:-1], receipt=tick[1:], peer_value=last[1:]))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    local.to_csv(out / "local.csv", index=False)
    remote.to_csv(out / "peer.csv", index=False)
    save(
        out / "card.json",
        dict(
            domain="forecast",
            goal="Forecast PM2.5 six hours ahead at Aotizhongxin using another station",
            source_tests=["peer"],
            contract=dict(target="pm6", metric="rmse", split="time"),
            source_inventory=dict(
                peer=dict(
                    columns=["peer_value"],
                    rights="permitted",
                    clock="scenario",
                    basis="Zhang et al., UCI dataset 501, CC BY 4.0. Simulated one-hour receipt delay.",
                    cost=0,
                )
            ),
            pilot=dict(
                features=features,
                role="peer",
                split_at=int(grid.searchsorted("2016-03-01")),
                max_age=6,
                stress=5,
                block=168,
            ),
        ),
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
