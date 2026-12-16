"""Pin both streams before evaluating forward selection."""

from pathlib import Path
import argparse
import json
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from ml_system.auto import overflow, seal
from ..acquisition.markets import FILES
from . import study


def streams(mints, trades):
    if seal.sha(trades) != FILES["trades"]:
        raise ValueError("Expected the Marketlens archive")
    yield (
        "launch",
        study.inputs(mints),
        dict(
            unit="day",
            fit_blocks=18,
            test_blocks=13,
            start_ms=int(np.datetime64("2026-05-09", "ms").astype(int)),
            capacity=50,
        ),
    )
    start = int(np.datetime64("2026-06-15", "ms").astype(int))
    ts = pq.read_table(trades, columns=["collected_at_ms"], use_threads=False)[
        "collected_at_ms"
    ].to_numpy()
    ts = ts[(ts >= start) & (ts < start + 86400000)]
    yield (
        "prints",
        ts,
        dict(
            unit="hour",
            covered_from_ms=start,
            fit_blocks=13,
            test_blocks=9,
            start_ms=start + 3600000,
            capacity=1000,
        ),
    )


def source():
    return dict(
        inputs=[study.DATA, FILES["trades"]],
        code=[
            seal.sha(p)
            for p in (overflow.__file__, __file__, study.ac.__file__, study.__file__)
        ],
        plans=[seal.sha(study.HERE / name) for name in ("ABLATION.md", "TRANSFER.md")],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mints", type=Path)
    p.add_argument("prints", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--audit")
    a = p.parse_args()
    with threadpool_limits(1):
        if not a.audit:
            studies = {
                k: overflow.freeze(ts, c, trim=k == "launch")
                for k, ts, c in streams(a.mints, a.prints)
            }
            print(seal.save(a.path, dict(source=source(), studies=studies)))
        else:
            frozen = seal.load(a.path, a.audit)
            if frozen["source"] != source():
                raise ValueError("Source changed")
            report = {
                k: overflow.evaluate(ts, frozen["studies"][k])
                for k, ts, c in streams(a.mints, a.prints)
            }
            print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
