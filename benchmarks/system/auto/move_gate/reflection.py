"""Measure prediction changes without opening evaluation outcomes."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import mirror
from .review import CARD, HERE
from ml_system.auto import book, seal


def flip(row):
    return {k: (v if k in {"age", "spread"} else -v) for k, v in row.items()}


def check(data):
    ticket = json.loads((HERE / "mirror.json").read_bytes())["ticket"]
    lock = seal.load(HERE / "mirror-lock.json", ticket)["inputs"]
    if (
        lock["data"] != seal.sha(data)
        or lock["code"] != seal.sha(mirror.__file__)
        or lock["config"] != seal.sha(CARD)
    ):
        raise ValueError("Source mismatch")
    cfg = json.loads(CARD.read_bytes())["contract"]
    design, labels = [], []
    error = change = total = 0
    for i, raw in enumerate(book.sessions(data)):
        c = book.Clock(raw, cfg)
        if i < 3:
            frame = c.outcomes()[0]["delay_ms"]
            design.append(c.features.loc[frame.clock.to_numpy()])
            labels.append(frame.move[frame.clock].to_numpy())
            continue
        if i == 3:
            raw_rule, odd, even = [
                mirror.factory(k)(
                    pd.concat(design), np.concatenate(labels), cfg["seed"]
                )
                for k in ("raw", "odd", "even")
            ]
        if i < 5:
            continue
        for row in c.features.to_dict("records"):
            a, b, z = raw_rule(row), odd(row), even(row)
            error = max(
                error, abs(b + odd(flip(row))), abs(z - even(flip(row))), abs(a - b - z)
            )
            change += int(abs(a - b) > 1e-10)
            total += 1
    if error > 1e-10 or total != sum(
        len_["history"]
        for len_ in json.loads((HERE / "mirror.json").read_bytes())["audit"]["sessions"]
    ):
        raise ValueError("Reflection identity or coverage failed")
    return dict(observed=total, forecasts_changed=change, max_residual=float(error))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(check(Path(sys.argv[1])), indent=2))
