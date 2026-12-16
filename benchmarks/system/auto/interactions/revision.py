"""Evaluate the locked attenuation revision on three new panels."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import process_time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.auto import adjustment, seal
from . import study
from .study import m, HERE


EXTRA = json.loads((HERE / "transfer.json").read_bytes())
METRICS = ("global", "half", "add", "joint", "simple")


def samples(folder, key, seen, omit):
    meta = EXTRA[key]
    p = meta["period"]
    path = folder / meta["file"]
    if seal.sha(path) != meta["sha256"]:
        raise ValueError("Changed transfer source")
    with zipfile.ZipFile(path) as z:
        (name,) = z.namelist()
        lines = z.read(name).decode("cp1252").splitlines()
    for i, line in enumerate(lines[lines.index("@data") + 1 :]):
        if not line.strip() or line.startswith("#"):
            continue
        y = np.array(line.rsplit(":", 1)[1].split(","), dtype="<f8")
        if not np.isfinite(y).all():
            raise ValueError("Unexpected missing outcome in a complete transfer series")
        token = y.tobytes()
        if seen.setdefault(token, key) != key:
            raise ValueError("Cross-family duplicate")
        if token in seen["used"]:
            omit["duplicate"] += 1
            continue
        seen["used"].add(token)
        n = len(y) - 2 * p
        fit, stop = 3 * n // 5 - p, 4 * n // 5 - p
        if fit < 24 or stop - fit < 5 or n - p - stop < 5:
            omit["short"] += 1
            continue
        f = study.forecasts(y, p)
        target = y[3 * p :]
        if np.mean((target[:fit] - f[p : p + fit].mean(axis=1)) ** 2) == 0:
            omit["perfect"] += 1
            continue
        yield i, p, m.signals(f, y[2 * p :], p), target, fit, stop


def evaluate(folder):
    t = process_time()
    seen = {
        y.astype("<f8").tobytes(): key
        for key in study.SOURCES
        for y in study.load(folder, key)
    }
    seen["used"] = set()
    panels = {}
    for key in EXTRA:
        rows = []
        omit = Counter()
        for i, p, x, y, fit, stop in samples(folder, key, seen, omit):
            run = m.panel(x, y, fit, ("season", "novelty"))
            simple = m.choose_simple(m.loss(run, y, slice(fit, stop)))
            factors = adjustment.calibrate(run, y, fit, stop, p)
            run["arms"].update(
                adjustment.apply(run, factors), simple=run["arms"][simple]
            )
            scores = m.loss(run, y, slice(stop, None))
            rows.append(
                dict(
                    index=i,
                    n=len(y) - stop,
                    fit_mse=run["fit_mse"],
                    simple=simple,
                    multipliers=factors,
                    mse={a: scores[a] for a in (*METRICS, "regional")},
                )
            )
        summary = {}
        for arm in METRICS:
            delta = np.array(
                [(r["mse"][arm] - r["mse"]["regional"]) / r["fit_mse"] for r in rows]
            )
            summary[arm] = dict(
                median=float(np.median(delta)),
                mean=float(delta.mean()),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                ties=int((delta == 0).sum()),
            )
        panels[key] = dict(records=rows, summary=summary, omitted=dict(omit))
    return dict(
        panels=panels,
        meets_bar=all(
            x["median"] > 0 for v in panels.values() for x in v["summary"].values()
        ),
        source=study.versions(),
        additional={
            Path(p).name: seal.sha(p)
            for p in (
                __file__,
                adjustment.__file__,
                HERE / "REVISION.md",
                HERE / "transfer.json",
            )
        },
        cpu=process_time() - t,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(seal.save(args.output, evaluate(args.folder)))
