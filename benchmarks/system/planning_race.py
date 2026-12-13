"""Replay C87 using the frozen C86 development rows and locked outer partitions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, log_loss
from threadpoolctl import threadpool_limits

from ml_system.race import screen
from .planning_c86 import CASES, ROOT, SEEDS, data, digest, estimator, split


def measure(y, selection, frame, keys):
    labels = selection.predict(frame, keys)
    p = selection.predict_proba(frame, keys)
    return dict(accuracy=float(accuracy_score(y, labels)),
                log_loss=float(log_loss(y, p, labels=selection.classes)),
                prediction_sha256=sha256(labels.astype("<i4").tobytes()).hexdigest(),
                probabilities_sha256=sha256(p.astype("<f8").tobytes()).hexdigest())


def experiment(base, out):
    frozen = json.loads((ROOT / "planning-c86-results.json").read_bytes())
    records = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for i, item in enumerate(CASES):
                x, y, groups = data(base, item)
                dev, hold, folds = split(x, y, groups, seed)
                receipt = digest([dev.tolist(), hold.tolist(), [[a.tolist(), b.tolist()] for a, b in folds]])
                if receipt != frozen["splits"][f"{seed}.{i}"]:
                    raise ValueError("Changed assessment units")
                start = time.perf_counter()
                models = {key: estimator(x.iloc[dev], key, seed) for key in "0CEF"}
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always", ConvergenceWarning)
                    fit = screen(x.iloc[dev], y[dev], groups[dev], folds, models)
                row = dict(id=item["id"], seed=seed, split=receipt, trace=fit.trace,
                           convergence_warnings=sum(w.category is ConvergenceWarning for w in seen),
                           planning=measure(y[hold], fit, x.iloc[hold], fit.winner),
                           single=measure(y[hold], fit, x.iloc[hold], (fit.trace["single"],)))
                print(item["id"], seed, round(time.perf_counter() - start, 2), flush=True)
                records.append(row)
                out.write_text(json.dumps(records, indent=2) + "\n")


def comparisons(records):
    old = json.loads((ROOT / "planning-c86-results.json").read_bytes())["results"]
    if len(records) != len(old):
        raise ValueError("Missing or repeated panels")
    metrics = {}
    for key in ("accuracy", "log_loss"):
        panels = []
        for before, after in zip(old, records, strict=True):
            if (before["id"], before["seed"]) != (after["id"], after["seed"]):
                raise ValueError("Wrong task or seed")
            averaged = [np.mean([before["scores"][before["winners"][f"{arm}-{j}"]][key] for j in (0, 1)])
                        for arm in ("plain", "c85")]
            panels.append([*averaged, after["single"][key], after["planning"][key]])
        values = np.asarray(panels).reshape(len(SEEDS), len(CASES), 4).mean(axis=0)
        diffs = (values[:, -1:] - values[:, :-1]) * (1 if key == "accuracy" else -1)
        draws = np.random.default_rng(87).integers(len(CASES), size=(20000, len(CASES)))
        bounds = np.quantile(diffs[draws].mean(axis=1), [.025, .975], axis=0)
        metrics[key] = dict(zip(("plain", "c85", "single", "race"), values.mean(axis=0).tolist()))
        for i, arm in enumerate(("plain", "c85", "single")):
            metrics[key]["gain_vs_" + arm] = dict(mean=float(diffs[:, i].mean()), interval=bounds[:, i].tolist(),
                wins=int((diffs[:, i] > 1e-12).sum()), losses=int((diffs[:, i] < -1e-12).sum()))
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    experiment(args.base, args.out)
    print(json.dumps(comparisons(json.loads(args.out.read_bytes())), indent=2))
