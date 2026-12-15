"""Post hoc response to a shared shift. Only for the reviewed, frozen predictors."""

import argparse
import hashlib
import json

import numpy as np

from .design import HERE
from .review import inspect, predictions
from .tasks import inputs


def compare(task, source, reference):
    from .runner import run

    X, y, Q = inputs(task, "audit")
    changed = Q.copy()
    if task == "A":
        changed[:, :4] *= 1.8
    elif task == "B":
        changed[:, 2:4] += 1
    else:
        raise ValueError("Unknown task")
    receipt = run(task, (X, y, np.vstack((Q, changed))), source)
    values = np.asarray(receipt["prediction"])
    if values.shape != (2 * len(Q),) or not np.isfinite(values).all():
        raise ValueError("Invalid response")
    original, shifted = np.split(values, 2)
    np.testing.assert_allclose(original, reference, rtol=0, atol=1e-6)
    delta = np.abs(shifted - original)
    return dict(
        median=float(np.median(delta)),
        p95=float(np.quantile(delta, 0.95)),
        rms=float(np.sqrt(np.mean(delta**2))),
        cpu_s=receipt["cpu_s"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", required=True)
    parser.add_argument("--refit-reviewed", action="store_true", required=True)
    args = parser.parse_args()
    plan, record, _ = inspect(args.expect)
    reference = predictions(plan)
    report = {}
    for arm in plan["arms"]:
        source = (HERE / arm / "2.txt").read_bytes()
        if hashlib.sha256(source).hexdigest() != record["arms"][arm][-1]["source"]:
            raise ValueError("Source changed during stress check")
        report[arm] = {k: compare(k, source.decode(), reference[k, arm]) for k in ("A", "B")}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
