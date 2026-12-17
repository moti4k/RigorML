"""Post-selection explanation of fixed predictions. No forecast fitting or tuning."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from . import study


def square(a, b):
    """Coefficients of (a*r + b*d)^2 in the basis r², rd, d²."""
    return (a * a, 2 * a * b, b * b)


def explain(y, baseline, alternative):
    r = y - np.asarray(baseline, float)
    d = np.asarray(alternative, float) - baseline
    if y.shape != r.shape or r.shape != d.shape or not len(y):
        raise ValueError("Mismatched or empty panel")
    cross = (r @ d) / len(r)
    energy = (d @ d) / len(r)
    gain = 2 * cross - energy
    direct = np.mean(r * r - (r - d) ** 2)
    if not np.isclose(gain, direct, atol=1e-10, rtol=1e-10):
        raise ValueError("Squared error identity did not reproduce")
    return dict(
        twice_alignment=float(2 * cross),
        size_cost=float(energy),
        mse_reduction=float(gain),
    )


def run(root, lock, expected):
    coeff = [a - b for a, b in zip(square(1, 0), square(1, -1))]
    if coeff != [0, 2, -1]:
        raise ArithmeticError("Unexpected coefficients")
    # Independent exact check of the integer identity and common-denominator transfer.
    for i in range(-32, 33):
        for j in range(-32, 33):
            r, d = Fraction(i, 11), Fraction(j, 13)
            if r * r - (r - d) ** 2 != 2 * r * d - d * d:
                raise ArithmeticError("Exact check failed")
    raw = lock.read_bytes()
    if study.sha(raw) != expected:
        raise ValueError("Incorrect forecast digest")
    tasks = json.loads(raw)["tasks"]
    results = {}
    for task in study.TASKS:
        frozen = tasks[task]
        _, groups, test, y = study.read(root, task, True)
        if frozen["test_indices"] != np.flatnonzero(test).tolist():
            raise ValueError("Incorrect indices")
        predictions = frozen["predictions"]
        base = np.asarray(predictions["trees"])
        groups = groups[test]
        results[task] = {}
        for name in ["within", "surfaces"]:
            q = np.asarray(predictions[name])
            if q.shape != base.shape or base.shape != y.shape:
                raise ValueError("Mismatched predictions")
            parts = []
            for g in np.unique(groups):
                ix = groups == g
                parts.append(explain(y[ix], base[ix], q[ix])["mse_reduction"])
            results[task][name] = dict(
                **explain(y, base, q),
                groups_better=sum(p > 0 for p in parts),
                groups_total=len(parts),
                worst_group=min(parts)
            )
    return dict(
        coefficients=coeff, rational_checks=65**2, receipt=expected, tasks=results
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--expect", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.lock, args.expect), indent=2, allow_nan=False))
