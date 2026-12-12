"""Bound per-example excess log loss using a baseline distribution, without labels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import classify
from .fit_budget import sha

SHARE = 0.5


def check(matrix):
    p = np.asarray(matrix, dtype=np.float64)
    if (p.ndim != 2 or not p.shape[0] or p.shape[1] < 2 or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)):
        raise ValueError("Expected finite class probabilities summing to one per row")
    return p


def guard(baseline, proposal):
    """Return max(baseline/2, z * proposal) with z chosen separately on each row."""
    base, p = check(baseline), check(proposal)
    if base.shape != p.shape:
        raise ValueError("Mismatched probability matrices")
    floor = base * SHARE
    adjust = (p < floor).any(axis=1)
    if not adjust.any():
        return p.copy()
    low, raw = floor[adjust], p[adjust]
    # The clamped classes form a prefix when ordered by descending floor / proposal.
    # Each prefix bounds z by (1 - clamped mass) / remaining proposal mass.
    # The tightest bound sums to one. A remaining mass below 1/2 cannot bind.
    with np.errstate(over="ignore"):
        ratios = np.divide(low, raw, out=np.full_like(raw, np.inf), where=raw > 0)
    order = np.argsort(-ratios, axis=1)
    top = 1 - np.cumsum(np.take_along_axis(low, order, axis=1), axis=1)
    bottom = 1 - np.cumsum(np.take_along_axis(raw, order, axis=1), axis=1)
    z = np.divide(top, bottom, out=np.ones_like(top), where=bottom >= 1-SHARE).min(axis=1)
    result = p.copy()
    result[adjust] = np.maximum(low, raw * z[:, None])
    return check(result)


def alternatives(predictions):
    """Seed outputs share deterministic full fits. Keep the unguarded options for comparison."""
    if not predictions:
        raise ValueError("Missing selected seed forecasts")
    rows = list(predictions.values())
    base = check(rows[0]["linear"])
    if not all(np.array_equal(item["linear"], base) for item in rows):
        raise ValueError("Seed-dependent baseline")
    proposal = np.mean([check(row["selected"]) for row in rows], axis=0)
    return {
        "linear": base,
        "scaled-linear": np.mean([check(row["scaled-linear"]) for row in rows], axis=0),
        **{f"seed-{seed}": item["selected"] for seed, item in predictions.items()},
        "mean": proposal,
        "half": (base + proposal) / 2,
        "guarded": guard(base, proposal),
    }


def read_forecast(path, key):
    with path.open(newline="", encoding="utf-8-sig") as src:
        cols = next(csv.reader(src), [])
    if key not in cols or len(set(cols)) != len(cols) or any(not x.strip() for x in cols):
        raise ValueError("Supply a unique ID column and distinct class columns")
    frame = pd.read_csv(path, dtype={key: str}, keep_default_na=False, float_precision="round_trip")
    ids = frame.pop(key)
    if ids.str.strip().eq("").any() or not ids.is_unique or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Missing or repeated IDs, or malformed rows")
    return ids, list(frame), check(frame.to_numpy())


def from_files(left, right, key):
    ids, classes, base = read_forecast(left, key)
    other, columns, proposal = read_forecast(right, key)
    if not ids.equals(other) or classes != columns:
        raise ValueError("Require identical ID order and class order")
    return ids, classes, proposal, guard(base, proposal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", type=Path, help="Reference probabilities with one column per class")
    source.add_argument("--run", type=Path, help="Trusted local classify run with a shared full fit")
    parser.add_argument("--candidate", type=Path, help="Probabilities aligned to --baseline")
    parser.add_argument("--id", help="Identifier column for both probability files")
    parser.add_argument("--csv", type=Path, help="New inputs for --run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.run:
        if not args.csv or args.id or args.candidate:
            parser.error("Use --run with --csv only")
        key, ids, classes, predictions = classify.predict_all(args.run, args.csv)
        results = alternatives(predictions)
        proposal, values = results["mean"], results["guarded"]
        sources = dict(freeze=sha(args.run / "freeze.json"), csv=sha(args.csv))
    else:
        if not args.candidate or not args.id or args.csv:
            parser.error("Use --baseline with --candidate and --id")
        key = args.id
        ids, classes, proposal, values = from_files(args.baseline, args.candidate, key)
        sources = dict(baseline=sha(args.baseline), candidate=sha(args.candidate))
    with args.output.open("x", encoding="utf-8", newline="") as out:
        classify.submission(key, ids, classes, values).to_csv(out, index=False)
    print(json.dumps(dict(sources=sources, output=sha(args.output), rows=len(ids), classes=len(classes),
                          changed_rows=int(np.any(values != proposal, axis=1).sum()),
                          max_excess_nats=float(-np.log(SHARE))), indent=2))


if __name__ == "__main__":
    main()
