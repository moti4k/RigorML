"""Fit a binary F1 operating point using out-of-fold probabilities, then apply it to new rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


def probabilities(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite positive-class probabilities in [0, 1]")
    return p


def metrics(truth, predicted):
    y = np.asarray(truth, dtype=bool)
    pred = np.asarray(predicted, dtype=bool)
    if y.shape != pred.shape or y.ndim != 1:
        raise ValueError("Misaligned binary decisions")
    correct = int(np.sum(y & pred))
    total, calls = int(y.sum()), int(pred.sum())
    return dict(precision=correct/max(1, calls), recall=correct/max(1, total),
                f1=2*correct/max(1, calls+total), calls=calls, positives=total)


def boundary(y, p):
    """Evaluate every achievable nonempty prediction set in O(n log n), strictest tie first."""
    if len(np.unique(y)) != 2:
        raise ValueError("Each development fold needs examples of both classes")
    order = np.argsort(-p, kind="stable")
    sorted_p = p[order]
    ends = np.flatnonzero(np.r_[sorted_p[:-1] != sorted_p[1:], True])
    true_positives = np.cumsum(y[order], dtype=np.int64)[ends]
    scores = 2*true_positives/(ends+1+int(y.sum()))
    return float(sorted_p[ends[np.argmax(scores)]])


def fit(truth, values, folds, groups=None):
    """Fit on OOF rows only. Any supplied group must belong to exactly one fold."""
    p = probabilities(values)
    y = np.asarray(truth)
    f = np.asarray(folds)
    if (y.shape != p.shape or f.shape != p.shape or not np.isin(y, [0, 1]).all()
            or pd.isna(f).any() or any(not str(x).strip() for x in f)):
        raise ValueError("Require one binary label and fold per probability")
    if groups is not None:
        g = np.asarray(groups)
        if g.shape != f.shape or pd.isna(g).any() or any(not str(x).strip() for x in g):
            raise ValueError("Invalid group identifiers")
        if pd.DataFrame(dict(group=g, fold=f)).groupby("group")["fold"].nunique().max() > 1:
            raise ValueError("A group appears in multiple folds")
    codes, ids = pd.factorize(f, sort=True)
    if len(ids) < 3:
        raise ValueError("Use at least three out-of-fold partitions")
    blocks = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    thresholds = [boundary(y[ix], p[ix]) for ix in blocks]
    cutoff = float(np.median(thresholds))
    return dict(version=1, metric="binary_f1", comparison=">=", positive=1, cutoff=cutoff,
                fold_cutoffs=thresholds, rows=len(y), grouped=groups is not None,
                scope="Development-only threshold. Evaluate on separate held rows.")


def apply(policy, values):
    p = probabilities(values)
    thresholds = probabilities(policy["fold_cutoffs"])
    if (policy["version"] != 1 or policy["metric"] != "binary_f1" or policy["comparison"] != ">="
            or policy["positive"] != 1 or len(thresholds) < 3 or policy["cutoff"] != float(np.median(thresholds))):
        raise ValueError("Changed or unsupported threshold policy")
    return (p >= policy["cutoff"]).astype(int)


def load(path, *, training):
    frame = pd.read_csv(path, dtype={"id": str, "group": str, "fold": str}, float_precision="round_trip")
    fields = {"id", "probability"}
    if training:
        fields.update({"target", "fold"})
        if "group" in frame:
            fields.add("group")
    if (set(frame) != fields or not frame.id.is_unique or frame.id.isna().any()
            or frame.id.str.strip().eq("").any()):
        raise ValueError("Expected unique IDs and exactly these columns " + ", ".join(sorted(fields)))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("fit", help="CSV columns id,fold,target,probability and optionally group")
    train.add_argument("--oof", type=Path, required=True)
    predict = sub.add_parser("apply", help="Unlabeled CSV columns id,probability")
    predict.add_argument("--policy", type=Path, required=True)
    predict.add_argument("--predictions", type=Path, required=True)
    for command in (train, predict):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "fit":
            frame = load(args.oof, training=True)
            policy = fit(frame.target, frame.probability, frame.fold, frame.get("group"))
            policy["oof_sha256"] = sha256(args.oof.read_bytes()).hexdigest()
            with args.out.open("x") as stream:
                print(json.dumps(policy, indent=2, allow_nan=False), file=stream)
        else:
            frame = load(args.predictions, training=False)
            frame["decision"] = apply(json.loads(args.policy.read_bytes()), frame.probability)
            frame.to_csv(args.out, index=False, mode="x")
    except (OSError, KeyError, TypeError, ValueError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
