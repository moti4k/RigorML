"""Lock all selection decisions before grading. No downloads or private inputs in this script."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml_system.auto import information as info
from ml_system.auto.seal import load, save, sha
from ml_system.deep_eda.design import Contract, Design
from ml_system.deep_eda.encoding import Encoding, losses, predict, relative_gain, score
from .transfer import config, inputs

SEEDS = (229, 509, 661)
ARMS = ("linear", "boost")


def native(d, fit, test):
    cls = HistGradientBoostingClassifier if d.width > 1 else HistGradientBoostingRegressor
    model = cls(
        max_iter=70,
        max_leaf_nodes=15,
        early_stopping=False,
        l2_regularization=1.0,
        random_state=d.spec.seed,
    )
    model.fit(d.x.iloc[fit], d.y[fit])
    if d.width == 1:
        return model.predict(d.x.iloc[test])[:, None]
    p = np.zeros((len(test), d.width))
    p[:, model.classes_] = model.predict_proba(d.x.iloc[test])
    return p


def export(d):
    rows = np.r_[d.val, d.check]
    p = np.vstack([native(d, fit, q) for fit, q in [*d.folds, (d.search, d.check)]])
    fields = ["prediction"] if d.width == 1 else [f"p{i}" for i in range(d.width)]
    data = pd.DataFrame(p, columns=fields)
    data.insert(0, "token", d.layout().iloc[rows].token.to_numpy())
    return data


def pick(report, rule):
    if rule == "joint":
        return next((i for i, c in enumerate(report["candidates"]) if len(c["columns"]) == 2), None)
    gains = [
        (c["relative_gain"], -i)
        for i, c in enumerate(report["candidates"])
        if c["relative_gain"] is not None
        and c["relative_gain"] > report["margin"]
        and (rule == "development" or c["decision"] == "replicate")
    ]
    return -max(gains)[1] if gains else None


def audit(d, arm, terms, train, choices):
    control = (
        native(d, d.search, d.audit)
        if arm == "boost"
        else predict(d, Encoding(d, d.search), d.search, d.audit)
    )
    base = losses(d, d.audit, control)
    results = {}
    for rule, index in choices.items():
        pred = control if index is None else info.adjust(d, terms[index][1], train, control, d.audit)
        err = losses(d, d.audit, pred)
        results[rule] = dict(
            score=score(d, err), gain=relative_gain(d, base, err), changed=index is not None
        )
    return dict(control=score(d, base), results=results)


def summarize(rows):
    by_arm = {}
    for arm in ARMS:
        by_arm[arm] = {}
        for rule in ("joint", "development", "replicate"):
            data = [r for r in rows if r["arm"] == arm]
            tasks = sorted({r["name"] for r in data})
            scores = {
                t: float(np.mean([r["results"][rule]["gain"] for r in data if r["name"] == t]))
                for t in tasks
            }
            changes = sum(r["results"][rule]["changed"] for r in data)
            count = Counter(
                "win" if x > 1e-10 else "loss" if x < -1e-10 else "tie" for x in scores.values()
            )
            by_arm[arm][rule] = dict(
                changes=changes,
                counts=dict(count),
                scores=scores,
                mean=float(np.mean(list(scores.values()))),
            )
    return by_arm


def run(folder, root, receipt=None):
    if receipt is None:
        root.mkdir(parents=True, exist_ok=False)
    sources = {
        p.name: sha(p) for p in (Path(__file__), Path(info.__file__), Path(__file__).with_name("pmlb.json"))
    }
    if receipt:
        locks = load(root / "lock.json", receipt)
        if locks["sources"] != sources:
            raise ValueError("Source changed")
    started = monotonic()
    rows = []
    for name, df in inputs(folder):
        for seed in SEEDS:
            d = Design(df, Contract(**config(name, seed)["contract"]))
            for arm in ARMS:
                report, terms, train = info.probe(d, export(d) if arm == "boost" else None)
                choices = {k: pick(report, k) for k in ("joint", "development", "replicate")}
                row = dict(name=name, seed=seed, arm=arm, choices=choices, development=report)
                if receipt:
                    if row != locks["rows"][len(rows)]:
                        raise ValueError(f"Different choice or measurement on replay in {name}")
                    row.update(audit(d, arm, terms, train, choices))
                rows.append(row)
        print(name, len(rows), flush=True)
    total = monotonic() - started
    if receipt:
        print(
            save(
                root / "measured.json",
                dict(receipt=receipt, elapsed=total, results=rows, summary=summarize(rows)),
            )
        )
    else:
        print(save(root / "lock.json", dict(sources=sources, rows=rows, elapsed=total)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--expect")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.inputs, args.out, args.expect)
