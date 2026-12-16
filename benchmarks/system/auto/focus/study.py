"""Measure selection inside the outer training split. No network or public scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto.seal import sha, save, source

HERE = Path(__file__).parent
DROP = {146819: ["Study", "Run"], 14954: ["timestamp", "cylinder_number", "job_number"]}
SEEDS = (421, 947)


def read(row, root):
    tid = row["task"]
    paths = {e: root / f"{tid}.{e}" for e in ("pq", "arff")}
    for k, path in paths.items():
        if sha(path) != row[k]["sha256"]:
            raise ValueError(f"Unmatched input {path.name}")
    frame = pd.read_parquet(paths["pq"])
    y = frame.pop(row["target"])
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Need binary targets")
    x = frame.drop(columns=DROP.get(tid, []))
    lines = paths["arff"].read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if s.strip().lower() == "@data") + 1
    splits = pd.read_csv(
        paths["arff"], skiprows=start, names=["kind", "row", "repeat", "fold"]
    )
    return x, y.to_numpy(), partition(splits, len(y))


def partition(splits, n):
    if set(splits["repeat"]) != {0} or set(splits.fold) != set(range(10)):
        raise ValueError("Use the pinned ten-fold split")
    out = []
    for _, g in splits.groupby("fold"):
        fit, test = (g.loc[g.kind == k, "row"].to_numpy() for k in ("TRAIN", "TEST"))
        if not len(test) or not np.array_equal(np.sort(np.r_[fit, test]), np.arange(n)):
            raise ValueError("Invalid fold")
        out.append((fit, test))
    if not np.array_equal(np.sort(np.concatenate([t for f, t in out])), np.arange(n)):
        raise ValueError("Not a partition")
    return out


def base(x, y, q, seed):
    cats = x.select_dtypes(exclude="number").columns.tolist()
    numeric = x.select_dtypes(include="number").columns.tolist()
    prep = ColumnTransformer(
        [
            (
                "n",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric,
            ),
            ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ]
    )
    train = prep.fit_transform(x)
    test = prep.transform(q)
    models = [
        LogisticRegression(max_iter=1000),
        RandomForestClassifier(
            n_estimators=64, n_jobs=1, random_state=seed, min_samples_leaf=2
        ),
        ExtraTreesClassifier(
            n_estimators=64, n_jobs=1, random_state=seed, min_samples_leaf=2
        ),
        HistGradientBoostingClassifier(
            max_iter=64, max_leaf_nodes=15, early_stopping=False, random_state=seed
        ),
    ]
    return np.column_stack([m.fit(train, y).predict_proba(test)[:, 1] for m in models])


def ranks(ref, x):
    if not np.isfinite(ref).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite predictions")
    n = len(ref)
    if n == 0 or ref.shape[1] != x.shape[1]:
        raise ValueError("Invalid reference")
    result = []
    for v, z in zip(ref.T, x.T, strict=True):
        s = np.sort(v)
        q = (s.searchsorted(z) + s.searchsorted(z, side="right")) / (2 * n)
        result.append(logit(q.clip(0.5 / n, 1 - 0.5 / n)))
    return np.column_stack(result)


def stack(oof, y, q, seed):
    z = ranks(oof, oof)
    test = ranks(oof, q)
    avg = z.mean(axis=1)
    keep = np.flatnonzero(avg > np.quantile(avg, 0.6))
    random = np.random.default_rng(seed).choice(len(y), len(keep), replace=False)
    checks = {}
    outputs = {"mean": expit(test.mean(axis=1))}
    for key, idx in [("all", np.arange(len(y))), ("focus", keep), ("random", random)]:
        fail = len(np.unique(y[idx])) < 2
        checks[key] = dict(
            selected=len(idx), positives=int(y[idx].sum()), fallback=fail
        )
        if fail:
            if key == "all":
                raise ValueError("Outer fit needs two classes")
            outputs[key] = outputs["all"].copy()
        else:
            outputs[key] = (
                LogisticRegression(C=0.005, max_iter=1000)
                .fit(z[idx], y[idx])
                .predict_proba(test)[:, 1]
            )
    return outputs, checks


def predict(x, y, q, seed):
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    bank = np.full((len(y), 4), np.nan)
    for fit, dev in cv.split(x, y):
        bank[dev] = base(x.iloc[fit], y[fit], x.iloc[dev], seed)
    return stack(bank, y, base(x, y, q, seed), seed)


def trial(x, y, fit, test, seed):
    labels, counts = np.unique(y[fit], return_counts=True)
    label = labels[counts.argmin()]
    predictions, checks = predict(
        x.iloc[fit], (y[fit] == label).astype(int), x.iloc[test], seed
    )
    truth = (y[test] == label).astype(int)
    scores = {}
    for k, p in predictions.items():
        scores[k] = dict(
            auc=float(roc_auc_score(truth, p)),
            ap=float(average_precision_score(truth, p)),
            log_loss=float(log_loss(truth, p)),
            sha256=sha256(p.astype("<f8").tobytes()).hexdigest(),
        )
    return dict(
        seed=seed, n=len(test), positive=str(label), checks=checks, scores=scores
    )


def summary(rows):
    if [(r["seed"], r["fold"]) for r in rows] != [
        (s, i) for s in SEEDS for i in range(10)
    ]:
        raise ValueError("Incomplete study")

    def aggregate(records):
        return {
            k: {
                m: float(np.mean([r["scores"][k][m] for r in records]))
                for m in ["auc", "ap", "log_loss"]
            }
            for k in ("all", "random", "mean", "focus")
        }

    by_seed = [aggregate([r for r in rows if r["seed"] == s]) for s in SEEDS]
    checks = [r["checks"] for r in rows]
    return dict(
        mean=aggregate(rows),
        by_seed=by_seed,
        row_retention=sum(r["focus"]["selected"] for r in checks)
        / sum(r["all"]["selected"] for r in checks),
        rare_retention=sum(r["focus"]["positives"] for r in checks)
        / sum(r["all"]["positives"] for r in checks),
        passed=all(
            a["focus"]["auc"] > max(a["all"]["auc"], a["random"]["auc"])
            for a in by_seed
        ),
        failed_fits=sum(c["fallback"] for r in checks for c in r.values()),
    )


def replay(root):
    all_runs = []
    t = time.monotonic()
    cpu = time.process_time()
    for spec in json.loads((HERE / "sources.json").read_bytes()):
        x, y, folds = read(spec, root)
        runs = []
        for seed in SEEDS:
            for fold, (fit, test) in enumerate(folds):
                if time.process_time() - cpu > 1750:
                    raise TimeoutError("Study budget reached")
                runs.append(dict(fold=fold, **trial(x, y, fit, test, seed)))
        print(spec["name"], len(runs), flush=True)
        all_runs.append(
            dict(task=spec["task"], rows=len(y), summary=summary(runs), runs=runs)
        )
    passed = sum(r["summary"]["passed"] for r in all_runs)
    means = [r["summary"]["mean"] for r in all_runs]
    return dict(
        design=sha(HERE / "PROTOCOL.md"),
        inputs=sha(HERE / "sources.json"),
        code=sha(__file__),
        versions=source()["versions"],
        cpu_s=time.process_time() - cpu,
        elapsed_s=time.monotonic() - t,
        base_fits=16 * sum(len(a["runs"]) for a in all_runs),
        stack_fits=sum(
            len(a["runs"]) * 3 - a["summary"]["failed_fits"] for a in all_runs
        ),
        paired_successes=passed,
        replicate=passed >= 3
        and all(m["focus"]["auc"] >= m["all"]["auc"] - 0.002 for m in means),
        tasks=all_runs,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(save(args.output, replay(args.inputs)))
