"""Replay every OOF matrix, compare all primary hashes and diagnose probability drift."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from ml_system.auto import prevalence
from . import study as s


def paired(x, labels, fit, test, record):
    seed = record["seed"]
    values, counts = np.unique(labels[fit], return_counts=True)
    label = values[np.argmin(counts)]
    y = (labels[fit] == label).astype(int)
    a = x.iloc[fit]
    oof = np.full((len(y), 4), np.nan)
    for i, j in StratifiedKFold(3, shuffle=True, random_state=seed).split(a, y):
        oof[j] = s.base(a.iloc[i], y[i], a.iloc[j], seed)
    full = s.base(a, y, x.iloc[test], seed)
    z, q = s.ranks(oof, oof), s.ranks(oof, full)
    avg = z.mean(axis=1)
    keep = np.where(avg > np.quantile(avg, 0.6))[0]
    random = np.random.default_rng(seed).choice(len(y), len(keep), replace=False)
    results = {}
    for name, ids in [
        ("all", np.arange(len(y))),
        ("focus", keep),
        ("random", random),
        ("mean", None),
    ]:
        if ids is None:
            prob = expit(q.mean(axis=1))
        else:
            if len(np.unique(y[ids])) < 2:
                ids = np.arange(len(y))
            model = LogisticRegression(C=0.005, max_iter=1000).fit(z[ids], y[ids])
            prob = model.predict_proba(q)[:, 1]
        if (
            s.sha256(prob.astype("<f8").tobytes()).hexdigest()
            != record["scores"][name]["sha256"]
        ):
            raise ValueError("Primary prediction replay failed")
        if name in ("all", "focus"):
            shift = prevalence.intercept(model.decision_function(z), y)
            adjusted = expit(model.decision_function(q) + shift)
            truth = (labels[test] == label).astype(int)
            results[name] = dict(
                before=log_loss(truth, prob),
                after=log_loss(truth, adjusted),
                offset=shift,
                base_rate=float(truth.mean()),
                predicted=float(prob.mean()),
                adjusted=float(adjusted.mean()),
                auc_change=roc_auc_score(truth, adjusted) - roc_auc_score(truth, prob),
            )
    return results


def run(root):
    t = time.monotonic()
    cpu = time.process_time()
    primary = json.loads((s.HERE / "results.json").read_bytes())
    if primary["code"] != s.sha(s.__file__) or primary["inputs"] != s.sha(
        s.HERE / "sources.json"
    ):
        raise ValueError("Primary study changed")
    summary = []
    for spec, prior in zip(
        json.loads((s.HERE / "sources.json").read_bytes()),
        primary["tasks"],
        strict=True,
    ):
        if (
            spec["task"] != prior["task"]
            or s.summary(prior["runs"]) != prior["summary"]
        ):
            raise ValueError("Unverified task")
        x, y, splits = s.read(spec, root)
        data = []
        for r in prior["runs"]:
            if time.process_time() - cpu > 850:
                raise TimeoutError("Diagnostic budget reached")
            data.append(paired(x, y, *splits[r["fold"]], r))
        means = {
            k: {
                field: float(np.mean([r[k][field] for r in data]))
                for field in data[0][k]
            }
            for k in ("all", "focus")
        }
        summary.append(
            dict(
                task=spec["task"],
                mean=means,
                hashes=len(data) * 4,
                max_auc_change=max(
                    abs(v["auc_change"]) for r in data for v in r.values()
                ),
            )
        )
        print(spec["name"], flush=True)
    return dict(
        primary=s.sha(s.HERE / "results.json"),
        design=s.sha(s.HERE / "DIAGNOSIS.md"),
        code=s.sha(__file__),
        helper=s.sha(prevalence.__file__),
        cpu_s=time.process_time() - cpu,
        elapsed_s=time.monotonic() - t,
        tasks=summary,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(s.save(args.output, run(args.inputs)))
