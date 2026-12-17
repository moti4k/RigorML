"""Evaluate the value of retaining a rejected program's development predictions."""

import argparse
import inspect
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ml_system.auto import seal
from ml_system.auto.paired_oof import clears_threshold
from ..archive30 import evaluate
from ..roles.runner import run

HERE = Path(__file__).parent
PROGRAMS = ("plain", "minimal", "analogy")
FOLLOW = {
    "FaceAll",
    "Lightning7",
    "InsectEPGSmallTrain",
    "PigArtPressure",
    "EOGVerticalSignal",
    "SemgHandSubjectCh2",
}
SEED = 7201


def sources():
    files = [HERE / name for name in ("study.py", "hashes.txt", "PROTOCOL.md")]
    files += [HERE.parent / "roles/runner.py", Path(evaluate.__file__)]
    scripts = evaluate.recipes()
    return (
        {f.name: seal.sha(f) for f in files}
        | {k: hashlib.sha256(scripts[k].encode()).hexdigest() for k in PROGRAMS}
        | {
            "threshold": hashlib.sha256(
                inspect.getsource(clears_threshold).encode()
            ).hexdigest()
        }
    )


def archives():
    records = dict(
        line.split() for line in (HERE / "hashes.txt").read_text().splitlines()
    )
    if len(records) != 22 or not FOLLOW <= records.keys():
        raise ValueError("Check population")
    return records


def matrix(folder, name, side):
    path = folder / (name + ".zip")
    if seal.sha(path) != archives()[name]:
        raise ValueError("Archive changed")
    with ZipFile(path) as z:
        a = np.loadtxt(z.open(f"{name}_{side}.txt"))
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite data")
    return a[:, 1:], a[:, 0]


def fit(x, y, q):
    scripts = evaluate.recipes()
    rows = {}
    for key in PROGRAMS:
        out = run("classification", (x, y, q), scripts[key])
        if "failure" not in out:
            pred = np.asarray(out["prediction"])
            if pred.shape != (len(q),) or not np.isin(pred, y).all():
                out.pop("prediction")
                out["failure"] = "invalid labels"
        rows[key] = out
    return rows


def majority(bank, anchor):
    a, b = [bank[k] for k in PROGRAMS if k != anchor]
    return np.where(a == b, a, bank[anchor])


def counts(truth, before, after):
    right = before == truth
    changed = after != before
    b = int((changed & (after == truth)).sum())
    w = int((changed & right).sum())
    return dict(
        better=b,
        worse=w,
        both_wrong=int(changed.sum()) - b - w,
        switch=clears_threshold(b, w),
    )


def decide(truth, bank):
    incumbent = max(PROGRAMS[:2], key=lambda k: int((truth == bank[k]).sum()))
    proposal = counts(truth, bank[incumbent], bank["analogy"])
    winner = "analogy" if proposal["switch"] else incumbent
    combined = counts(truth, bank[winner], majority(bank, winner))
    return dict(
        incumbent=incumbent, winner=winner, proposal=proposal, combined=combined
    )


def develop(folder):
    result = {"source": sources(), "tasks": {}, "excluded": []}
    for name in archives():
        x, y = matrix(folder, name, "TRAIN")
        if x.shape[1] < 12 or min(np.unique(y, return_counts=True)[1]) < 3:
            result["excluded"].append(name)
            continue
        _, groups = np.unique(x, axis=0, return_inverse=True)
        grouped = len(np.unique(groups)) < len(y)
        cls = StratifiedGroupKFold if grouped else StratifiedKFold
        cv = cls(n_splits=3, shuffle=True, random_state=SEED)
        folds = []
        bank = {k: np.empty_like(y) for k in PROGRAMS}
        for train, dev in cv.split(x, y, **({"groups": groups} if grouped else {})):
            if np.intersect1d(groups[train], groups[dev]).size:
                raise ValueError("Duplicate training vectors crossed the split")
            rows = fit(x[train], y[train], x[dev])
            for k, row in rows.items():
                if "prediction" in row:
                    bank[k][dev] = row["prediction"]
            folds.append(dict(dev=dev.tolist(), rows=rows))
        failed = any("failure" in r for f in folds for r in f["rows"].values())
        result["tasks"][name] = dict(
            group="follow" if name in FOLLOW else "history",
            truth=y.tolist(),
            folds=folds,
            choice=None if failed else decide(y, bank),
        )
        print(name, "failed" if failed else "prepared", flush=True)
    if set(result["excluded"]) != {"ECG5000", "PigArtPressure"}:
        raise ValueError("Unexpected exclusions")
    return result


def score(y, preds, mask):
    baseline = preds["winner"]
    return dict(
        n=int(mask.sum()),
        correct={k: int(((p == y) & mask).sum()) for k, p in preds.items()},
        corrected=int(((baseline != y) & (preds["history"] == y) & mask).sum()),
        broken=int(((baseline == y) & (preds["history"] != y) & mask).sum()),
    )


def grade(folder, frozen):
    if sources() != frozen["source"]:
        raise ValueError("Changed implementation")
    out = {}
    for name, task in frozen["tasks"].items():
        x, y = matrix(folder, name, "TRAIN")
        q, t = matrix(folder, name, "TEST")
        choice = task["choice"]
        rows = fit(x, y, q)
        costs = [r for f in task["folds"] for r in f["rows"].values()] + list(
            rows.values()
        )
        failures = [r["failure"] for r in costs if "failure" in r]
        bank = {
            k: np.asarray(row["prediction"])
            for k, row in rows.items()
            if "prediction" in row
        }
        if failures:
            preds = {
                k: np.full_like(t, np.nan)
                for k in ("plain", "incumbent", "winner", "majority", "history")
            }
        else:
            winner = choice["winner"]
            maj = majority(bank, winner)
            preds = dict(
                plain=bank["plain"],
                incumbent=bank[choice["incumbent"]],
                winner=bank[winner],
                majority=maj,
                history=maj if choice["combined"]["switch"] else bank[winner],
            )
        _, keys = np.unique(np.vstack((x, q)), axis=0, return_inverse=True)
        new = ~np.isin(keys[len(x) :], keys[: len(x)])
        out[name] = dict(
            group=task["group"],
            choice=choice,
            failures=failures,
            fits=len(costs),
            cpu=sum(r["cpu_s"] for r in costs),
            elapsed=sum(r["elapsed_s"] for r in costs),
            refit_cpu={k: r["cpu_s"] for k, r in rows.items()},
            predictions={
                k: hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()
                for k, v in bank.items()
            },
            full=score(t, preds, np.ones_like(t, dtype=bool)),
            fresh=score(t, preds, new),
        )
        print(name, "graded", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("frozen", type=Path)
    p.add_argument("--expect")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if bool(a.expect) != bool(a.out):
        p.error("Supply --expect and --out together")
    if a.expect:
        frozen = seal.load(a.frozen, a.expect)
        print(seal.save(a.out, dict(receipt=a.expect, results=grade(a.data, frozen))))
    else:
        print(seal.save(a.frozen, develop(a.data)))
