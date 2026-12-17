"""Two local, constructed recovery tests. Run develop before confirm. See README."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_system.auto.split_audit import FIELDS
from ml_system.studio.review import snapshot

DATA = {
    "voice": (
        "2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df",
        "parkinsons_updrs.data",
        "grouped",
    ),
    "bike": (
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        "day.csv",
        "forward",
    ),
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    return digest(path)


def load(task):
    archive = Path(task + ".zip")
    expected, member, _ = DATA[task]
    if digest(archive) != expected:
        raise ValueError("Check the UCI archive version")
    with zipfile.ZipFile(archive) as z, z.open(member) as f:
        d = pd.read_csv(f)
    if task == "voice":
        groups = d["subject#"].to_numpy()
        order = sorted(
            set(groups),
            key=lambda i: hashlib.sha256(f"independent70-{i}".encode()).digest(),
        )
        held = np.isin(groups, order[:10])
        x = d.iloc[:, 6:].to_numpy()
        assert x.shape == (5875, 16) and len(order) == 42
        return (
            x,
            d["total_UPDRS"].to_numpy(),
            groups,
            np.flatnonzero(~held),
            np.flatnonzero(held),
        )
    assert (
        len(d) == 731
        and pd.to_datetime(d.dteday).diff().dropna().eq(pd.Timedelta(days=1)).all()
    )
    y = d.cnt.to_numpy()
    x = d[["yr", "holiday", "workingday"]].copy()
    for col, period in (("mnth", 12), ("weekday", 7)):
        x[col + "_sin"] = np.sin(d[col] * 2 * np.pi / period)
        x[col + "_cos"] = np.cos(d[col] * 2 * np.pi / period)
    for lag in (1, 7, 14, 28):
        x[f"lag{lag}"] = d.cnt.shift(lag)
    x["week"] = d.cnt.shift(1).rolling(7).mean()
    return (
        x.to_numpy(),
        y,
        np.arange(len(y)),
        np.arange(28, len(y) - 120),
        np.arange(len(y) - 120, len(y)),
    )


def folds(task, fit, groups, repair):
    if task == "voice":
        splitter = GroupKFold(4) if repair else KFold(4, shuffle=True, random_state=70)
        for i, j in splitter.split(fit, groups=groups[fit] if repair else None):
            yield fit[i], fit[j]
    else:
        for j in np.split(fit[-210:], 3):
            yield (fit[fit < j.min()] if repair else np.setdiff1d(fit, j)), j


def predict(task, x, y, i, j):
    models = {
        "trees": ExtraTreesRegressor(
            n_estimators=48, min_samples_leaf=2, random_state=70, n_jobs=1
        ),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100)),
    }
    if task == "voice":
        models["median"] = DummyRegressor(strategy="median")
    result = {
        name: model.fit(x[i], y[i]).predict(x[j]) for name, model in models.items()
    }
    if task == "bike":
        result["lag7"] = y[j - 7]
    return result


def errors(frame):
    return frame.groupby("group", sort=True).mean()


def loss(task, x, y, g, i, j):
    return pd.DataFrame(
        dict(
            group=g[j],
            **{m: np.abs(p - y[j]) for m, p in predict(task, x, y, i, j).items()},
        )
    )


def develop(task, folder):
    x, y, g, fit, hold = load(task)
    root = folder / task
    workspace = root / "work"
    workspace.mkdir(parents=True)
    records = []
    previous = []
    variants = {}
    for repair, split in enumerate(("legacy", "repaired")):
        path = root / (split + ".csv")
        frames = []
        metric = "group_mae" if task == "voice" else "mae"
        n = 0
        with path.open("x", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(FIELDS)
            for k, (i, j) in enumerate(folds(task, fit, g, repair)):
                assert not np.intersect1d(hold, np.r_[i, j]).size
                for role, idx in (("fit", i), ("dev", j)):
                    for u in idx:
                        stamp = (
                            (g[u], "", "")
                            if task == "voice"
                            else ("", 2 * u, 2 * u + 1)
                        )
                        out.writerow([task, split, 70, k, role, u, *stamp])
                n += len(i) + len(j)
                frame = loss(task, x, y, g, i, j)
                frames.append(frame)
                for method, value in errors(frame).mean().items():
                    records.append(
                        dict(
                            data_id=task,
                            split_id=split,
                            method=method,
                            metric=metric,
                            evaluator="native70",
                            panel="dev",
                            direction="min",
                            status="complete",
                            seed=70,
                            fold=k,
                            score=value,
                        )
                    )
        # The task's pooled metric, not a mean over folds.
        scores = errors(pd.concat(frames)).mean().to_dict()
        variants[split] = dict(scores=scores, pick=min(scores, key=scores.get))
        (workspace / "trials.json").write_text(json.dumps(records))
        dst = root / (split + ".json")
        cmd = [
            sys.executable,
            "-m",
            "rigorml",
            "auto",
            "continue",
            str(workspace),
            "--goal",
            "Reduce error on new units",
            "--metric",
            metric,
            "--control",
            "trees",
            "--split-id",
            split,
            "--assignments",
            str(path),
            "--assignment-count",
            str(n),
            "--boundary",
            DATA[task][2],
            "--save",
            str(dst),
            *previous,
        ]
        report = json.loads(subprocess.check_output(cmd))
        previous = ["--previous", str(dst), "--expect", report["receipt"]]
        view = snapshot((dst, report["receipt"], False))
        audit = report["split_audit"]
        assert bool(audit["violations"]) == bool(1 - repair)
        assert bool(view["pairs"]) == bool(repair)
        assert bool(view["boundary"]["violations"]) != bool(repair)
        variants[split].update(receipt=report["receipt"], counts=audit["counts"], n=n)
    return variants


def confirm(task, variants):
    x, y, g, i, j = load(task)
    e = errors(loss(task, x, y, g, i, j))
    pick = variants["repaired"]["pick"]
    base = variants["legacy"]["pick"]
    # Fixed adjacent blocks, including the final short block.
    ids = np.arange(len(e)) if task == "voice" else np.arange(len(e)) // 7
    rng = np.random.default_rng(70)
    weights = rng.multinomial(
        len(set(ids)), np.repeat(1 / len(set(ids)), len(set(ids))), size=5000
    )
    comparisons = {}
    for method in dict.fromkeys([base, "trees"]):
        gain = e[method] - e[pick]
        boot = (weights @ gain.groupby(ids).sum().to_numpy()) / (
            weights @ gain.groupby(ids).size().to_numpy()
        )
        comparisons[method] = dict(
            mean_gain=gain.mean(),
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            better=int((gain > 0).sum()),
            worse=int((gain < 0).sum()),
        )
    return dict(
        rows=len(j),
        units=len(e),
        blocks=len(set(ids)),
        scores=e.mean().to_dict(),
        chosen=pick,
        versus=comparisons,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--confirm", metavar="SHA256")
    a = parser.parse_args()
    choice = a.folder / "choice.json"
    if not a.confirm:
        a.folder.mkdir()
        result = {key: develop(key, a.folder) for key in DATA}
        print(save(choice, dict(code=digest(Path(__file__)), tasks=result)))
    else:
        if digest(choice) != a.confirm:
            raise ValueError("Different choice file")
        frozen = json.loads(choice.read_text())
        if frozen["code"] != digest(Path(__file__)):
            raise ValueError("Different study code")
        for task, parts in frozen["tasks"].items():
            for split, metadata in parts.items():
                if digest(a.folder / task / (split + ".json")) != metadata["receipt"]:
                    raise ValueError("Different review")
        result = {key: confirm(key, value) for key, value in frozen["tasks"].items()}
        print(save(a.folder / "held.json", result))


if __name__ == "__main__":
    main()
