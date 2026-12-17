"""Independent data preparation, fixed-panel prediction, and offline grading."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ARMS = ("plain", "core", "expanded", "web", "ranked", "read")
SEEDS = range(780, 785)
ARCHIVES = {
    "seeds": ("236", "seeds_dataset.txt"),
    "glass": ("42", "glass.data"),
    "ionosphere": ("52", "ionosphere.data"),
    "sonar": ("151", "sonar.all-data"),
}
LOCAL = {
    "iris": load_iris,
    "wine": load_wine,
    "breast": load_breast_cancer,
    "digits": load_digits,
}
TASKS = (*LOCAL, *ARCHIVES)


def read(task, archives):
    if task in LOCAL:
        return LOCAL[task](return_X_y=True)
    number, name = ARCHIVES[task]
    with ZipFile(archives / (number + ".zip")) as z:
        a = np.loadtxt(
            io.BytesIO(z.read(name)),
            dtype=str,
            delimiter=None if task == "seeds" else ",",
        )
    return (
        a[:, int(task == "glass") : -1].astype(float),
        np.unique(a[:, -1], return_inverse=True)[1],
    )


def prepare(archives, folder):
    folder.mkdir()
    (folder / "held").mkdir()
    (folder / "inputs").mkdir()
    for task in TASKS:
        x, y = read(task, archives)
        print(
            task,
            len(y),
            len(np.unique(y)),
            sha256(x.tobytes() + y.tobytes()).hexdigest(),
        )
        for seed in SEEDS:
            fit, hold = train_test_split(
                np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed
            )
            np.savez(
                folder / "inputs" / f"{task}-{seed}.npz",
                fit=x[fit],
                labels=y[fit],
                test=x[hold],
            )
            np.save(folder / "held" / f"{task}-{seed}.npy", y[hold])


def model(method, seed):
    estimators = {
        "logistic": LogisticRegression(max_iter=2000, random_state=seed),
        "radial": SVC(C=3),
        "forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        "extra": ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        "boost": HistGradientBoostingClassifier(
            max_iter=60, early_stopping=False, random_state=seed
        ),
        "lda": LinearDiscriminantAnalysis(),
        "neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
        "gaussian": GaussianNB(),
    }
    fit = estimators[method]
    return (
        fit
        if method in ("forest", "boost", "extra")
        else make_pipeline(StandardScaler(), fit)
    )


def fit_panel(panel, seed, x, y, test):
    if len(set(panel)) != 3 or len(panel) != 3:
        raise ValueError("Require three distinct recipes")
    cv = StratifiedKFold(3, shuffle=True, random_state=seed + 100)
    scores = [
        float(
            cross_val_score(
                model(k, seed),
                x,
                y,
                cv=cv,
                scoring="balanced_accuracy",
                error_score="raise",
            ).mean()
        )
        for k in panel
    ]
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    choice = panel[np.argmax(scores)]
    pred = model(choice, seed).fit(x, y).predict(test)
    return dict(method=choice, inner=scores, pred=pred.tolist())


def predict(inputs, manifest, output):
    panels = json.loads(manifest.read_bytes())
    predictions = {}
    for task in TASKS:
        start = perf_counter()
        predictions[task] = {}
        for seed in SEEDS:
            with np.load(inputs / f"{task}-{seed}.npz", allow_pickle=False) as dat:
                predictions[task][seed] = fit_panel(
                    panels[task], seed, dat["fit"], dat["labels"], dat["test"]
                )
        predictions[task]["seconds"] = perf_counter() - start
    with output.open("x") as f:
        json.dump(predictions, f, allow_nan=False)


def grade(root, decisions):
    paths = {k: root / f"{k}.json" for k in ARMS}
    pinned = json.loads((root / "frozen.json").read_bytes())
    if set(pinned) != set(paths) or any(
        sha256(path.read_bytes()).hexdigest() != pinned[k] for k, path in paths.items()
    ):
        raise ValueError("Freeze all panels before grading")
    report = {}
    for k, path in paths.items():
        data = json.loads(path.read_bytes())
        tasks = {}
        for task in TASKS:
            rows = data[task]
            panel = decisions[k][task]["panel"]
            scores = []
            choices = []
            for seed in SEEDS:
                r = rows[str(seed)]
                if r["method"] != panel[np.argmax(r["inner"])]:
                    raise ValueError("Wrong selection")
                labels = np.load(
                    root / "held" / f"{task}-{seed}.npy", allow_pickle=False
                )
                scores.append(float(balanced_accuracy_score(labels, r["pred"])))
                choices.append(r["method"])
            seconds = rows["seconds"] + decisions[k][task].get("seconds", 0)
            if seconds > 300:
                raise ValueError("Exceeded task budget")
            tasks[task] = dict(
                panel=panel,
                choices=choices,
                scores=scores,
                mean=float(np.mean(scores)),
                fit_seconds=rows["seconds"],
                total_seconds=seconds,
            )
        report[k] = dict(
            tasks=tasks, mean=float(np.mean([r["mean"] for r in tasks.values()]))
        )
    rng = np.random.default_rng(78)
    indexes = rng.integers(len(TASKS), size=(4000, len(TASKS)))
    for k in ARMS:
        delta = np.array(
            [
                report[k]["tasks"][t]["mean"] - report["plain"]["tasks"][t]["mean"]
                for t in TASKS
            ]
        )
        report[k].update(
            delta=float(delta.mean()),
            interval=np.quantile(delta[indexes].mean(axis=1), [0.025, 0.975]).tolist(),
            wins=int((delta > 1e-12).sum()),
            losses=int((delta < -1e-12).sum()),
        )
    return dict(predictions=pinned, results=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="action", required=True)
    for action, fields in [
        ("prepare", "archives root"),
        ("panels", "decisions root"),
        ("predict", "inputs manifest output"),
        ("freeze", "root"),
        ("grade", "root decisions"),
    ]:
        p = cli.add_parser(action)
        for field in fields.split():
            p.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.archives, args.root)
    elif args.action == "panels":
        d = json.loads(args.decisions.read_bytes())
        for arm in ARMS:
            with (args.root / f"{arm}.panel").open("x") as f:
                json.dump({t: d[arm][t]["panel"] for t in TASKS}, f)
    elif args.action == "predict":
        with threadpool_limits(limits=1):
            predict(args.inputs, args.manifest, args.output)
    elif args.action == "freeze":
        pins = {
            k: sha256((args.root / f"{k}.json").read_bytes()).hexdigest() for k in ARMS
        }
        with (args.root / "frozen.json").open("x") as f:
            json.dump(pins, f)
    else:
        print(
            json.dumps(
                grade(args.root, json.loads(args.decisions.read_bytes())), indent=2
            )
        )


if __name__ == "__main__":
    main()
