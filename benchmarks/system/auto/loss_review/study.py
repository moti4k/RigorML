"""One further test after seeing a paired loss. Development and audit run separately."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml_system.auto import continuation, loss_study, prior_work, seal
from .. import transfer

SEEDS = (731, 732)
METRIC = "balanced_accuracy"


def version():
    return {
        p.name: seal.sha(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("PROTOCOL.md"),
            transfer.FILES,
            *(
                Path(m.__file__)
                for m in (transfer, continuation, loss_study, prior_work)
            ),
        ]
    }


def panels(folder):
    for name, frame in transfer.inputs(folder):
        if transfer.config(name, 0)["contract"]["task"] != "classification":
            continue
        x = frame.drop(columns="target").to_numpy()
        y = frame.target.to_numpy()
        groups = np.unique(x, axis=0, return_inverse=True)[1]
        for seed in SEEDS:
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            fit, test = next(cv.split(x, y, groups))
            if set(groups[fit]) & set(groups[test]) or set(y[fit]) != set(y[test]):
                raise ValueError("Invalid outer split")
            yield name, seed, x, y, groups, fit, test


def estimator(model, recipe):
    kw = dict(
        C=0.25 if recipe == "shrink" else 1.0,
        class_weight="balanced" if recipe == "weight" else None,
    )
    learner = (
        LogisticRegression(max_iter=1000, **kw) if model == "linear" else SVC(**kw)
    )
    return make_pipeline(StandardScaler(), learner)


def review(root, label, old=None, *options):
    out = root / (label + ".json")
    cmd = [
        sys.executable,
        "-m",
        "rigorml",
        "auto",
        "continue",
        str(root / "project"),
        "--goal",
        "Improve balanced accuracy",
        "--control",
        "linear",
        "--metric",
        METRIC,
        "--save",
        str(out),
    ]
    if old:
        cmd.extend(["--previous", str(old[0]), "--expect", old[1]])
    info = json.loads(subprocess.check_output([*cmd, *options]))
    return out, info["receipt"], seal.load(out, info["receipt"])


def develop(root, name, seed, x, y, g):
    project = root / "project"
    project.mkdir(mode=0o700, parents=True)
    cv = StratifiedGroupKFold(4, shuffle=True, random_state=seed + 100)
    folds = list(cv.split(x, y, g))
    logs = []
    cpu = {}

    def fit(model, recipe):
        start = time.process_time()
        pred = np.empty_like(y)
        for i, (a, b) in enumerate(folds):
            if set(g[a]) & set(g[b]) or set(y[a]) != set(y[b]):
                raise ValueError("Invalid development split")
            pred[b] = estimator(model, recipe).fit(x[a], y[a]).predict(x[b])
            if recipe == "original":
                logs.append(
                    dict(
                        status="complete",
                        panel="oof",
                        method=model,
                        evaluator="ba",
                        metric=METRIC,
                        direction="max",
                        seed=seed,
                        fold=i,
                        score=float(balanced_accuracy_score(y[b], pred[b])),
                        data_id=name,
                        split_id="group4",
                    )
                )
        cpu[model if recipe == "original" else recipe] = time.process_time() - start
        return pred

    predictions = {m: fit(m, "original") for m in ("linear", "rbf")}
    scores = {k: float(balanced_accuracy_score(y, p)) for k, p in predictions.items()}
    incumbent = max(scores, key=scores.get)
    classes, ns = np.unique(y, return_counts=True)
    small = ns * len(ns) < len(y)
    recall = recall_score(y, predictions[incumbent], labels=classes, average=None)
    gap = float(recall[~small].mean() - recall[small].mean()) if small.any() else 0.0
    seal.save(project / "runs.json", logs)
    seal.save(
        project / "diagnostic.json",
        dict(model=incumbent, gap=gap, counts=ns.tolist(), recall=recall.tolist()),
    )
    start = time.monotonic()
    initial = review(root, "initial")
    loss = bool(initial[2]["setbacks"])
    alternative = "shrink"
    if loss:
        proposal = "weight" if gap >= 0.10 else "shrink"
        note = (
            "Underrepresented classes may be underserved"
            if proposal == "weight"
            else "The current margin may overfit"
        )
        plan = review(
            root,
            "plan",
            initial,
            "--loss-study",
            "1",
            "diagnostic.json",
            note,
            proposal,
            "No improvement in aggregate development balanced accuracy",
        )
        restored = review(root, "resume", plan)
        (study,) = restored[2]["loss_studies"]
        if study["evidence"]["sha256"] != seal.sha(project / "diagnostic.json"):
            raise ValueError("Lost diagnostic")
        alternative = study["probe"]
        if alternative != proposal:
            raise ValueError("Changed experiment")
    elapsed = time.monotonic() - start
    # Fit both controls for comparison after the scheduler selected one.
    for recipe in ("shrink", "weight"):
        scores[recipe] = float(balanced_accuracy_score(y, fit(incumbent, recipe)))

    def choose(recipe):
        return recipe if scores[recipe] > scores[incumbent] else "original"

    choices = {k: choose(k) for k in ("shrink", "weight")}
    choices["history"] = choose(alternative)
    if loss:
        start = time.monotonic()
        seal.save(
            project / "followup.json",
            dict(
                candidate=alternative,
                score=scores[alternative],
                control=scores[incumbent],
            ),
        )
        conclusion = "supported" if choices["history"] != "original" else "refuted"
        final = review(
            root, "result", restored, "--loss-outcome", "1", "followup.json", conclusion
        )
        if final[2]["loss_studies"][0]["outcome"]["conclusion"] != conclusion:
            raise ValueError("Unrecorded outcome")
        elapsed += time.monotonic() - start
    return dict(
        incumbent=incumbent,
        proposal=alternative,
        choices=choices,
        loss=loss,
        gap=gap,
        development=scores,
        cpu=cpu,
        review_seconds=elapsed,
    )


def freeze(folder, root):
    root.mkdir(mode=0o700)
    tasks = {}
    for name, seed, x, y, g, a, _ in panels(folder):
        key = f"{name}-{seed}"
        task = develop(root / key, name, seed, x[a], y[a], g[a])
        tasks[key] = dict(
            task,
            name=name,
            seed=seed,
            fit=hashlib.sha256(a.astype("<i8").tobytes()).hexdigest(),
        )
        print(key, "ready", flush=True)
    return seal.save(root / "choices.json", dict(sources=version(), tasks=tasks))


def grade(folder, root, expected):
    locked = seal.load(root / "choices.json", expected)
    if locked["sources"] != version():
        raise ValueError("Source mismatch")
    rows = {}
    for name, seed, x, y, _, a, b in panels(folder):
        key = f"{name}-{seed}"
        info = locked["tasks"][key]
        if info["fit"] != hashlib.sha256(a.astype("<i8").tobytes()).hexdigest():
            raise ValueError("Split mismatch")
        start = time.process_time()
        scores = {}
        for recipe in sorted(set(info["choices"].values()) | {"original"}):
            pred = estimator(info["incumbent"], recipe).fit(x[a], y[a]).predict(x[b])
            scores[recipe] = float(balanced_accuracy_score(y[b], pred))
        rows[key] = dict(test=len(b), cpu=time.process_time() - start, scores=scores)
    return seal.save(root / "results.json", dict(receipt=expected, tasks=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--expect")
    args = p.parse_args()
    print(
        grade(args.data, args.run, args.expect)
        if args.expect
        else freeze(args.data, args.run)
    )
