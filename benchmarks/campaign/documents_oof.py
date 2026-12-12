"""C83. Repeat C82's fixed recipe outside every matching clean-page group."""
import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
import torch

from . import documents_trial as trial
from .documents_grade import contrast
from ml_system import document_regression as model, workflow
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

MODULE = "benchmarks.campaign.documents_oof"
REPORT = trial.HERE/"reports/documents-oof-c83.json"


def partition(public):
    names = np.array([p.name for p in sorted((public/"train").glob("*.png"))])
    groups = np.array([trial.template(model.values(public/"train_cleaned"/f)) for f in names])
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=83)
    folds = []
    used = set()
    for i, (fit, held) in enumerate(splitter.split(names, groups=groups)):
        test = set(groups[held])
        if test & (set(groups[fit]) | used):
            raise ValueError("Held templates reused")
        used.update(test)
        folds.append(dict(fold=i, seed=830+i, train=names[fit].tolist(), held=names[held].tolist()))
    if sorted(x for fold in folds for x in fold["held"]) != sorted(names):
        raise ValueError("Expected exactly one prediction per page")
    return folds


def worker(base, run, phase, idx):
    spec = read(trial.SPEC)
    torch.set_num_threads(spec["threads"])
    torch.use_deterministic_algorithms(True)
    fold = read(run/"split.json")["folds"][idx]

    def train(path):
        if phase != "fit":
            raise ValueError("Missing fit during replay")
        pages = []
        for f in fold["train"]:
            x = model.inputs(model.values(base/"train"/f))
            y = model.values(base/"train_cleaned"/f)
            pages.append(np.vstack([x, y[None]]))
        net = model.train(pages, fold["seed"], False, spec["steps"])
        model.save(net, path)

    budget = FitBudget(run/"fits", 5)
    path = budget.attempt(phase="development", recipe="raw", fold=idx, suffix=".npz", produce=train)
    if path is None:
        raise RuntimeError("Training failed")
    net = model.load(path, False)
    for f in fold["held"]:
        x = model.inputs(model.values(base/"train"/f))
        pair = np.stack((model.local_control(x), model.predict(net, x)))
        output = run/"export"/(f+".npy")
        if phase == "fit" and not output.exists():
            np.save(output, pair, allow_pickle=False)
        if not np.array_equal(pair, np.load(output, allow_pickle=False)):
            raise ValueError("OOF prediction mismatch")


def summarize(results):
    data = np.array(results)
    a, b, counts, groups = data.T
    def get(e):
        return float(np.sqrt(e.sum()/counts.sum()))
    return dict(pages=int(len(data)), groups=int(len(set(groups))), pixels=int(counts.sum()),
                local=get(a), raw=get(b), gain=contrast(a, b, counts, groups, 83, 2000))


def run(root):
    if sys.platform != "darwin":
        raise RuntimeError("The audit driver requires the macOS sandbox")
    base, audit = root/"data/public", root/"oof"
    (audit/"export").mkdir(exist_ok=True, parents=True)
    inputs = files_at(base/"train"), files_at(base/"train_cleaned")
    if len(inputs[0]) != 115 or inputs[0].keys() != inputs[1].keys():
        raise ValueError("Unexpected public pages")
    prepared = read(root/"prepared.json")
    for folder, files in zip(("train", "train_cleaned"), inputs, strict=True):
        if any(prepared["files"][f"public/{folder}/{file}"] != value for file, value in files.items()):
            raise ValueError("Changed inputs")
    folds = partition(base)
    code = [model.__file__, trial.__file__, __file__, trial.SPEC, trial.HERE/"documents_grade.py"]
    plan = dict(prepared=sha(root/"prepared.json"), code={Path(f).name: sha(Path(f)) for f in code}, folds=folds)
    pin(audit/"split.json", plan)
    hidden = [root/f for f in ("data/private", "data/raw", "data/public/test", "board.csv", "prepared.json",
                                "selection.json", "grades.json", "export", "fits", "oof/result.json")]
    for phase in ("fit", "check"):
        for fold in folds:
            targets = [base/"train_cleaned"/f for f in fold["held"]]
            prefix = workflow.sandbox_command([*hidden, *targets, trial.HERE/"reports", trial.HERE.parents[1]/"experiments"])
            workflow.command(["-c", workflow.ISOLATION_PROBE, root/"data/private/answers.csv", *targets], prefix=prefix)
            workflow.command(["-m", MODULE, root, "--phase", phase, "--fold", fold["fold"]], prefix=prefix)
            print(phase, fold["fold"], flush=True)
        pin(audit/"frozen.json", dict(split=sha(audit/"split.json"), fits=files_at(audit/"fits"),
                                      forecasts=files_at(audit/"export")))
    # Only the parent scores. No seeds, checkpoints or hyperparameters are chosen from these errors.
    if inputs != (files_at(base/"train"), files_at(base/"train_cleaned")) or read(audit/"split.json") != plan:
        raise ValueError("Training data or split changed")
    groups, all_rows, by_fold = {}, [], []
    for fold in folds:
        rows = []
        for f in fold["held"]:
            y = model.values(base/"train_cleaned"/f).astype(float)
            g = groups.setdefault(trial.template(y), len(groups))
            p = np.load(audit/"export"/(f+".npy"), allow_pickle=False)
            a, b = ((p-y)**2).sum(axis=(1, 2))
            rows.append([float(a), float(b), y.size, g])
        all_rows.extend(rows)
        by_fold.append(dict(seed=fold["seed"], summary=summarize(rows), errors=rows))
    total = summarize(all_rows)
    passed = all(d["summary"]["raw"] < d["summary"]["local"] for d in by_fold)
    result = dict(study="C83", code=plan["code"], seed=83, inputs=plan["prepared"], total=total,
                  freeze=sha(audit/"frozen.json"), folds=by_fold, budget=FitBudget(audit/"fits", 5).summary(),
                  passed=passed and total["gain"]["interval95"][0] > 0)
    pin(audit/"result.json", result)
    print(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", choices=("fit", "check"))
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.phase:
        worker(root/"data/public", root/"oof", args.phase, args.fold)
    else:
        run(root)
