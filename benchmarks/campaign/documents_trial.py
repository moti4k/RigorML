"""C82. Fit on grouped public training pages, then replay pixel predictions in isolated processes."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
import torch

from .documents_prepare import HERE, TASK
from ml_system import document_regression as model, workflow
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

MODULE = "benchmarks.campaign.documents_trial"
SPEC = HERE/"tasks/documents-study-c82.json"


def template(x):
    return sha256(np.rint(x*255).astype("uint8")).hexdigest()


def split(groups, seed):
    indices = np.arange(len(groups))
    train, held = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
                       .split(indices, groups=groups))
    if not set(groups[train]).isdisjoint(groups[held]):
        raise ValueError("Repeated target page crossed the development split")
    return train, held


def nearest(pages, groups, fit, held):
    """Diagnostic only. Search input intensity patterns on the training partition."""
    sketches = []
    for page in pages:
        v = page[0, ::3, ::3].ravel()
        v = v - v.mean()
        sketches.append(v/max(np.linalg.norm(v), 1e-10))
    errors, total, matches = 0., 0, 0
    for i in held:
        candidates = [j for j in fit if pages[i].shape == pages[j].shape]
        j = max(candidates, key=lambda idx: float(sketches[idx] @ sketches[i]))
        matches += int(groups[j] == groups[i])
        errors += float(np.sum((pages[j][2]-pages[i][2])**2, dtype=np.float64))
        total += pages[i][2].size
    return dict(pages=len(held), same_template=matches, rmse=(errors/total)**.5)


def fit(root, spec):
    public = root/"data/public"
    pages = []
    for f in sorted((public/"train").glob("*.png")):
        x = model.inputs(model.values(f))
        y = model.values(public/"train_cleaned"/f.name)
        pages.append(np.vstack([x, y[None]]))
    groups = np.array([template(p[2]) for p in pages])
    budget = FitBudget(root/"fits", spec["max_fits"])
    decisions = {}

    def trained(name, phase, rows, seed):
        def produce(path):
            net = model.train([pages[i] for i in rows], seed, name == "context", spec["steps"])
            model.save(net, path)
            restored = model.load(path, name == "context")
            sample = pages[rows[0]][:2, :64, :64]
            if not np.array_equal(model.predict(net, sample), model.predict(restored, sample)):
                raise ValueError("Model serialization changed the native output")
        artifact = budget.attempt(phase=phase, recipe=name, fold=seed, suffix=".npz", produce=produce)
        if artifact is None:
            raise RuntimeError("Inspect recorded model failure")
        return artifact

    for seed in spec["seeds"]:
        train, held = split(groups, seed)
        a, b = next(ShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(groups))
        diagnostic = dict(row=nearest(pages, groups, a, b), group=nearest(pages, groups, train, held))
        validation = {}
        for name in spec["selection"]:
            if name != "local":
                path = trained(name, "development", train, seed)
                net = model.load(path, name == "context")
            errors, total = 0., 0
            for i in held:
                x, y = pages[i][:2], pages[i][2]
                p = model.local_control(x) if name == "local" else model.predict(net, x)
                errors += float(np.sum((p-y)**2, dtype=np.float64))
                total += y.size
            validation[name] = (errors/total)**.5
            print("development", seed, name, validation[name], flush=True)
        winner = min(validation, key=validation.get)
        decisions[str(seed)] = dict(training=len(train), held=len(held), groups=len(set(groups[held])),
                                    diagnostics=diagnostic, rmse=validation, selected=winner)
    pin(root/"selection.json", decisions)
    final = {}
    for seed, row in decisions.items():
        name = row["selected"]
        final[seed] = (trained(name, "refit", list(range(len(pages))), int(seed)).name
                       if name != "local" else None)
        print("refit", seed, name, flush=True)
    pin(root/"fit.json", dict(models=final, selection=sha(root/"selection.json"), fits=files_at(root/"fits"),
                              training_pages=len(groups), unique_templates=len(set(groups)), budget=budget.summary()))


def predict(root, check):
    decisions, fitted = read(root/"selection.json"), read(root/"fit.json")
    if files_at(root/"fits") != fitted["fits"] or fitted["selection"] != sha(root/"selection.json"):
        raise ValueError("Changed fit")
    pages = [model.inputs(model.values(f)) for f in sorted((root/"data/public/test").glob("*.png"))]
    dest = root/"export"
    dest.mkdir(exist_ok=True)
    for key in ["local", *decisions]:
        name = "local" if key == "local" else decisions[key]["selected"]
        if name == "local":
            values = [model.local_control(p) for p in pages]
        else:
            net = model.load(root/"fits"/fitted["models"][key], name == "context")
            values = [model.predict(net, p) for p in pages]
        vector = np.concatenate([p.ravel() for p in values])
        file = dest/(key+".npy")
        if not check and not file.exists():
            np.save(file, vector, allow_pickle=False)
        if not np.array_equal(vector, np.load(file, allow_pickle=False)):
            raise ValueError("Reloaded predictions differ")


def design(root):
    if read(root/"prepared.json")["files"] != files_at(root/"data"):
        raise ValueError("Changed benchmark inputs")
    return dict(implementation={Path(f).name: sha(Path(f)) for f in [__file__, model.__file__]},
                prepared=sha(root/"prepared.json"), protocol=sha(SPEC), task=sha(TASK),
                versions={k: version(k) for k in ("torch", "Pillow", "numpy", "scipy", "scikit-learn")})


def snapshot(root):
    fitted = read(root/"fit.json")
    if (files_at(root/"fits") != fitted["fits"] or fitted["selection"] != sha(root/"selection.json")
            or read(root/"registration.json") != design(root)):
        raise ValueError("Changed trial")
    return dict(design=design(root), training=fitted, decisions=read(root/"selection.json"),
                predictions=files_at(root/"export"))


def run(root):
    if sys.platform != "darwin":
        raise RuntimeError("Replay requires the macOS sandbox")
    pin(root/"registration.json", design(root))
    public = root/"data/public"
    hidden = [root/"data/private", root/"data/raw", root/"prepared.json", root/"board.csv",
              root/"grades.json", public/"sampleSubmission.csv", HERE/"reports", HERE.parents[1]/"experiments"]
    for phase in ("fit", "export", "check"):
        exclude = [public/"test", root/"export"] if phase == "fit" else [public/"train", public/"train_cleaned"]
        prefix = workflow.sandbox_command(hidden + exclude)
        probes = [root/"data/private/answers.csv", root/"data/raw/train.zip", root/"board.csv",
                  public/"sampleSubmission.csv", *[next(p.glob("*.png")) for p in exclude if p.parent == public]]
        workflow.command(["-c", workflow.ISOLATION_PROBE, *probes], prefix=prefix)
        workflow.command(["-m", MODULE, phase, root], prefix=prefix)
    pin(root/"frozen.json", snapshot(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "fit", "export", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    spec = read(SPEC)
    torch.set_num_threads(spec["threads"])
    torch.use_deterministic_algorithms(True)
    if args.action == "run":
        run(args.root.resolve())
    elif args.action == "fit":
        fit(args.root, spec)
    else:
        predict(args.root, args.action == "check")
