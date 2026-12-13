"""Matched Challenge panel. Copy this driver alone into the archived revision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from ml_system import challenge as ch
from ml_system.fit_budget import sha
from ml_system.recipes import compatible
from ml_system.sealed import read
from ml_system.task import feature_frame

REVISION = "9b49efdfa95c30c31667510c1735af84414a0149"
ENGINE = "60cf1ab7fc3bb992a9d80d69d3651a7ed3685817432df1e6aabed56c9bf8e07a"
MANIFEST = "ca64bd1cb646940724cb35c0f9b1582c973738de2c6f136d2db986e6a65365d2"
HERE = Path(__file__).resolve().parents[2]
ROOT = HERE / "run"
SEEDS = [42, 112, 1121]
BUDGET = dict(folds=3, max_fits=16, min_units=8, time_block=7, margin=0.)
TABLE = ["linear_onehot", "extra_trees_ordinal", "hist_ordinal", "hist_frequency"]
TEXT = ["text_word_only", "text_word", "text_char_stable", "text_word_char"]

ENTRY = """from ml_system.recipes import BANK, build
from ml_system.task import Task


def fit(x, y, *, metric, seed):
    task = Task(**{task!r})
    recipe = next(r for r in BANK if r.name == {recipe!r})
    return build(task, recipe, seed).fit(x, y)
"""


def freeze(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Changed registration at {path}")
    else:
        ch.seal(path, payload)


def design(data):
    files = sorted((HERE / "ml_system").rglob("*.py"))
    listing = "".join(f"{p.relative_to(HERE)} {sha(p)}\n" for p in files)
    if sha256(listing.encode()).hexdigest() != ENGINE or Path(ch.__file__).resolve().parent != HERE / "ml_system":
        raise ValueError(f"Run from the unchanged archive of {REVISION}")
    cases = read(ch.verify(data / "manifest.json", MANIFEST))
    jobs = {}
    for case in cases:
        ch.verify(data / case["csv"], case["csv_sha256"])
        task = {k: case[k] for k in ("name", "target", "metric", "group", "time", "text")}
        task.update(split="time" if task["time"] else "group" if task["group"] else "iid", gap=0)
        for seed in SEEDS:
            cfg = dict(task=task, seed=seed, brief=case["brief"], **BUDGET)
            jobs[f'{task["name"]}-{seed}'] = dict(cfg=cfg, csv=case["csv"], sha256=case["csv_sha256"],
                                                  menu=TEXT if task["text"] else TABLE)
    return dict(revision=REVISION, engine_sha256=ENGINE, manifest_sha256=MANIFEST,
                driver_sha256=sha(Path(__file__)), jobs=jobs)


def train(folder, item, data):
    cfg = item["cfg"]
    path = folder / "challenge"
    csv = ch.verify(data / item["csv"], item["sha256"])
    entry = folder / "control.py"
    source = ENTRY.format(task=cfg["task"], recipe=item["menu"][0])
    if not entry.exists():
        entry.write_text(source)
    if entry.read_text() != source:
        raise ValueError("Changed original script")
    if not path.exists():
        blocked = [p for p in data.iterdir() if p != csv and p.is_file()]
        ch.start(path, csv, cfg, entry, "Registered linear control", mode="strict", hide=blocked)
    with ch.lock(path):
        run = ch.Run(path)
        if run.run["isolation"] != "linux" or run.result(ch.CONTROL)["script"] != sha(entry):
            raise ValueError("Unexpected control or isolation")
        options = {r.name: r for r in compatible(run.task, feature_frame(run.data("dev"), run.task),
                                                 include_paired=True)}
        recipes = [key for key in item["menu"][1:] if key in options]
        freeze(folder / "recipes.json", recipes)
        for key in recipes:
            if key not in run.entries():
                run.fit(key, "independent", options[key].hypothesis, recipe=key)
        if set(run.entries()) != {ch.CONTROL, *recipes}:
            raise ValueError("Recipe set changed")
        run.nominate()
        scores = {k: run.result(k)["scores"]["pooled"] for k in run.entries()}
        direction = -1 if run.task.higher else 1
        best = min(scores, key=lambda k: (direction * scores[k], k != ch.CONTROL, k))
        # Commit the separate single-model rule before Challenge can read confirmation labels.
        freeze(folder / "single.json", dict(arm=best, model=run.result(best)["model"], pooled=scores))
        run.decide()
        freeze(folder / "lock.json", fingerprints(folder))


def fingerprints(folder):
    files = ["single.json", "recipes.json", "challenge/decision.json", "challenge/held/rows.json",
             "challenge/folds.json", "challenge/run.json"]
    return {f: sha(folder / f) for f in files}


def rescore(metric, y, pred, labels):
    """Independent arithmetic on original CSV labels. Does not call the Challenge scorer."""
    if metric == "rmse":
        return float(np.sqrt(np.mean(np.square(y - pred))))
    if metric == "accuracy":
        return float(np.mean(y == labels[pred.argmax(axis=1)]))
    if metric != "log_loss":
        raise ValueError("Unexpected metric")
    column = {label: i for i, label in enumerate(labels)}
    probs = pred[np.arange(len(y)), [column[v] for v in y]]
    eps = np.finfo(pred.dtype).eps
    return float(-np.log(np.clip(probs, eps, 1 - eps)).mean())


def audit(folder, item, data):
    frozen = read(ROOT / "frozen.json")
    lock = ch.verify(folder / "lock.json", frozen["panels"][folder.name])
    if read(lock) != fingerprints(folder):
        raise ValueError("Changed decisions or partition")
    path = folder / "challenge"
    with ch.lock(path):
        run = ch.Run(path)
        single = read(folder / "single.json")
        best = single["arm"]
        if run.result(best)["model"] != single["model"]:
            raise ValueError("Changed development winner")
        report = run.audit()
        selected = report["selected"]
        with np.load(path / "audit.npz", allow_pickle=False) as archive:
            control, decision = archive["control"], archive["candidate"]
        if best == ch.CONTROL:
            alternate = control
        elif best == selected:
            alternate = decision
        else:
            alternate = run.worker(best, run.data("audit"))
        rows = read(path / "held/rows.json")["audit"]
        raw = pd.read_csv(ch.verify(data / item["csv"], item["sha256"])).iloc[rows]
        y = raw[run.task.target].to_numpy()
        np.testing.assert_array_equal(y, run.data("audit")[run.task.target].to_numpy())
        outputs = dict(control=control, selected_score=decision, best_dev_score=alternate)
        scores = {k: rescore(run.task.metric, y, v, run.labels) for k, v in outputs.items()}
        for k in ("control", "selected_score"):
            np.testing.assert_allclose(scores[k], report[k], rtol=1e-12, atol=1e-12)
        hashes = {k: sha256(v.astype("<f8").tobytes()).hexdigest() for k, v in outputs.items()}
        choice = run.choice()
        row = dict(name=run.task.name, seed=run.cfg["seed"], split=run.task.split, metric=run.task.metric,
                   csv_sha256=item["sha256"], rows=run.run["rows"], rows_sha256=sha(path / "held/rows.json"),
                   folds_sha256=sha(path / "folds.json"), control_recipe=item["menu"][0],
                   fits=sum(run.result(k)["fit_charge"] for k in run.entries()), pooled=single["pooled"],
                   finalist=choice["finalist"], reason=choice["reason"], selected=selected, best_dev=best,
                   prediction_sha256=hashes, **scores)
        freeze(folder / "metrics.json", row)


def launch(key, phase, data):
    # The outer namespace hides sibling seeds and other projects in /tmp. Inside it,
    # Challenge runs its own strict worker probes and masks this run and all CSVs.
    folder = ROOT / key
    folder.mkdir(mode=0o700, exist_ok=True)
    prefix = ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
              "--ro-bind", HERE, HERE, "--tmpfs", ROOT, "--bind", folder, folder, "--ro-bind", data, data,
              "--chdir", HERE, "--unshare-net", "--die-with-parent"]
    if phase == "audit":
        prefix += ["--ro-bind", ROOT / "frozen.json", ROOT / "frozen.json"]
    env = dict(os.environ, TMPDIR=str(folder), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([*prefix, "--", sys.executable, "-m", "benchmarks.system.lab_legacy",
                    data, phase, "--panel", key], check=True, env=env)
    print(phase, key, "complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("phase", choices=["train", "audit"])
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--panel", help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = args.data.resolve()
    plan = design(data)
    jobs = plan["jobs"]
    if args.panel:
        fn = train if args.phase == "train" else audit
        return fn(ROOT / args.panel, jobs[args.panel], data)
    ROOT.mkdir(mode=0o700, exist_ok=True)
    freeze(ROOT / "design.json", plan)

    def verify_panel():
        locks = {k: sha(ROOT / k / "lock.json") for k in jobs}
        freeze(ROOT / "frozen.json", dict(design=sha(ROOT / "design.json"), panels=locks))

    if args.phase == "audit":
        ch.verify(ROOT / "design.json", read(ROOT / "frozen.json")["design"])
        verify_panel()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda key: launch(key, args.phase, data), jobs))
    verify_panel()
    if args.phase == "audit":
        versions = {k: version(k) for k in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "pyarrow")}
        report = {k: v for k, v in plan.items() if k != "jobs"}
        report.update(study="Matched Challenge panel", python=platform.python_version(), packages=versions,
                      isolation="linux", seeds=SEEDS, gap=0, **BUDGET, table=TABLE, text=TEXT,
                      independent_rescore=True, panels={k: read(ROOT / k / "metrics.json") for k in jobs})
        freeze(ROOT / "lab-legacy.json", report)


if __name__ == "__main__":
    main()
