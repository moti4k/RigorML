"""Two-phase benchmark. Require a digest of every development decision before grading."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn

from ml_system import repair
from . import repair_first as first
from . import repair_data as source


def fingerprint():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, code={Path(m.__file__).name:first.digest(Path(m.__file__))
                                                   for m in (repair, first, source)},
                grader=first.digest(Path(__file__)))


def develop(item):
    root, evidence, task, expected = item
    x, y, meta = first.data(root, task)
    path = evidence / (task + ".npz")
    if meta != expected["input"] or first.digest(path) != expected["evidence"]:
        raise ValueError(f"{task}: evidence drift")
    with np.load(path, allow_pickle=False) as reader:
        rows, folds, p = [reader[k] for k in ("rows", "folds", "proba")]
    labels = np.unique(y)
    if int((labels[p.argmax(1)] != y[rows]).sum()) != expected["wrong"]:
        raise ValueError("Initial result changed")
    prob = repair.alternatives(x, y, meta["kind"], (rows, folds, p))
    result = repair.choose(y[rows], labels, folds, prob)
    print("locked", task, result["selected"], flush=True)
    return task, result


def grade(item):
    root, task, record, meta = item
    x, y, info = first.data(root, task)
    if info != meta:
        raise ValueError("Inputs differ from original attempt")
    test, target, _ = first.data(root, task, "sealed")
    kind = info["kind"]
    if not np.isin(target, np.unique(y)).all():
        raise ValueError("Unseen class")
    probs = {k:repair.predictions(x, y, test, kind, k) for k in ["linear", *repair.variants(kind)]}
    probs["half"] = (probs["linear"]+probs[repair.variants(kind)[-1]])/2
    wins = {k:np.unique(y)[q.argmax(1)] == target for k, q in probs.items()}
    chosen = record["selected"]
    base, new = wins["linear"], wins[chosen]
    print("graded", task, flush=True)
    return task, dict(kind=kind, test=len(target), selected=chosen, linear=int(base.sum()),
                      final=int(new.sum()), corrected=int((new & ~base).sum()), broken=int((base & ~new).sum()),
                      fixed_correct={k:int(w.sum()) for k,w in wins.items()})


def summary(records):
    out = {}
    for kind in ("series","table","all"):
        rows = [r for r in records.values() if kind == "all" or r["kind"] == kind]
        diff = np.array([(r["final"]-r["linear"])/r["test"] for r in rows])
        out[kind] = dict(tasks=len(rows), changed=sum(r["selected"] != "linear" for r in rows),
                         linear=float(np.mean([r["linear"]/r["test"] for r in rows])),
                         final=float(np.mean([r["final"]/r["test"] for r in rows])),
                         mean_delta=float(diff.mean()), median_delta=float(np.median(diff)),
                         wtl=[int(f(diff).sum()) for f in (lambda x:x>0,lambda x:x==0,lambda x:x<0)],
                         fixed={k:float(np.mean([r["fixed_correct"][k]/r["test"] for r in rows]))
                                for k in (["half"] if kind == "all" else [*repair.variants(kind),"half"])})
    return out


def run(root, evidence, output, workers, grade_lock=None):
    original = evidence / "first.json"
    baseline = json.loads(original.read_text())
    context = fingerprint()
    if baseline["code"] != context["code"]["repair_first.py"] or set(baseline["tasks"]) != set(source.TASKS):
        raise ValueError("Initial code or task list changed")
    output.mkdir(exist_ok=True, parents=True)
    locked = output / "choices.json"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if grade_lock is None:
            jobs = [(root, evidence, t, baseline["tasks"][t]) for t in source.TASKS]
            decisions = dict(pool.map(develop, jobs))
            first.write_once(locked, dict(tasks=decisions, first=first.digest(original), context=context))
            print("choices SHA256", first.digest(locked))
            return
        if first.digest(locked) != grade_lock:
            raise ValueError("Unexpected decision digest")
        decisions = json.loads(locked.read_text())
        if decisions["context"] != context or decisions["first"] != first.digest(original):
            raise ValueError("Runtime or source changed")
        jobs = [(root,t,decisions["tasks"][t],baseline["tasks"][t]["input"]) for t in source.TASKS]
        scores = dict(pool.map(grade, jobs))
        first.write_once(output / "grades.json", dict(lock=grade_lock, tasks=scores, summary=summary(scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "evidence", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grade-lock")
    run(**vars(parser.parse_args()))
