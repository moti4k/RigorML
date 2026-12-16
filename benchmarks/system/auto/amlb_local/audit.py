"""Recompute the AMLB score and two controls. Never publish per-example outputs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import log_loss

from ml_system.auto.seal import sha, save
from benchmarks.system.auto.paired_tasks import contrasts


def panel(size=10):
    source = (
        (Path(__file__).parent / f"benchmarks/rigor{size}.yaml")
        .read_text()
        .splitlines()
    )
    return {
        int(line.split()[-1]): source[i - 1].split()[-1]
        for i, line in enumerate(source)
        if "openml_task_id" in line
    }


def fold(label, path, seed, row):
    with np.load(path, allow_pickle=False) as data:
        if data["seed"].item() != seed or int(row["seed"]) != seed:
            raise ValueError(f"{label} unexpected seed")
        p, w, loss = data["models"], data["weights"], data["loss"]
        if (
            p.ndim != 3
            or p.shape[-1] != 3
            or w.shape != (3,)
            or np.any(w < 0)
            or abs(w.sum() - 1) > 1e-10
            or not np.isfinite(loss).all()
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
            or not np.allclose(p.sum(1), 1)
            or not 0 <= data["gap"].item() + 1e-12 <= 1.00001e-6
        ):
            raise ValueError(f"{label} invalid model output")
        score = dict(stack=p @ w, single=p[:, :, loss.argmin()], equal=p.mean(axis=2))
    held = path.with_name("predictions.held.npy")
    y = np.load(held, allow_pickle=False)
    results = {
        k: float(log_loss(y, v, labels=np.arange(v.shape[1]))) for k, v in score.items()
    }
    rounded = float(f"{results['stack']:.6g}")
    if (
        row["metric"] != "neg_logloss"
        or float(row["result"]) != -rounded
        or float(row["logloss"]) != rounded
    ):
        raise ValueError(f"{label} failed score check")
    return dict(
        loss=results,
        rows=len(y),
        seed=seed,
        weights=w.tolist(),
        winner=int(loss.argmin()),
        duration=float(row["duration"]),
        locked=sha(path),
        held=sha(held),
        amlb=float(row["result"]),
    )


def audit(root, step, size=10):
    cases = panel(size)
    results = {}
    with (root / "results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            task = int(row["id"].split("/")[-1])
            i = int(row["fold"])
            name = cases[task]
            k = f"{task}/{i}"
            if (
                i not in range(10)
                or row["task"] != name
                or row["framework"] != "RigorPanel"
                or row["constraint"] != "rigor120"
                or row["info"]
                or row["mode"] != "local"
                or row["type"] != "multiclass"
                or k in results
                or float(row["duration"]) > 120
            ):
                raise ValueError(f"Bad run: {k}")
            (path,) = root.glob(f"*/predictions/{name}/{i}/predictions.locked.npz")
            results[k] = fold(k, path, 5151 + i * step, row)
    if set(results) != {f"{t}/{i}" for t in cases for i in range(10)}:
        raise ValueError("Incomplete panel")
    tasks = {
        name: {
            r: float(np.mean([results[f"{t}/{i}"]["loss"][r] for i in range(10)]))
            for r in ("single", "equal", "stack")
        }
        for t, name in cases.items()
    }
    return dict(
        folds=results, tasks=tasks, contrasts=contrasts(tasks, "stack", maximize=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("constant", type=Path)
    parser.add_argument("increment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--transfer", type=Path)
    args = parser.parse_args()
    a, b = audit(args.constant, 0), audit(args.increment, 1)
    if any(
        v["held"] != b["folds"][k]["held"]
        or (k.endswith("/0") and v["locked"] != b["folds"][k]["locked"])
        for k, v in a["folds"].items()
    ):
        raise ValueError("Different held targets or different common fold")
    report = dict(constant=a, increment=b)
    if args.transfer:
        report["transfer"] = audit(args.transfer, 1, 3)
    print(save(args.out, report))


if __name__ == "__main__":
    main()
