"""Fit on archived validation rows, seal all decisions, then grade on disjoint test folds."""

import argparse
import csv
from importlib.metadata import version
import io
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score

from ml_system.auto import ranking, stacking, seal
from .fetch import PANEL, ROOT

RULES = (
    "single",
    "top10",
    "family",
    "greedy",
    "stack",
    "smooth",
    "pair",
    "pair_single",
)


def source():
    return dict(
        code={
            p.name: seal.sha(p)
            for p in (
                Path(__file__),
                Path(ranking.__file__),
                Path(stacking.__file__),
                Path(seal.__file__),
                ROOT / "panel.json",
                ROOT / "PROTOCOL.md",
                ROOT / "fetch.py",
            )
        },
        packages={
            n: version(n) for n in ("numpy", "scipy", "scikit-learn", "threadpoolctl")
        },
    )


def read_split(root, case):
    path = root / f"{case['task']}.arff"
    if seal.sha(path) != case["split"]:
        raise ValueError("Changed OpenML split")
    lines = path.read_text().splitlines()
    splits = [{"TRAIN": [], "TEST": []} for _ in range(3)]
    for kind, row, repeat, fold in csv.reader(lines[lines.index("@data") + 1 :]):
        if int(repeat) == 0 and int(fold) in range(3):
            splits[int(fold)][kind.upper()].append(int(row))
    held = set()
    for part in splits:
        if sorted(part["TRAIN"] + part["TEST"]) != list(
            range(case["rows"])
        ) or held.intersection(part["TEST"]):
            raise ValueError("Invalid partition")
        held.update(part["TEST"])
    return splits


def read_fold(root, case, fold, side, split):
    folder = root / str(case["task"]) / str(fold)
    meta = seal.load(folder / "metadata.json", case["metadata"][fold])
    names = meta["models"]
    rows = split[{"val": "TRAIN", "test": "TEST"}[side]]
    shape = meta[f"pred_{side}_shape"]
    if (
        meta["dataset"] != case["name"]
        or meta["fold"] != fold
        or meta["dtype"] != "float32"
        or len(names) != len(set(names))
        or shape != [len(names), len(rows)]
    ):
        raise ValueError("Wrong task or prediction dimensions")
    labels, probs = folder / f"label-{side}.csv.zip", folder / f"pred-{side}.dat"
    with ZipFile(labels) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > 1000000:
            raise ValueError("Unexpected label archive")
        records = list(csv.reader(io.StringIO(z.read(z.namelist()[0]).decode())))[1:]
    if [int(r[0]) for r in records] != rows:
        raise ValueError(f"OpenML row order mismatch {case['task']} {fold} {side}")
    y = np.array([float(r[1]) for r in records])
    if probs.stat().st_size != 4 * len(names) * len(rows):
        raise ValueError("Wrong file size")
    return (
        ranking.targets(y),
        np.memmap(probs, dtype="<f4", mode="r", shape=tuple(shape)),
        names,
        dict(labels=seal.sha(labels), probabilities=seal.sha(probs)),
    )


def equal(weights):
    return {name: 1 / len(weights) for name in weights}


def greedy(y, x, names):
    current = np.zeros(len(y))
    counts = np.zeros(len(x), dtype=int)
    best = -1
    for step in range(1, 21):
        scores = ranking.auc(y, ((current + x) / step).clip(0, 1))
        index = int(np.argmax(scores))
        current += x[index]
        counts[index] += 1
        if scores[index] > best:
            best = scores[index]
            best_mix = {name: int(n) / step for name, n in zip(names, counts) if n}
    return best_mix


def choose(y, values, names):
    families = [name.split("_")[0] for name in names]
    scores = ranking.auc(y, values)
    ordered = sorted(range(len(names)), key=lambda i: (-scores[i], names[i]))
    best = names[ordered[0]]
    proposed = ranking.fit(y, values, names, families)
    plain = ranking.fit(y, values, names, families, per_family=1)
    groups = proposed["shortlists"]
    winners = sorted(g[0] for g in groups)
    x = np.array([values[names.index(n)] for n in winners], dtype=float)
    probs = np.stack((1 - x.T, x.T), axis=1)
    stack, gap = stacking.solve(probs, y.astype(int), "log_loss", len(y))
    weights = dict(
        single={best: 1.0},
        top10=equal([names[i] for i in ordered[:10]]),
        family=equal(winners),
        greedy=greedy(y, x, winners),
        stack={n: float(w) for n, w in zip(winners, stack) if w > 0},
        smooth={n: 1 / (len(groups) * len(g)) for g in groups for n in g},
        pair=proposed["weights"],
        pair_single=plain["weights"],
    )
    forecast = dict(zip(names, values))
    check = {
        k: float(roc_auc_score(y, ranking.apply(w, forecast)))
        for k, w in weights.items()
    }
    return dict(
        weights=weights,
        validation=check,
        models=len(names),
        rows=len(y),
        gaps=[gap, proposed["gap"], plain["gap"]],
    )


def key(case, fold):
    return f"{case['task']}/{fold}"


def freeze(root):
    if (
        (root / "choices.json").exists()
        or (root / "configs.parquet").exists()
        or any(root.glob("*/*/*-test.*"))
    ):
        raise ValueError("Use a fresh directory with only validation files")
    start = time.process_time()
    entries = {}
    for case in PANEL:
        for i, split in enumerate(read_split(root, case)):
            y, p, names, hashes = read_fold(root, case, i, "val", split)
            entries[key(case, i)] = dict(**choose(y, p, names), hashes=hashes)
        print(case["name"], "frozen", flush=True)
    return seal.save(
        root / "choices.json",
        dict(source=source(), folds=entries, cpu=time.process_time() - start),
    )


def verify(plan):
    if (
        plan["source"] != source()
        or set(plan["folds"]) != {key(c, i) for c in PANEL for i in range(3)}
        or any(set(row["weights"]) != set(RULES) for row in plan["folds"].values())
    ):
        raise ValueError("Changed source, environment or incomplete panel")


def grade(root, expected):
    plan = seal.load(root / "choices.json", expected)
    verify(plan)
    start = time.process_time()
    out = {}
    for case in PANEL:
        for i, split in enumerate(read_split(root, case)):
            k = key(case, i)
            choice = plan["folds"][k]
            if read_fold(root, case, i, "val", split)[3] != choice["hashes"]:
                raise ValueError("Changed development file")
            y, p, names, hashes = read_fold(root, case, i, "test", split)
            bank = dict(zip(names, p))
            pred = np.stack([ranking.apply(choice["weights"][r], bank) for r in RULES])
            scores = ranking.auc(y, pred)
            np.testing.assert_allclose(
                scores, [roc_auc_score(y, v) for v in pred], atol=1e-12, rtol=0
            )
            out[k] = dict(
                auc=dict(zip(RULES, scores.tolist())), rows=len(y), hashes=hashes
            )
    return seal.save(
        root / "grades.json",
        dict(choices=expected, folds=out, cpu=time.process_time() - start),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "grade"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--expect")
    args = parser.parse_args()
    print(
        freeze(args.root) if args.stage == "freeze" else grade(args.root, args.expect)
    )


if __name__ == "__main__":
    main()
