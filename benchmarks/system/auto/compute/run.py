"""Linux training, separate audit and offline report for the CPU-capped panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd

from ml_system.auto import open_search, portfolio, stacking
from ml_system.auto.memory import contrast
from ml_system.auto.seal import load, save, sha
from ml_system.arena.models import evaluate
from ml_system.arena.bundle import contract
from ml_system.deep_eda.design import Design
from ..history import recipes
from .worker import CAP

HERE = Path(__file__).parent
FILES = json.loads((HERE / "data.json").read_bytes())
SEEDS = (181, 739)
ARMS = ("arena", "previous", "flaml", "hybrid")
OUTPUTS = {
    "arena": ["arena"],
    "previous": ["previous", "native", "boost", "vote", "stack"],
    "flaml": ["flaml"],
    "hybrid": ["hybrid", "local", "pick"],
}
LEGACY = "4c510cea46291e2ea218b7a19817047e9005bce4f65f258e1b5e6997edf8955b"


def legacy(root):
    files = {
        p.relative_to(root).as_posix(): sha(p)
        for p in (root / "ml_system").rglob("*.py")
    }
    if sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != LEGACY:
        raise ValueError("Supply the unmodified v1.8.0 package")


def sources():
    files = [HERE / f for f in ("PROTOCOL.md", "data.json", "run.py", "worker.py")]
    files.extend(Path(m.__file__) for m in (recipes, portfolio, stacking))
    return dict(
        adapter={p.name: sha(p) for p in files},
        engine=open_search.sources(),
        tag=LEGACY,
    )


def table(raw, name, fetch=False):
    meta = FILES[name]
    path = raw / (name + ".tsv.gz")
    if fetch and not path.exists():
        raw.mkdir(mode=0o700, parents=True, exist_ok=True)
        with urlopen(meta["source"], timeout=90) as stream:
            data = stream.read(8_000_000)
        if sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"Unexpected download for {name}")
        with path.open("xb") as out:
            out.write(data)
    if sha(path) != meta["sha256"]:
        raise ValueError(f"Changed input {name}")
    frame = pd.read_csv(path, sep="\t")
    if (
        frame.shape != (meta["rows"], meta["width"] + 1)
        or frame.target.nunique() != meta["classes"]
    ):
        raise ValueError("Unexpected table")
    return frame.drop(columns=meta["drop"])


def prepare(raw, root, name, seed):
    card = dict(
        goal="Class probabilities",
        domain="table",
        unit="group identical predictors",
        purpose="competition",
        seconds=CAP,
        trials=5,
        known_at="Static benchmark",
        failure_cost="Excess log loss",
        data_origin=FILES[name]["source"],
        family=name,
        contract=dict(
            target="target",
            task="classification",
            metric="log_loss",
            split="iid",
            seed=seed,
        ),
    )
    raw_frame = table(raw, name)
    d = Design(pd.read_csv(StringIO(raw_frame.to_csv(index=False))), contract(card))
    if len(np.unique(d.units[d.check])) < 24:
        raise ValueError("Insufficient independent selection units")
    # Keep only placeholder audit labels in the children's view. Never write the original table here.
    raw_frame.loc[d.audit, "target"] = raw_frame.target.iloc[d.search[0]]
    root.mkdir(mode=0o700)
    save(root / "card.json", card)
    raw_frame.to_csv(root / "masked.csv", index=False)
    return d


def layout(d):
    return sha256(np.r_[d.check, d.audit].astype("<i8").tobytes()).hexdigest()


def run_arm(root, d, arm, cpu, archive):
    path = root / arm
    path.mkdir(mode=0o700)
    env = dict(
        os.environ,
        PYTHONPATH=str(archive if arm == "arena" else HERE.parents[3]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[k] = "1"
    start = time.monotonic()
    with (path / "worker.log").open("xb") as log:
        proc = subprocess.run(
            [sys.executable, str(HERE / "worker.py"), arm, str(path), str(cpu)],
            cwd=path,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
    wall = time.monotonic() - start
    if proc.returncode in (124, -signal.SIGPROF):
        # The grader reconstructs the common fallback. No partial forecast is accepted.
        return dict(timeout=True, cpu=CAP, wall_total=wall, outputs=OUTPUTS[arm])
    if proc.returncode:
        raise RuntimeError(f"Inspect {root.name}/{arm}/worker.log")
    info = json.loads((path / "details.json").read_bytes())
    meter = json.loads((path / "meter.json").read_bytes())
    outputs = OUTPUTS[arm].copy()
    if arm == "hybrid" and info["auto"] is not None:
        outputs.append("embedded")
    result = path / "predictions.npz"
    if (
        info["layout"] != layout(d)
        or info["classes"] != d.labels.tolist()
        or not 0 < meter["cpu"] <= CAP
    ):
        raise ValueError("Incompatible predictions or budget")
    with np.load(result, allow_pickle=False) as preds:
        if set(preds.files) != set(outputs):
            raise ValueError("Incomplete predictions")
        for key in outputs:
            values = preds[key]
            if (
                values.shape != (len(d.check) + len(d.audit), d.width)
                or not np.isfinite(values).all()
                or values.min() < 0
                or not np.allclose(values.sum(1), 1, atol=1e-7, rtol=0)
            ):
                raise ValueError("Malformed predictions")
    return dict(
        timeout=False,
        wall_total=wall,
        outputs=outputs,
        sha256=sha(result),
        info=info,
        **meter,
    )


def train(raw, root, archive, cores):
    legacy(archive)
    if (
        not cores
        or len(set(cores)) != len(cores)
        or not set(cores) <= os.sched_getaffinity(0)
    ):
        raise ValueError("Choose distinct available Linux CPUs")
    libs = {
        n: version(n) for n in ("flaml", "lightgbm", "scikit-learn", "numpy", "pandas")
    }
    if libs["flaml"] != "2.3.6" or libs["lightgbm"] != "4.6.0":
        raise ValueError("Use the registered AutoML versions")
    root.mkdir(mode=0o700, parents=True)
    spec = dict(sources=sources(), cap=CAP, libraries=libs)
    save(root / "registration.json", spec)
    cases = [(name, s) for s in SEEDS for name in FILES]

    def lane(i):
        for j in range(i, len(cases), len(cores)):
            name, seed = cases[j]
            label = f"{name}-{seed}"
            folder = root / label
            d = prepare(raw, folder, name, seed)
            shift = (j + int(seed == SEEDS[1])) % len(ARMS)
            order = ARMS[shift:] + ARMS[:shift]
            record = dict(
                masked=sha(folder / "masked.csv"),
                card=sha(folder / "card.json"),
                layout=layout(d),
                order=list(order),
                rows=[len(d.search), len(d.check), len(d.audit)],
                arms={k: run_arm(folder, d, k, cores[i], archive) for k in order},
            )
            save(folder / "run.json", record)
            print(
                label,
                "sealed",
                sum(r["timeout"] for r in record["arms"].values()),
                flush=True,
            )

    with ThreadPoolExecutor(len(cores)) as pool:
        list(pool.map(lane, range(len(cores))))
    legacy(archive)
    if spec["sources"] != sources():
        raise ValueError("Source changed during training")
    rows = {}
    for name, seed in cases:
        key = f"{name}-{seed}"
        rows[key] = json.loads((root / key / "run.json").read_bytes())
    return save(root / "panel.json", dict(**spec, runs=rows))


def scores(path, d, row):
    if row["timeout"]:
        mean = np.bincount(d.y[d.search], minlength=d.width) / len(d.search)
        pred = np.tile(mean, (len(d.audit), 1))
        value = float(evaluate(d, "table", d.audit, pred).mean())
        return {k: value for k in row["outputs"]}
    if sha(path) != row["sha256"]:
        raise ValueError("Changed forecast")
    with np.load(path, allow_pickle=False) as preds:
        out = {
            k: float(evaluate(d, "table", d.audit, preds[k][len(d.check) :]).mean())
            for k in row["outputs"]
        }
    if sha(path) != row["sha256"]:
        raise ValueError("Changed forecast during audit")
    return out


def grade(raw, root, token):
    panel = load(root / "panel.json", token)
    if (
        sources() != panel["sources"]
        or panel["cap"] != CAP
        or set(panel["runs"]) != case_ids()
    ):
        raise ValueError("Changed benchmark")
    for seed in SEEDS:
        for name in FILES:
            label = f"{name}-{seed}"
            path = root / label
            r = panel["runs"][label]
            if (
                r["card"] != sha(path / "card.json")
                or r["masked"] != sha(path / "masked.csv")
                or set(r["arms"]) != set(ARMS)
            ):
                raise ValueError("Unexpected run")
            frame = pd.read_csv(StringIO(table(raw, name).to_csv(index=False)))
            d = Design(frame, contract(json.loads((path / "card.json").read_bytes())))
            if layout(d) != r["layout"]:
                raise ValueError("Split changed")
            loss = {}
            for arm, record in r["arms"].items():
                loss.update(scores(path / arm / "predictions.npz", d, record))
            r["loss"] = loss
    report = dict(lock=token, **panel)
    summary(report)
    return save(root / "scores.json", report)


def case_ids():
    return {f"{k}-{s}" for k in FILES for s in SEEDS}


def paired(rows, ref, trial):
    pairs = [(r["loss"][ref], r["loss"][trial]) for r in rows]
    if len(pairs) < 6:
        return None
    diff = np.array([(a - b) / (max(a, b) or 1) for a, b in pairs])
    delta = np.array([a - b for a, b in pairs])
    result = contrast(pairs)
    return dict(
        result,
        median=float(np.median(diff)),
        wins=int((delta > 1e-12).sum()),
        ties=int((abs(delta) <= 1e-12).sum()),
        losses=int((delta < -1e-12).sum()),
    )


def summary(report):
    if (
        report["sources"]["adapter"] != sources()["adapter"]
        or report["cap"] != CAP
        or set(report["runs"]) != case_ids()
    ):
        raise ValueError("Different panel")
    results = {}
    for seed in SEEDS:
        rows = [report["runs"][f"{name}-{seed}"] for name in FILES]
        for r in rows:
            if set(r["arms"]) != set(ARMS) or any(
                not 0 < x["cpu"] <= CAP for x in r["arms"].values()
            ):
                raise ValueError("Incomplete or untimed arm")
            if set(r["loss"]) != {k for a in r["arms"].values() for k in a["outputs"]}:
                raise ValueError("Incomplete scores")
        done = [r for r in rows if not any(a["timeout"] for a in r["arms"].values())]
        costs = {
            arm: dict(
                cpu=sum(r["arms"][arm]["cpu"] for r in rows),
                wall_total=sum(r["arms"][arm]["wall_total"] for r in rows),
                timeouts=sum(r["arms"][arm]["timeout"] for r in rows),
            )
            for arm in ARMS
        }
        pairs = [
            ("flaml", "hybrid"),
            ("previous", "hybrid"),
            ("arena", "hybrid"),
            ("native", "hybrid"),
            ("boost", "hybrid"),
            ("local", "hybrid"),
            ("pick", "hybrid"),
            ("previous", "stack"),
            ("vote", "stack"),
        ]
        results[seed] = dict(
            costs=costs,
            complete=len(done),
            omitted=sum(
                not r["arms"]["hybrid"]["timeout"]
                and r["arms"]["hybrid"]["info"]["auto"] is None
                for r in rows
            ),
            comparisons={b + "_vs_" + a: paired(rows, a, b) for a, b in pairs},
            completed_only={b + "_vs_" + a: paired(done, a, b) for a, b in pairs}
            if len(done) != len(rows)
            else {},
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("download", "train", "audit", "summary"):
        p = steps.add_parser(name)
        if name != "summary":
            p.add_argument("raw", type=Path)
        if name in ("train", "audit"):
            p.add_argument("root", type=Path)
        if name == "train":
            p.add_argument("archive", type=Path)
            p.add_argument("--cores", type=int, nargs="+")
        if name == "summary":
            p.add_argument("report", type=Path)
        if name in ("audit", "summary"):
            p.add_argument("--expect", required=True)
    a = parser.parse_args()
    if a.step == "download":
        for name in FILES:
            table(a.raw, name, True)
    elif a.step == "train":
        print(
            train(
                a.raw.resolve(),
                a.root.resolve(),
                a.archive.resolve(),
                a.cores or [min(os.sched_getaffinity(0))],
            )
        )
    elif a.step == "audit":
        print(grade(a.raw, a.root, a.expect))
    else:
        print(json.dumps(summary(load(a.report, a.expect)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
