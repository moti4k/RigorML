"""Replay the second panel. A fresh seal is required for every execution."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto.seal import load, save, sha
from .run import Design, contract, evaluate, implementation, value, workflow

HERE = Path(__file__).parent
FILES = json.loads((HERE / "transfer.json").read_bytes())
CASES = [(n, seed) for n in FILES for seed in (2801, 2802) if n != "503_wind" or seed == 2801]
ARMS = (("fast", 8), ("card", 8), ("card", 11), ("quality", 11))


def identity():
    return dict(data=sha(HERE / "transfer.json"), code=sha(__file__), source=implementation())


def fetch(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, info in FILES.items():
        path = raw / (name + ".tsv.gz")
        if not path.exists():
            with urlopen(info["source"], timeout=90) as stream:
                data = stream.read(8_000_000)
            if sha256(data).hexdigest() != info["sha256"]:
                raise ValueError(f"Unverified download {name}")
            with path.open("xb") as f:
                f.write(data)
        if sha(path) != info["sha256"]:
            raise ValueError(f"Wrong file for {name}")


def design(raw, i):
    name, seed = CASES[i]
    path = raw / (name + ".tsv.gz")
    info = FILES[name]
    if sha(path) != info["sha256"]:
        raise ValueError("Unexpected input")
    frame = pd.read_csv(path, sep="\t")
    metric = "log_loss" if info["task"] == "classification" else "rmse"
    spec = dict(split="iid", task=info["task"], metric=metric, target="target", seed=seed)
    if name == "503_wind":
        frame["date"] = pd.to_datetime(dict(year=frame.year+1900, month=frame.month, day=frame.day))
        if not frame.date.is_monotonic_increasing or not frame.date.is_unique:
            raise ValueError("Unexpected station clock")
        spec.update(split="time", time="date", gap=1)
    card = dict(contract=spec, goal="Estimate target", unit="day" if name == "503_wind" else "equal inputs",
                known_at="simultaneous observations", family=name, domain="table",
                data_origin=info["source"], failure_cost=metric, purpose="competition", seconds=300)
    return frame, Design(frame, contract(card)), card


def freeze(args):
    raw, root, i, workers = args
    frame, d, card = design(raw, i)
    folder = root / str(i)
    folder.mkdir()
    frame.loc[d.audit, "target"] = frame.target.iloc[d.search[0]]
    path = folder / "x.csv"
    frame.to_csv(path, index=False)
    if not np.array_equal(d.units, Design(pd.read_csv(path), contract(card)).units):
        raise ValueError("Group membership changed on disk")
    arms = {}
    with threadpool_limits(1):
        for j in range(len(ARMS)):
            mode, cap = ARMS[(i+j) % len(ARMS)]
            label = mode + str(cap)
            start = monotonic()
            ticket = workflow.freeze(folder / label, path, dict(card, trials=cap), effort=mode,
                                     fit_workers=workers if mode == "quality" else 1)
            arms[label] = dict(receipt=ticket, seconds=monotonic()-start)
    return dict(task=CASES[i], data=d.fingerprint, arms=arms)


def assess(raw, root, expect):
    lock = load(root / "lock.json", expect)
    if lock["source"] != identity() or len(lock["cases"]) != len(CASES):
        raise ValueError("Check code or task list")
    result = []
    for i, case in enumerate(lock["cases"]):
        _, d, card = design(raw, i)
        if (d.fingerprint, list(CASES[i])) != (case["data"], case["task"]):
            raise ValueError("Input changed")
        row = dict(task=CASES[i][0], seed=CASES[i][1])
        for mode, cap in ARMS:
            arm = mode + str(cap)
            folder = root / str(i) / arm
            entry = load(folder / "decision.json", case["arms"][arm]["receipt"])
            predictions = folder / "forecasts.npz"
            if entry["over_budget"] or sha(predictions) != entry["artifacts"]["forecasts.npz"]:
                raise ValueError("Invalid run")
            with np.load(predictions, allow_pickle=False) as archive:
                error = evaluate(d, card["domain"], d.audit, archive["selected"])
            row[arm] = value(d, card["domain"], error)
        result.append(row)
    save(root / "audit.json", dict(receipt=expect, results=result))
    return result


def compare(rows):
    frame = pd.DataFrame(rows).drop(columns="seed").groupby("task").mean()
    changes = frame["card11"] - frame["quality11"]
    return (int((changes > 1e-10).sum()), int((changes.abs() <= 1e-10).sum()),
            int((changes < -1e-10).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "assess"))
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--fold-workers", type=int, choices=(1, 2, 3), default=1)
    cli.add_argument("--expect")
    args = cli.parse_args()
    if args.action == "freeze":
        if args.download:
            fetch(args.raw)
        stamp = identity()
        args.root.mkdir(parents=True)
        items = [(args.raw, args.root, i, args.fold_workers) for i in range(len(CASES))]
        with ProcessPoolExecutor(args.jobs) as pool:
            cases = list(pool.map(freeze, items))
        if stamp != identity():
            raise ValueError("Source changed during training")
        print(save(args.root / "lock.json", dict(source=stamp, cases=cases, workers=args.fold_workers)))
    else:
        results = assess(args.raw, args.root, args.expect)
        print("Quality wins / ties / losses", compare(results))
        original = json.loads((HERE / "transfer-results.json").read_bytes())["results"]
        for a, b in zip(original, results, strict=True):
            if (a["task"], a["seed"]) != (b["task"], b["seed"]):
                raise ValueError("Wrong cases in replay")
        print("Maximum score difference", max(abs(a[k+str(n)] - b[k+str(n)])
              for a, b in zip(original, results) for k, n in ARMS))
