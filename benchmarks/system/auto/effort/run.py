"""Freeze all choices before opening any audit score."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.arena import workflow
from ml_system.arena.bundle import contract, implementation
from ml_system.arena.discovery import value
from ml_system.arena.models import evaluate
from ml_system.auto.seal import load, save, sha
from ml_system.deep_eda.design import Design
from ..compute.run import FILES, SEEDS, table

HERE = Path(__file__).parent
REG = json.loads((HERE / "regression.json").read_bytes())
SEOUL = "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4"
ARMS = ("fast", "card", "quality", "card5")
CASES = [(name, seed) for name in (*FILES, *REG) for seed in SEEDS] + [("seoul", 181)]


def pin():
    files = [Path(__file__), HERE / "PROTOCOL.md", HERE / "regression.json",
             HERE.parent / "compute/run.py", HERE.parent / "compute/data.json"]
    return dict(search=implementation(), panel=[sha(p) for p in files])


def inputs(raw, name, seed):
    if name in FILES:
        frame = table(raw, name)
    elif name in REG:
        path = raw / (name + ".tsv.gz")
        if sha(path) != REG[name]["sha256"]:
            raise ValueError(f"Changed input {name}")
        frame = pd.read_csv(path, sep="\t")
    else:
        path = raw / "seoul.zip"
        if sha(path) != SEOUL:
            raise ValueError("Check Seoul archive")
        with ZipFile(path) as z, z.open("SeoulBikeData.csv") as f:
            data = pd.read_csv(f, encoding="latin1")
        ix = pd.to_datetime(data.Date, format="%d/%m/%Y") + pd.to_timedelta(data.Hour, unit="h")
        if not np.array_equal(ix, pd.date_range("2017-12-01", periods=8760, freq="h")):
            raise ValueError("Check hourly clock")
        y = data["Rented Bike Count"]
        frame = pd.DataFrame(dict(time=ix, hour=ix.dt.hour, weekday=ix.dt.weekday, target=y,
                                  prior=y.shift(1), day=y.shift(24), week=y.shift(168))).iloc[168:]
    config = dict(target="target", seed=seed, split="iid",
                  task="classification" if name in FILES else "regression",
                  metric="log_loss" if name in FILES else "rmse")
    if name == "seoul":
        config.update(time="time", split="time", gap=1)
    card = dict(goal="Predict the recorded target", unit="hour" if name == "seoul" else "predictor group",
                known_at="decision", failure_cost=config["metric"], purpose="competition",
                data_origin=name, family=name, domain="forecast" if name == "seoul" else "table",
                seconds=300, trials=8, period=24, contract=config)
    frame = pd.read_csv(StringIO(frame.to_csv(index=False)))
    return frame, card, Design(frame, contract(card))


def freeze(args):
    raw, root, i = args
    name, seed = CASES[i]
    folder = root / str(i)
    folder.mkdir()
    frame, card, d = inputs(raw, name, seed)
    frame.loc[d.audit, "target"] = frame.target.iloc[d.search[0]]
    path = folder / "blind.csv"
    frame.to_csv(path, index=False)
    if not np.array_equal(d.units, Design(pd.read_csv(path), contract(card)).units):
        raise ValueError("CSV round trip changed groups")
    out = {}
    with threadpool_limits(1):
        for j in range(len(ARMS)):
            arm = ARMS[(i+j) % len(ARMS)]
            settings = dict(card, trials=5 if arm == "card5" else 8)
            start = process_time()
            ticket = workflow.freeze(folder / arm, path, settings,
                                     effort="card" if arm == "card5" else arm)
            out[arm] = dict(receipt=ticket, cpu=process_time()-start)
    print("frozen", i, name, seed, flush=True)
    return dict(name=name, seed=seed, input=d.fingerprint, arms=out)


def assess(raw, root, expect):
    sealed = load(root / "frozen.json", expect)
    if sealed["source"] != pin() or len(sealed["cases"]) != len(CASES):
        raise ValueError("Changed benchmark")
    results = []
    for i, case in enumerate(sealed["cases"]):
        name, seed = CASES[i]
        _, card, d = inputs(raw, name, seed)
        if (case["name"], case["seed"], case["input"]) != (name, seed, d.fingerprint):
            raise ValueError("Wrong task or labels")
        record = dict(name=name, seed=seed, metric=d.spec.measure, rows=len(d.audit), arms={})
        for arm in ARMS:
            run = root / str(i) / arm
            entry = case["arms"][arm]
            detail = load(run / "decision.json", entry["receipt"])
            path = run / "forecasts.npz"
            if detail["over_budget"] or sha(path) != detail["artifacts"]["forecasts.npz"]:
                raise ValueError("Overrun or changed forecasts")
            dec = detail["decision"]
            with np.load(path, allow_pickle=False) as archive:
                errors = evaluate(d, card["domain"], d.audit, archive["selected"])
            record["arms"][arm] = dict(loss=value(d, card["domain"], errors), chosen=dec["chosen"],
                                       seconds=detail["elapsed_seconds"], cpu=entry["cpu"],
                                       status=dec["effort"]["status"])
        results.append(record)
    return dict(receipt=expect, cases=results)


def summary(results):
    rows = pd.DataFrame([dict(name=c["name"], **{a: r["loss"] for a, r in c["arms"].items()})
                         for c in results["cases"]]).groupby("name").mean()
    for arm in ARMS:
        seconds = sum(c["arms"][arm]["cpu"] for c in results["cases"])
        delta = rows[arm] - rows.quality
        print(arm, round(seconds, 2), "CPU s, quality W/T/L", int((delta > 1e-10).sum()),
              int((delta.abs() <= 1e-10).sum()), int((delta < -1e-10).sum()))
    print(rows.to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "assess"])
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--expect")
    args = cli.parse_args()
    if args.action == "freeze":
        origin = pin()
        args.root.mkdir(parents=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            cases = list(pool.map(freeze, [(args.raw, args.root, i) for i in range(len(CASES))]))
        if pin() != origin:
            raise ValueError("Modified search")
        print(save(args.root / "frozen.json", dict(source=origin, cases=cases)))
    else:
        results = assess(args.raw, args.root, args.expect)
        save(args.root / "scores.json", results)
        summary(results)
