"""Replay a growing development memory without reading any audit labels until all choices are sealed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ml_system.arena.workflow import freeze, audit, remember
from ml_system.studio.runtime import emit
from ..arena16.data import SOURCES, verify

PANEL = (
    "irish",
    "1027_ESL",
    "UKgas",
    "prnn_synth",
    "215_2dplanes",
    "xd6",
    "519_vinnie",
    "calendarDOW",
    "1030_ERA",
    "AirPassengers",
    "kr_vs_kp",
    "201_pol",
    "nottem",
    "analcatdata_dmft",
    "547_no2",
    "sunspot.month",
    "profb",
    "564_fried",
)
SEEDS = (170, 1170)


def prepare(raw, name, download):
    (file,) = verify(raw, SOURCES[name], download)
    task = SOURCES[name]["domain"]
    if task == "forecast":
        y = pd.read_csv(file).iloc[:, -1]
        data = (
            pd.DataFrame(
                dict(
                    step=np.arange(len(y)),
                    target=y,
                    previous=y.shift(1),
                    prior=y.shift(2),
                    quarter=y.shift(3),
                    half=y.shift(6),
                    year=y.shift(12),
                )
            )
            .dropna()
            .tail(1200)
        )
        return data, dict(split="time", task="regression", time="step", metric="rmse")
    df = pd.read_csv(file, sep="\t")
    if len(df) > 1200:
        df = df.sample(n=1200, random_state=16)
    return df, dict(split="iid", task=task, metric="rmse" if task == "regression" else "log_loss")


def run(root, download):
    ledger = root / "development.jsonl"
    raw = root / "raw"
    root.mkdir(exist_ok=True, parents=True)
    if ledger.exists():
        raise ValueError("Use a fresh output directory")
    locked = []
    for i, name in enumerate(PANEL):
        frame, contract = prepare(raw, name, download)
        time = contract["split"] == "time"
        csv = root / (name + ".csv")
        frame.to_csv(csv, mode="x", index=False)
        held = []
        for seed in SEEDS[:1] if time else SEEDS:
            cfg = dict(
                goal="Reproduce a budgeted decision on a public example",
                unit="one row",
                known_at="supplied predictors",
                data_origin="public example",
                failure_cost="prediction loss",
                family=name,
                domain="forecast" if time else "table",
                purpose="contest",
                period=4 if name == "UKgas" else 12,
                seconds=180,
                contract=dict(contract, target="target", seed=seed),
            )
            for arm, cap, memory in [("single", 1, False), ("adaptive", 4, False), ("transfer", 4, True)]:
                folder = root / f"{name}-{seed}-{arm}"
                use = memory and ledger.exists()
                digest = freeze(
                    folder, csv, dict(cfg, trials=cap), memory=ledger if use else None, transfer=use
                )
                detail = json.loads((folder / "decision.json").read_bytes())
                test = detail["decision"]
                held.append(
                    dict(
                        name=name,
                        seed=seed,
                        arm=arm,
                        metric=contract["metric"],
                        sequence=[t["id"] for t in test["trials"]],
                        choice=test["chosen"],
                        seconds=detail["elapsed_seconds"],
                        receipt=digest,
                    )
                )
        locked.extend(held)
        # One branch and split per dataset. Add paired development lessons after every arm is locked.
        entry = next(r for r in held if r["arm"] == "adaptive")
        folder = root / f"{name}-{entry['seed']}-adaptive"
        if json.loads((folder / "decision.json").read_bytes())["decision"]["comparisons"]:
            remember(folder, csv, entry["receipt"], ledger)
        emit(i + 1, "families sealed", i + 1, stage="Development")
    seal = root / "sealed.json"
    seal.write_text(json.dumps(locked, sort_keys=True, allow_nan=False))
    result = []
    for rec in locked:
        folder = root / f"{rec['name']}-{rec['seed']}-{rec['arm']}"
        report = audit(folder, root / (rec["name"] + ".csv"), rec["receipt"])
        result.append(dict(**rec, starter=report["scores"]["strong"], loss=report["scores"]["selected"]))
    return dict(
        schema="rigorml.rounds/1",
        ledger_rows=len(ledger.read_text().splitlines()),
        receipt=sha256(seal.read_bytes()).hexdigest(),
        results=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    print(json.dumps(run(args.folder, args.download), indent=2, allow_nan=False))
