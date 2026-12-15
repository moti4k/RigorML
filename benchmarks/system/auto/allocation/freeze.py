"""Make independent Card and Quality forecasts without exposing audit targets to either fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from urllib.request import urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto.seal import load, save, sha
from ..effort.run import Design, contract, implementation, workflow

HERE = Path(__file__).parent
FILES = json.loads((HERE / "panel.json").read_bytes())
CASES = [(name, seed) for name in FILES for seed in (2901, 2902)]
ARMS = (("card", 8), ("quality", 11))


def identity():
    return dict(data=sha(HERE / "panel.json"), code=sha(__file__), source=implementation())


def design(raw, i):
    name, seed = CASES[i]
    path = raw / (name + ".tsv.gz")
    info = FILES[name]
    if sha(path) != info["sha256"]:
        raise ValueError(f"Different input {name}")
    frame = pd.read_csv(path, sep="\t")
    metric = "log_loss" if info["task"] == "classification" else "rmse"
    spec = dict(split="iid", task=info["task"], metric=metric, target="target", seed=seed)
    card = dict(contract=spec, goal="Estimate target", unit="equal inputs", known_at="same row",
                family=name, domain="table", data_origin=info["source"], failure_cost=metric,
                purpose="competition", seconds=300)
    return frame, Design(frame, contract(card)), card


def freeze(args):
    raw, root, i = args
    frame, d, card = design(raw, i)
    folder = root / str(i)
    folder.mkdir()
    frame.loc[d.audit, "target"] = frame.target.iloc[d.search[0]]
    path = folder / "x.csv"
    frame.to_csv(path, index=False)
    if not np.array_equal(d.units, Design(pd.read_csv(path), contract(card)).units):
        raise ValueError("CSV changed grouping")
    arms = {}
    with threadpool_limits(1):
        for mode, cap in ARMS[::1 if i % 2 else -1]:
            start = process_time()
            ticket = workflow.freeze(folder / mode, path, dict(card, trials=cap), effort=mode)
            cpu = process_time()-start
            if load(folder / mode / "decision.json", ticket)["over_budget"]:
                raise ValueError("Overrun")
            arms[mode] = dict(receipt=ticket, cpu=cpu)
    print("sealed", i, CASES[i], flush=True)
    return dict(task=CASES[i], data=d.fingerprint, arms=arms)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    if args.download:
        args.raw.mkdir(parents=True, exist_ok=True)
        for name, info in FILES.items():
            path = args.raw / (name + ".tsv.gz")
            if not path.exists():
                with urlopen(info["source"], timeout=90) as stream:
                    data = stream.read(8_000_000)
                if sha256(data).hexdigest() != info["sha256"]:
                    raise ValueError(f"Unverified download {name}")
                with path.open("xb") as f:
                    f.write(data)
    stamp = identity()
    args.root.mkdir(parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        cases = list(pool.map(freeze, [(args.raw, args.root, i) for i in range(len(CASES))]))
    if stamp != identity():
        raise ValueError("Source changed during training")
    print(save(args.root / "lock.json", dict(source=stamp, cases=cases)))


if __name__ == "__main__":
    main()
