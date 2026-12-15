"""Exploratory follow-up. Keep eight ordinary slots and pay for three more."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.auto.seal import load, save, sha
from .run import CASES, inputs, pin, workflow, evaluate, value


def freeze(args):
    raw, folder, i = args
    name, seed = CASES[i]
    frame, card, d = inputs(raw, name, seed)
    frame.loc[d.audit, "target"] = frame.target.iloc[d.search[0]]
    path = folder / f"{i}.csv"
    frame.to_csv(path, index=False)
    with threadpool_limits(1):
        start = process_time()
        receipt = workflow.freeze(folder / str(i), path, dict(card, trials=11), effort="quality")
        return dict(receipt=receipt, cpu=process_time() - start, dataset=d.fingerprint)


def identity():
    return dict(search=pin(), extra=sha(__file__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "assess"))
    cli.add_argument("raw", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--expect")
    args = cli.parse_args()
    folder = args.folder
    if args.action == "freeze":
        origin = identity()
        folder.mkdir()
        with ProcessPoolExecutor(8) as pool:
            cases = list(pool.map(freeze, [(args.raw, folder, i) for i in range(len(CASES))]))
        if origin != identity():
            raise ValueError("Source changed")
        print(save(folder / "frozen.json", dict(source=origin, cases=cases)))
    else:
        lock = load(folder / "frozen.json", args.expect)
        if lock["source"] != identity():
            raise ValueError("Different evaluator")
        results = []
        for i, (name, seed) in enumerate(CASES):
            _, card, d = inputs(args.raw, name, seed)
            row = lock["cases"][i]
            run = folder / str(i)
            decision = load(run / "decision.json", row["receipt"])
            if (decision["over_budget"] or d.fingerprint != row["dataset"]
                    or decision["artifacts"]["forecasts.npz"] != sha(run / "forecasts.npz")):
                raise ValueError("Inputs or time invalid")
            with np.load(run / "forecasts.npz", allow_pickle=False) as f:
                loss = evaluate(d, card["domain"], d.audit, f["selected"])
            results.append(dict(name=name, seed=seed, loss=value(d, card["domain"], loss),
                                chosen=decision["decision"]["chosen"], cpu=row["cpu"]))
        save(folder / "scores.json", dict(receipt=args.expect, cases=results))
