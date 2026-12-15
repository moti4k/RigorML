"""Grade a decision log against the original outer folds, once choices are pinned."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ml_system.auto import seal
from .study import INPUTS, MENUS, fetch, fingerprints, indices, rmse


def summarize(runs):
    if len(runs) != 18 or len({(r["name"], r["fold"]) for r in runs}) != 18:
        raise ValueError("Incomplete panel")
    out = {}
    for name in sorted({r["name"] for r in runs}):
        rows = [r for r in runs if r["name"] == name]
        if {r["fold"] for r in rows} != {0, 1, 2}:
            raise ValueError("Missing fold")
        group = {}
        for panel in ("full", "unique"):

            def value(r, k):
                return r[panel][r["selected"].get(k, k)]

            group[panel] = {
                m: float(
                    np.mean(
                        [100 * (1 - value(r, m) / value(r, "simple")) for r in rows]
                    )
                )
                for m in [*MENUS, *rows[0][panel]]
            }
        group["excluded"] = sum(r["excluded"] for r in rows)
        out[name] = group
    return out


def evaluate(root, folder, receipt):
    frozen = seal.load(folder / "decisions.json", receipt)
    if frozen["files"] != fingerprints():
        raise ValueError("Changed inputs or generator. Use the pinned version")
    records = []
    for task in json.loads(INPUTS.read_bytes()):
        data, rows = fetch(root, task)
        y = data.pop(task["target"]).to_numpy(dtype=float)
        rowhash = pd.util.hash_pandas_object(data, index=False)
        for fold in range(3):
            r = frozen["runs"][len(records)]
            if (r["name"], r["fold"]) != (task["name"], fold) or r["selected"] != {
                k: min(opts, key=r["check"].get) for k, opts in MENUS.items()
            }:
                raise ValueError("Unexpected validation decision")
            key = f"{r['name']}-{fold}"
            dest = folder / f"{key}.npz"
            if r["outputs"] != seal.sha(dest) or r["models"] != seal.sha(
                folder / f"{key}.json"
            ):
                raise ValueError("Changed forecast or correction")
            f, d, v, t = indices(rows, fold, len(data))
            keep = ~rowhash.iloc[t].isin(rowhash.iloc[np.r_[f, d, v]]).to_numpy()
            with np.load(dest, allow_pickle=False) as p:
                if (
                    set(p) != set(MENUS["deep"])
                    or not keep.any()
                    or any(p[k].shape != (len(t),) for k in p)
                ):
                    raise ValueError("Incomplete forecasts")
                full = {k: rmse(p[k], y[t]) for k in p}
                unique = {k: rmse(p[k][keep], y[t][keep]) for k in p}
            records.append(
                dict(
                    name=r["name"],
                    fold=fold,
                    selected=r["selected"],
                    excluded=int((~keep).sum()),
                    full=full,
                    unique=unique,
                )
            )
    return dict(receipt=receipt, runs=records, summary=summarize(records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--expect", required=True)
    args = cli.parse_args()
    print(seal.save(args.out, evaluate(args.raw, args.frozen, args.expect)))
