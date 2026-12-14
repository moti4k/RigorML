"""Positive and negative controls for Deep EDA. Run with a fresh output path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system.deep_eda.design import Contract
from ml_system.deep_eda.engine import analyze

CASES = ("null", "linear", "curve", "xor", "missing", "delay", "group_noise")
SEEDS = range(1500, 1520)


def fixture(name, seed, n=1200):
    rng = np.random.default_rng(seed)
    x, z, w, u, noise = rng.normal(size=(5, n))
    df = pd.DataFrame(dict(x=x, z=z, w=w, u=u))
    task, split, roles = "regression", "iid", {}
    if name == "null":
        y = noise
    elif name == "linear":
        y = 2*x - z + noise
    elif name == "curve":
        y = x*x + .25*noise
    elif name == "xor":
        task = "classification"
        y = ((x > 0) ^ (z > 0)) ^ (rng.random(n) < .08)
    elif name == "missing":
        missing = rng.random(n) < .24
        df.loc[missing, "z"] = np.nan
        y = 3*missing + x + .5*noise
    elif name == "delay":
        df["time"] = np.arange(n)
        split, roles = "time", dict(time="time", gap=3)
        y = np.r_[np.zeros(4), z[:-4]] + .25*noise
    elif name == "group_noise":
        df["entity"] = np.arange(n)//6
        split, roles = "group", dict(group="entity")
        y = rng.normal(size=df.entity.nunique())[df.entity] + noise
    else:
        raise ValueError(name)
    return df.assign(y=y), Contract("y", task, split, permutations=199, seed=seed, **roles)


def run(job):
    name, seed = job
    df, spec = fixture(name, seed)
    out = dict(case=name, seed=seed)
    for policy in ("guarded", "explore"):
        r = analyze(df, spec, policy=policy)
        d = r["decision"]
        chosen = r["terms"][d["index"]]["title"] if d["accept"] else None
        out[policy] = dict(chosen=chosen, gain=r["audit"]["relative_gain"])
        if policy == "guarded":
            out["components"] = r["component_checks"]
            tests = [t["association"] for t in r["terms"]] + [e["test"] for e in r["errors"]["slices"]]
            out["adjusted_hit"] = None if "reason" in r["family"] else any(v["passes"] for v in tests)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, [(c, seed) for c in CASES for seed in SEEDS]))
    with args.out.open("x") as f:
        json.dump(rows, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
