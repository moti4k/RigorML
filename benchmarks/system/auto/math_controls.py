"""Known-answer falsification checks. All scores here are synthetic development scores."""

from collections import Counter
import json
import numpy as np
import pandas as pd

from ml_system.auto import information as info
from ml_system.deep_eda.design import Contract, Design


def challenge(seed, kind):
    rng = np.random.default_rng(seed)
    x, w, z = rng.normal(size=(3, 750))
    prior = np.full(len(x), 0.5)
    y = rng.binomial(1, prior)
    if kind == "proxy":
        x = (z > 0).astype(float)
        prior = np.where(x, 0.9, 0.1)
        y = rng.binomial(1, prior)
    if kind in ("pair", "flip"):
        y = (x * w > 0).astype(int)
    data = pd.DataFrame(dict(x=x, w=w, z=z, label=y))
    spec = Contract(target="label", task="classification", split="iid", seed=seed, permutations=199)
    d = Design(data, spec)
    if kind == "flip":
        data.loc[d.check, "label"] = 1 - y[d.check]
        d = Design(data, spec)
    rows = np.r_[d.val, d.check]
    table = d.layout().iloc[rows][["token"]].assign(p0=1 - prior[rows], p1=prior[rows])
    rows = info.probe(d, table)[0]["candidates"]
    return dict(
        information=any((r["holm_info"] is not None and r["holm_info"] <= 0.05) for r in rows),
        gain=any(r["relative_gain"] > 0.005 for r in rows),
        replicate=any(r["decision"] == "replicate" for r in rows),
    )


def run(n=100):
    output = {}
    for kind in ("null", "proxy", "pair", "flip"):
        total = Counter()
        for seed in range(6000, 6000 + n):
            total.update(challenge(seed, kind))
        output[kind] = dict(total, n=n)
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
