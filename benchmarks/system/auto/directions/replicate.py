"""Same number of projection and mixing opportunities in each arm."""

from pathlib import Path
import argparse
import time
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from . import fetch as dataset
from .study import (
    m,
    seal,
    Design,
    Contract,
    config,
    choice,
    evaluate,
    contrasts,
    sources,
    HERE,
)


def alternative(x, test, y, classes, seed):
    scaler = StandardScaler().fit(x)
    both = scaler.transform(np.vstack([x, test]))
    n, p = x.shape
    k = min(4, p) * max(1, classes - 1)
    proxy = (both @ np.random.default_rng(seed).normal(size=(p, k))) ** 2
    matrix = np.column_stack([both, StandardScaler().fit(proxy[:n]).transform(proxy)])
    if classes == 1:
        return Ridge(alpha=1).fit(matrix[:n], y).predict(matrix[n:])[:, None]
    p = LogisticRegression(max_iter=1500).fit(matrix[:n], y).predict_proba(matrix[n:])
    return (p + 0.5 / n) / (1 + classes * 0.5 / n)


def pair(d, seed):
    train = d.x.iloc[d.search].to_numpy()
    query = d.x.iloc[np.r_[d.check, d.audit]].to_numpy()
    y = d.y[d.search]
    bank, _ = m.propose(train, y, query, d.width, seed=seed)
    decision = choice(d, bank)
    base = decision["axes"]
    check = decision["check"]
    for i in [100, 200]:
        key = f"r{i}"
        bank[key] = alternative(train, query, y, d.width, seed + i)
        bank["mix_" + key] = (bank[key] + bank[base]) / 2
    extra = {k: p[: len(d.check)] for k, p in bank.items() if k not in check}
    check.update(evaluate(d, d.check, extra))

    def pick(*keys):
        return min(keys, key=check.get)

    decision["control"] = pick(base, "r100", "r200", "mix_r100", "mix_r200")
    decision["all"] = pick(decision["control"], decision["learned"])
    decision["direct"] = pick(base, *m.LEARNED)
    decision["direct_control"] = pick(base, "r100", "r200")
    return bank, decision


def run(root, raw, head=None):
    files = {
        **sources(),
        **{
            f.name: seal.sha(f)
            for f in (
                Path(__file__),
                Path(dataset.__file__),
                HERE / "REPLICATION.md",
                HERE / "inputs.json",
            )
        },
    }
    hashes = json.loads((HERE / "inputs.json").read_bytes())
    if head:
        archive = seal.load(root / "keys.json", head)
        if archive["sources"] != files:
            raise ValueError("Changed source")
    else:
        root.mkdir(mode=0o700)
    out = {}
    relative = {}
    for name in dataset.CLASS + dataset.REG:
        f = raw / (name + ".tsv.gz")
        if seal.sha(f) != hashes[name]:
            raise ValueError("Changed data")
        x = pd.read_csv(f, sep="\t")
        rows = []
        for seed in [551, 552, 553]:
            spec = Contract(**config(name, seed)["contract"])
            assert spec.classification == (name in dataset.CLASS)
            d = Design(x, spec)
            key = f"{name}-{seed}"
            path = root / (key + ".npz")
            if head:
                dec = archive["trials"][key]
                if seal.sha(path) != dec["sha"] or d.fingerprint != dec["data"]:
                    raise ValueError("Changed input")
                with np.load(path, allow_pickle=False) as bank:
                    score = evaluate(
                        d, d.audit, {k: v[len(d.check) :] for k, v in bank.items()}
                    )
                rows.append(dict(seed=seed, score=score, **dec))
            else:
                start = time.monotonic()
                bank, dec = pair(d, seed)
                np.savez(path, **bank)
                out[key] = dict(
                    **dec,
                    sha=seal.sha(path),
                    data=d.fingerprint,
                    seconds=time.monotonic() - start,
                )
        if head:
            out[name] = rows
            relative[name] = {}
            for policy, base in [
                ("learned", "control"),
                ("direct", "direct_control"),
                ("all", "control"),
                ("learned", "axes"),
            ]:
                gains = [
                    100 * (1 - r["score"][r[policy]] / r["score"][r[base]])
                    for r in rows
                ]
                relative[name][policy + "_" + base] = dict(
                    seeds=gains, mean=float(np.mean(gains))
                )
    if not head:
        return seal.save(root / "keys.json", dict(sources=files, trials=out))
    stats = {
        key: contrasts(
            {
                name: dict(new=r[key]["mean"], control=0.0)
                for name, r in relative.items()
            },
            "new",
            maximize=True,
        )["control"]
        for key in next(iter(relative.values()))
    }
    return dict(
        receipt=head,
        tasks=out,
        relative_percent=relative,
        paired=stats,
        seconds=sum(v["seconds"] for v in archive["trials"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--audit")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        a = run(args.root, args.folder, args.audit)
    print(seal.encode(a).decode().strip() if args.audit else a)
