"""Measure selector transfer on a second set of tasks. Lock all arms and splits before grading."""

import argparse
import json
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from examples.auto.kernel import fit_predict
from ml_system.auto import open_search as engine, portfolio, mechanisms
from ml_system.arena.models import evaluate
from ml_system.arena.discovery import value
from ml_system.auto.seal import load, save, sha
from .discovery import entries

REF = "EpistasisLab/pmlb/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
FILES = Path(__file__).with_name("pmlb.json")
SEEDS = (81, 415, 903)
DROP = {
    "biomed": [
        "Observation_number",
        "Hospital_identification_number_for_blood_sample",
        "Date_that_blood_sample_was_taken",
    ],
    "prnn_crabs": ["index"],
}


def inputs(folder, download=False):
    for name, h in json.loads(FILES.read_bytes()).items():
        f = folder / (name + ".tsv.gz")
        if download and not f.exists():
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            url = f"https://media.githubusercontent.com/media/{REF}/datasets/{name}/{f.name}"
            with urlopen(url, timeout=60) as r:
                body = r.read()
            from hashlib import sha256

            if sha256(body).hexdigest() != h:
                raise ValueError("Download differs from manifest")
            with f.open("xb") as target:
                target.write(body)
        if sha(f) != h:
            raise ValueError("Different input " + name)
        yield name, pd.read_csv(f, sep="\t").drop(columns=DROP.get(name, []))


def config(name, seed):
    regression = name[0].isdigit() or name == "nikuradse_1"
    return dict(
        goal="Evaluate held rows in " + name,
        domain="table",
        family=name,
        data_origin=REF,
        unit="one observation, duplicate covariates grouped",
        known_at="Existing benchmark predictors with explicit ID exclusions",
        failure_cost="Evaluate alternative choices on the same frozen fits",
        purpose="production",
        trials=7,
        seconds=360,
        contract=dict(
            target="target",
            split="iid",
            seed=seed,
            task="regression" if regression else "classification",
            metric="rmse" if regression else "log_loss",
        ),
    )


def pack(folder, card, receipt):
    row = load(folder / "run" / "choice.json", receipt)
    d = engine.design(folder / "input.csv", card)
    with np.load(folder / "run" / "predictions.npz", allow_pickle=False) as outputs:
        n = len(d.check)
        return d, {k: outputs[k][:n] for k in outputs}, row


def freeze(root, data):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    locks = {}
    for name, frame in inputs(data):
        for seed in SEEDS:
            cfg = config(name, seed)
            key = f"{name}-{seed}"
            folder = root / key
            folder.mkdir()
            src = folder / "input.csv"
            frame.to_csv(src, index=False, mode="x")
            engine.export(folder / "exchange", src, cfg)
            start = monotonic()
            with threadpool_limits(1):
                fit_predict(folder / "exchange", folder / "kernel.csv")
            cost = monotonic() - start
            ticket = engine.freeze(folder / "run", src, cfg, entries(folder), control="boost")
            d, pred, row = pack(folder, cfg, ticket)
            policies = portfolio.propose(d, cfg, pred, "boost", mechanisms.NAMES)
            if set(policies["guarded"]) != {row["selected"]}:
                raise ValueError("Control mismatch")
            locks[key] = dict(name=name, seed=seed, receipt=ticket, policies=policies, kernel_seconds=cost)
        print(name, flush=True)
    print(
        save(
            root / "locks.json",
            dict(
                files=sha(FILES),
                policy=sha(Path(portfolio.__file__)),
                protocol=sha(Path(__file__)),
                locks=locks,
            ),
        )
    )


def grade(root, expect, out):
    info = load(root / "locks.json", expect)
    if (
        info["files"] != sha(FILES)
        or info["policy"] != sha(Path(portfolio.__file__))
        or info["protocol"] != sha(Path(__file__))
    ):
        raise ValueError("Study source changed")
    rows = []
    for k, r in info["locks"].items():
        folder = root / k
        cfg = config(r["name"], r["seed"])
        d, bank, row = pack(folder, cfg, r["receipt"])
        if portfolio.propose(d, cfg, bank, "boost", mechanisms.NAMES) != r["policies"]:
            raise ValueError("Policy changed")
        report = engine.audit(folder / "run", folder / "input.csv", r["receipt"], entries(folder))
        with np.load(folder / "run" / "predictions.npz", allow_pickle=False) as outputs:
            query = {j: outputs[j][len(d.check) :] for j in outputs}
        scores = {}
        for policy, alloc in r["policies"].items():
            pred = portfolio.blend(query, alloc)
            scores[policy] = value(d, cfg["domain"], evaluate(d, cfg["domain"], d.audit, pred))
        if abs(scores["guarded"] - report["scores"][row["selected"]]) > 1e-9:
            raise ValueError("Score mismatch")
        formula = row["formula"]
        rows.append(
            dict(
                **r,
                metric=report["metric"],
                scores=scores,
                individual=report["scores"],
                seconds=row["elapsed"],
                audit=len(d.audit),
                primitive=formula["primitive"],
                normalizer=formula["normalizer"],
                operands=formula["operands"],
                rank=formula["effective_rank"],
                check=row["check"],
            )
        )
    aggregate = {
        name: {
            k: float(np.mean([r["scores"][k] for r in rows if r["name"] == name]))
            for k in rows[0]["scores"]
        }
        for name in sorted(set(r["name"] for r in rows))
    }
    print(
        save(
            out,
            dict(
                lock=expect,
                ref=REF,
                policy=info["policy"],
                protocol=info["protocol"],
                results=rows,
                means=aggregate,
            ),
        )
    )
    for a, b in (
        ("direct", "guarded"),
        ("direct", "direct_local"),
        ("vote", "direct"),
        ("vote", "guarded"),
        ("vote", "equal"),
    ):
        v = np.array([r[b] - r[a] for r in aggregate.values()])
        print(a, b, sum(v > 1e-10), sum(abs(v) <= 1e-10), sum(v < -1e-10))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("fetch", "freeze", "grade"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--expect")
    cli.add_argument("--output", type=Path)
    a = cli.parse_args()
    if a.step == "fetch":
        print([name for name, _ in inputs(a.root, True)])
    elif a.step == "freeze" and a.data:
        freeze(a.root, a.data)
    elif a.step == "grade" and a.expect and a.output:
        grade(a.root, a.expect, a.output)
    else:
        cli.error("Supply --data for freeze, or --expect and a new --output path for grade")
