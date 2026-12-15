"""Lock every policy and every task before reading any audit score."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from sklearn import datasets
from threadpoolctl import threadpool_limits

from examples.auto.kernel import fit_predict
from ml_system.auto import open_search as engine
from ml_system.auto.seal import load, save, sha

SOURCE = Path("examples/auto/kernel.py")


def cases():
    for name in ("digits", "breast_cancer", "iris", "wine", "diabetes"):
        x, y = getattr(datasets, "load_" + name)(return_X_y=True)
        yield (
            name,
            pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])]).assign(y=y),
            ("regression" if name == "diabetes" else "classification"),
            dict(split="iid"),
        )
    rng = np.random.default_rng(415)
    for name in ("saturation", "independent", "offset", "lagged"):
        x = rng.standard_normal((1500, 6))
        a, b = x[:, 0], x[:, 1]
        y = rng.standard_normal(len(x))
        split = dict(split="iid")
        f = pd.DataFrame(x, columns=list("abcdef"))
        if name == "saturation":
            f["g"] = np.repeat(np.arange(150), 10)
            split = dict(split="group", group="g")
            y = 0.025 * y + a * b / (1 + a * a + b * b)
        if name == "offset":
            y = 0.15 * y + np.abs(a - b)
        if name == "lagged":
            y = 0.2 * y + 0.8 * a + 0.1 * b
            f["t"] = np.arange(len(x))
            split = dict(split="time", time="t", gap=3)
        yield name, f.assign(y=y), "regression", split


def entries(dir):
    return [("kernel", SOURCE, dir / "kernel.csv")]


def freeze(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    locks = {}
    for name, frame, task, split in cases():
        folder = root / name
        folder.mkdir()
        data = folder / "data.csv"
        frame.to_csv(data, index=False, mode="x")
        config = dict(
            domain="image" if name == "digits" else "table",
            family=name,
            failure_cost="Avoid replacing a working predictor on weak evidence",
            data_origin="Bundled scikit-learn data"
            if name in ("digits", "breast_cancer", "iris", "wine", "diabetes")
            else "Designed simulation",
            unit="One sample",
            known_at="Measurements before the target",
            goal="Forecast the label for " + name,
            trials=7,
            seconds=240,
            contract=dict(
                task=task,
                target="y",
                metric="log_loss" if task == "classification" else "rmse",
                seed=415,
                **split,
            ),
        )
        save(folder / "card.json", config)
        engine.export(folder / "exchange", data, config)
        start = monotonic()
        with threadpool_limits(1):
            fit_predict(folder / "exchange", folder / "kernel.csv")
        keys = dict(external_seconds=monotonic() - start)
        for policy in ("base", "guarded", "competition"):
            options = dict(config, purpose="competition" if policy == "competition" else "production")
            keys[policy] = engine.freeze(
                folder / policy, data, options, [] if policy == "base" else entries(folder), control="boost"
            )
        locks[name] = keys
        print(name, keys["guarded"], flush=True)
    print(save(root / "locks.json", locks))


def grade(root, expect, output):
    locks = load(root / "locks.json", expect)
    rows = []
    for name, keys in locks.items():
        folder = root / name
        row = dict(family=name, external_seconds=keys["external_seconds"])
        for policy in ("base", "guarded", "competition"):
            k = keys[policy]
            frozen = load(folder / policy / "choice.json", k)
            report = engine.audit(
                folder / policy, folder / "data.csv", k, [] if policy == "base" else entries(folder)
            )
            if policy == "guarded":
                row.update(
                    receipt=k,
                    metric=report["metric"],
                    scores=report["scores"],
                    check=frozen["check"],
                    formula={
                        x: frozen["formula"][x]
                        for x in (
                            "operands",
                            "primitive",
                            "normalizer",
                            "screened",
                            "explained_top",
                            "numerical_rank",
                            "effective_rank",
                            "expression",
                        )
                    },
                    tests=report["comparisons"],
                    data=frozen["data"],
                    seconds=frozen["elapsed"],
                    roles=frozen["roles"],
                )
            elif policy == "competition" and report["scores"] != row["scores"]:
                raise ValueError("Policy changed fits")
            elif policy == "base":
                base_scores = report["scores"]
            row[policy] = report["selected"]
        if not all(row["scores"][k] == v for k, v in base_scores.items()):
            raise ValueError("Adding the candidate changed the controls")
        rows.append(row)
        print(
            name,
            *(row[k] for k in ("base", "guarded", "competition")),
            row["scores"]["boost"],
            row["scores"][row["guarded"]],
        )
    print(save(output, dict(lock=expect, script=sha(Path(__file__)), kernel=sha(SOURCE), rows=rows)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "grade"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--expect")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.step == "freeze":
        freeze(args.root)
    elif args.expect and args.output:
        grade(args.root, args.expect, args.output)
    else:
        cli.error("Supply --expect and a new --output path")
