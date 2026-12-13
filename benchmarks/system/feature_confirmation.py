"""C99. A separate PMLB panel and a matched-budget two-seed control."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system import decision, diagnose, resampled, sealed, solve, stability, synthesis, workflow
from ml_system.campaign.blind import digest
from ml_system.fit_budget import FitBudget, sha
from ml_system.runner import predictions
from ml_system.sealed import read, task_from
from ml_system.stability import freeze
from ml_system.stacking import checked_splits
from ml_system.task import feature_frame, score

from . import feature_study

SPEC = Path(__file__).with_name("feature-c99.json")


def inputs(root, source=SPEC, study="c99"):
    spec = read(source)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for name, case in spec["cases"].items():
        archive = raw / f"{name}.tsv.gz"
        if not archive.exists():
            base = "https://media.githubusercontent.com/media/EpistasisLab/pmlb"
            url = f"{base}/{spec['commit']}/datasets/{name}/{archive.name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            archive.write_bytes(data)
        if sha(archive) != case["sha256"]:
            raise ValueError(f"Changed PMLB bytes for {name}")
        frame = pd.read_csv(archive, sep="\t").drop(columns=case.get("drop", []))
        if len(frame) > spec["maximum_rows"]:
            frame = frame.sample(n=spec["maximum_rows"], random_state=spec["sampling_seed"])
        task = dict(name=name, target="target", split="iid", metric=case["metric"],
                    categorical=case.get("categorical", []))
        features = frame.drop(columns="target")
        if features.duplicated().any():
            frame["unit"] = features.groupby(list(features), dropna=False).ngroup()
            task.update(split="group", group="unit")
        contract = dict(task=task, search=dict(seed=spec["seed"], max_fits=24))
        task_from(contract).validate(frame)
        csv = root / f"{name}.csv"
        data = frame.to_csv(index=False, lineterminator="\n").encode()
        if not csv.exists():
            csv.write_bytes(data)
        if csv.read_bytes() != data:
            raise ValueError(f"Changed CSV for {name}")
        family = "classification" if task_from(contract).classification else "regression"
        jobs[name] = dict(contract=contract, csv=sha(csv), family=family, study=study, key=name,
                          rows=len(frame), groups=int(frame.unit.nunique()) if "unit" in frame else None)
    return jobs



def _outputs(root):
    """Reuse only verified OOF predictions and paired held predictions without labels."""
    run = root / "run"
    receipt, _ = solve.verify_receipt(run)
    public, registration = sealed.prepared(run)
    contract = registration["contract"]
    task = task_from(contract)
    table = decision.audit(run)
    if table != read(run / "decision.json"):
        raise ValueError("Changed rule menu")
    train, held = (pd.read_parquet(public / (n + ".parquet")) for n in ("train", "holdout"))
    folds, rows = checked_splits(task, train, read(public / "development-splits.json"))
    y = task.target_values(train)
    labels = np.unique(y) if task.classification else None
    x, future = (feature_frame(d, task) for d in (train, held))
    seed = contract["search"]["seed"]
    other = seed + read(SPEC)["seed_increment"]
    models, _ = stability.models(run, task, contract["search"], train, False)
    first, second = FitBudget(run / "search/attempts", 24), FitBudget(root / "second", 12)
    features = FitBudget(run / "feature-attempts", 12)
    if digest(features.records()) != receipt["budget"]["feature_sha256"]:
        raise ValueError("Feature receipt mismatch")

    def get(ledger, key, idx):
        row, = [r for r in ledger.records() if r["recipe"] == key and r["fold"] == idx and r["status"] == "ok"]
        path = ledger.directory / row["artifact"]
        if path.resolve().parent != ledger.directory.resolve() or sha(path) != row["artifact_sha256"]:
            raise ValueError("Modified model or prediction")
        return path

    panel = {}
    for key in [*synthesis.BASE, "ramps"]:
        ledger = first if key in models else features
        values = [np.load(get(ledger, key, i), allow_pickle=False) for i in range(len(folds))]
        model = models[key] if key in models else joblib.load(get(features, key, None))
        panel[key] = (np.concatenate(values), predictions(model, future, task, labels))
    for key in synthesis.BASE:
        values = []
        for i, (tr, ev) in enumerate(folds):
            def produce(path, recipe=key, ix=i, a=tr, b=ev):
                model = sealed.build(task, sealed.RECIPES[recipe], other+ix).fit(x.iloc[a], y[a])
                p = predictions(model, x.iloc[b], task, labels)
                score(task, y[b], p, labels)
                np.save(path, p, allow_pickle=False)
            second.attempt(phase="development", recipe=key, fold=i, suffix=".npy", produce=produce)
            values.append(np.load(get(second, key, i), allow_pickle=False))

        def refit(path, recipe=key):
            model = sealed.build(task, sealed.RECIPES[recipe], other).fit(x, y)
            joblib.dump(model, path, compress=3)
        second.attempt(phase="refit", recipe=key, fold=None, suffix=".joblib", produce=refit)
        model = joblib.load(get(second, key, None))
        new = (np.concatenate(values), predictions(model, future, task, labels))
        panel["pair_"+key] = tuple((a+b)*.5 for a, b in zip(panel[key], new, strict=True))
    if len(second.records()) != 12 or any(row["status"] != "ok" for row in second.records()):
        raise ValueError("Unexpected second-seed budget")
    units = resampled.sampling_units(task, train, rows, folds)
    menu = [item["rule"] for item in table["options"]]
    result = {}
    for role, names in [("original", synthesis.BASE), ("ramp_panel", ["ramps", *synthesis.BASE[1:]]),
                        ("two_seeds", ["pair_"+k for k in synthesis.BASE])]:
        oof, predicted = zip(*(panel[name] for name in names), strict=True)
        rule = resampled.choose(task, y[rows], labels, units, oof, menu, seed=seed)["rule"]
        frame = solve.output_frame(task, labels, resampled.combine(task, predicted, rule), rule, held.index)
        if role == "original":
            if not frame.equals(pd.read_parquet(run / "solution/original.parquet")):
                raise ValueError("Raw replay failed")
            continue
        path = root / (role + ".parquet")
        if not path.exists():
            frame.to_parquet(path)
        if not frame.equals(pd.read_parquet(path)):
            raise ValueError("Prediction replay failed")
        result[role] = dict(rule=rule, sha256=sha(path))
    freeze(root / "matched.json", dict(arms=result, budget=second.summary(), ledger=digest(second.records()),
                                       lock=sha(run / "solve-lock.json")))


def begin(root, workers, hide):
    root.mkdir(exist_ok=True, parents=True)
    freeze(root / "spec.json", read(SPEC))
    if not (root / "frozen.json").exists():
        feature_study.freeze_all(root, inputs(root), workers, hide)
    protocol = dict(spec=sha(SPEC), code=sha(Path(__file__)), initial=sha(root / "frozen.json"))
    freeze(root / "protocol.json", protocol)
    jobs = read(root / "design.json")["jobs"]
    directories = [root / "runs" / name for name in jobs]

    def match(folder):
        run = folder / "run"
        if (run / "result.json").exists():
            raise ValueError("Labels already opened")
        masks = [*hide, root / "raw", *root.glob("*.csv"), *(p for p in directories if p != folder)]
        prefix = workflow.sandbox_command([run / "private", *masks])
        workflow.command(["-c", workflow.ISOLATION_PROBE, run / "private/targets.parquet", *masks], prefix=prefix)
        workflow.command(["-m", __spec__.name, "worker", folder], prefix=prefix)
        print("matched", folder.name, flush=True)
        return folder.name, sha(folder / "matched.json")

    if not workflow.MACOS_SANDBOX.is_file():
        raise RuntimeError("The study driver requires the macOS sandbox")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        locks = dict(pool.map(match, directories))
    freeze(root / "matched-locks.json", dict(locks=locks, protocol=sha(root / "protocol.json")))



def grade(root):
    lock = read(root / "matched-locks.json")
    protocol = read(root / "protocol.json")
    jobs = read(root / "design.json")["jobs"]
    if (read(root / "spec.json") != read(SPEC) or jobs.keys() != read(SPEC)["cases"].keys()
            or lock["protocol"] != sha(root / "protocol.json")
            or protocol != dict(spec=sha(SPEC), code=sha(Path(__file__)), initial=sha(root / "frozen.json"))
            or lock["locks"] != {n: sha(root / "runs" / n / "matched.json") for n in jobs}):
        raise ValueError("Changed matched run")
    for name in jobs:
        folder = root / "runs" / name
        matched = read(folder / "matched.json")
        if (matched["lock"] != sha(folder / "run/solve-lock.json")
                or matched["ledger"] != digest(FitBudget(folder / "second", 12).records())
                or any(arm["sha256"] != sha(folder / (k + ".parquet")) for k, arm in matched["arms"].items())):
            raise ValueError("Stale seed control")
    results = feature_study.grade_all(root)
    results.update(protocol=protocol, matched_freeze=sha(root / "matched-locks.json"))
    for name, result in results["panels"].items():
        folder = root / "runs" / name
        run = folder / "run"
        task = task_from(jobs[name]["contract"])
        truth = pd.read_parquet(run / "private/targets.parquet")
        labels = np.asarray(read(run / "sealed/receipt.json")["class_order"]) if task.classification else None
        matched = read(folder / "matched.json")
        result["second"] = matched
        forecasts = {}
        for key in ["selected", "original", *matched["arms"]]:
            path = folder if key in matched["arms"] else run / "solution"
            frame = pd.read_parquet(path / (key + ".parquet"))
            if not frame.index.equals(truth.index):
                raise ValueError("Forecast order mismatch")
            values = frame.drop(columns="decision").to_numpy() if task.classification else frame.iloc[:, 0].to_numpy()
            if key in matched["arms"]:
                rule = matched["arms"][key]["rule"]
                if not solve.output_frame(task, labels, values, rule, truth.index).equals(frame):
                    raise ValueError("Invalid prediction format")
            forecasts[key] = values
        estimates = diagnose.paired(task, truth.target.to_numpy(), labels, truth.unit.to_numpy(), forecasts,
                                    dict(two_seeds=["two_seeds"], ramp_panel=("ramp_panel", ["original"])), 1000, 99)
        if result["report"]["scores"]["selected"] != estimates["selected"]:
            raise ValueError("Mismatched paired grade")
        result["scores_extra"] = {k: score(task, truth.target.to_numpy(), forecasts[k], labels)
                                  for k in matched["arms"]}
        result["comparisons"].update(estimates["comparisons"])
    freeze(root / "results.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "worker", "grade"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--hide", type=Path, action="append", default=[])
    args = cli.parse_args()
    base = args.root.resolve()
    with threadpool_limits(limits=1):
        if args.action == "worker":
            _outputs(base)
        elif args.action == "freeze":
            begin(base, args.workers, [d.resolve(strict=True) for d in args.hide])
        else:
            grade(base)
