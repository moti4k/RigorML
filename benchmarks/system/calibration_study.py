"""C102/C103. Hold mixture weights fixed and change only probability temperature."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system import diagnose, resampled, sealed, solve, stability, workflow
from ml_system.fit_budget import sha
from ml_system.runner import predictions
from ml_system.sealed import read
from ml_system.stability import freeze
from ml_system.task import feature_frame, score

from . import decision_data, decision_validation

ROOT = Path(__file__).parent
SPEC = ROOT / "calibration-c103.json"
EXTERNAL = ("banking12", "ag_news", "emotion", "hate", "irony", "offensive", "sentiment")
ARMS = ("selected", "unscaled", "original", "pooled")


def sources():
    return dict(code=sha(Path(__file__)), inputs=sha(SPEC), solver=solve.sources(),
                archive=sha(ROOT / "stack-results.json"),
                loaders={p.__name__: sha(Path(p.__file__)) for p in (decision_data, decision_validation)})


def fetch(raw):
    for name, spec in read(SPEC).items():
        path = raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urlopen(spec["url"], timeout=90) as response:
                data = response.read()
            path.write_bytes(data)
        if sha(path) != spec["sha256"]:
            raise ValueError(f"Bad input hash for {name}")


def load(raw, name, split):
    if name == "banking12":
        frame = pd.read_csv(raw / f"banking_data/{split}.csv")
        return frame.rename(columns={"category": "label"})
    if name == "ag_news":
        frame = pd.read_csv(raw / f"data/ag_news_csv/{split}.csv", header=None, names=["label", "title", "body"])
        return pd.DataFrame(dict(text=frame.title.fillna("") + " " + frame.body.fillna(""), label=frame.label))

    def lines(key):
        with (raw / f"datasets/{name}/{split}_{key}.txt").open(encoding="utf-8") as stream:
            return [line.rstrip("\n") for line in stream]
    return pd.DataFrame(dict(text=lines("text"), label=list(map(int, lines("labels")))))


def store(frame, path):
    if not path.exists():
        frame.to_parquet(path)
    if not frame.equals(pd.read_parquet(path)):
        raise ValueError("Changed table " + path.name)
    return sha(path)


def external(name, root):
    train, test = (load(root / "raw", name, split) for split in ("train", "test"))
    if name == "banking12":
        eligible = sorted(train.label.unique())[:12]
        train, test = (f.loc[f.label.isin(eligible)].copy() for f in (train, test))
    for frame in (train, test):
        frame["text"] = frame.text.fillna("").astype(str)
        frame["key"] = frame.text.map(lambda s: " ".join(s.casefold().split()))
    overlap = train.key.isin(test.key)
    train = train[~overlap]
    if len(train) > 3000:
        train = train.sample(n=3000, random_state=103)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    for frame in (train, test):
        frame["unit"] = pd.factorize(frame.pop("key"))[0]
    folder = root / "runs" / name
    folder.mkdir(exist_ok=True, parents=True)
    truth = store(test[["label", "unit"]], root / "answers" / (name + ".parquet"))
    public = store(test[["text"]], folder / "test.parquet")
    contract = dict(task=dict(name=name, text="text", target="label", metric="log_loss", split="group", group="unit"),
                    search=dict(seed=103))
    info = dict(contract=contract, study="c103", votes=[], test=public, answers=truth,
                train_rows=len(train), dropped_train=int(overlap.sum()), test_rows=len(test))
    return train, info


def cases(root):
    (root / "answers").mkdir(exist_ok=True, parents=True)
    fetch(root / "raw")
    jobs = {}

    def add(key, data, info):
        csv = root / (key + ".csv")
        content = data.to_csv(index=False, lineterminator="\n").encode()
        if not csv.exists():
            csv.write_bytes(content)
        if csv.read_bytes() != content:
            raise ValueError("CSV drift")
        jobs[key] = dict(info, csv=sha(csv))

    for name in EXTERNAL:
        add(name, *external(name, root))
    for study, loader in [("c95", decision_data), ("c96", decision_validation)]:
        spec = read(loader.SPEC)
        votes = read(ROOT / f"decision-{study}-votes.json")
        for case in spec["cases"]:
            if case["metric"] != "log_loss":
                continue
            frame, task, candidates = loader.load(case, spec["sources"][case["source"]], root / "raw")
            for seed in spec["seeds"]:
                key = f"{case['name']}-{seed}" if study == "c95" else case["name"]
                contract = dict(task=task, search=dict(seed=seed, candidates=candidates))
                add(key, frame, dict(study="c102", contract=contract, votes=[r["index"] for r in votes[key]]))
    return jobs


def predict(folder):
    """Use only the fitted predictors and external text, with every answer path masked."""
    run = folder / "run"
    receipt, _ = solve.verify_receipt(run)
    public, registration = sealed.prepared(run)
    contract = registration["contract"]
    task = sealed.task_from(contract)
    table = read(run / "decision.json")
    dev = pd.read_parquet(public / "train.parquet")
    external = pd.read_parquet(folder / "test.parquet")
    bundle = joblib.load(run / "solution/predictor.joblib")
    labels = bundle["labels"]
    models, _ = stability.models(run, task, contract["search"], dev, False)
    features = feature_frame(external, task)
    values = [predictions(models[name], features, task, labels) for name in table["recipes"]]
    hashes, decisions = {}, {}
    for key in ARMS:
        rule = solve.rule_for(table, receipt["choices"][key], receipt["averaged"])
        p = resampled.combine(task, values, rule)
        df = solve.output_frame(task, labels, p, rule, external.index)
        if key == "selected" and not df.equals(solve.apply(bundle, external)):
            raise ValueError("External prediction differs from exported model")
        decisions[key] = df.decision
        hashes[key] = store(df, folder / f"{key}.parquet")
    if not decisions["selected"].equals(decisions["unscaled"]):
        raise ValueError("Changed classification")
    freeze(folder / "official.json", dict(predictions=hashes, train=len(dev), labels=labels.tolist()))


def locks(folder):
    run = folder / "run"
    record = dict(lock=sha(run / "solve-lock.json"))
    if folder.name in EXTERNAL:
        record.update(official=sha(folder / "official.json"), test=sha(folder / "test.parquet"))
    return record


def start(root, workers, hide):
    if not workflow.MACOS_SANDBOX.is_file():
        raise RuntimeError("The study driver requires the macOS sandbox")
    jobs = cases(root)
    freeze(root / "design.json", dict(sources=sources(), jobs=jobs))
    folders = {k: root / "runs" / k for k in jobs}
    tables = set(root.glob("*.csv"))
    for name, folder in folders.items():
        folder.mkdir(exist_ok=True, parents=True)
        freeze(folder / "case.json", jobs[name]["contract"])

    def lock(key):
        folder, source = folders[key], root / f"{key}.csv"
        run = folder / "run"
        if (run / "result.json").exists():
            raise ValueError("Graded run")
        masks = {*hide, root / "raw", root / "answers", *tables, *folders.values()} - {folder, source}
        extra = {folder / "test.parquet"} if key in EXTERNAL else set()
        solve.run(folder / "case.json", source, run, comparators=jobs[key]["votes"], defer=True,
                  strategy="calibrated", hide=masks | extra)
        if key in EXTERNAL:
            banned = [source, run / "private", *masks]
            prefix = workflow.sandbox_command(banned)
            workflow.command(["-c", workflow.ISOLATION_PROBE, *banned], prefix=prefix)
            workflow.command(["-m", __spec__.name, "predict", folder], prefix=prefix)
        else:
            outputs = read(run / "solution/receipt.json")["outputs"]
            old = read(ROOT / "stack-results.json")["panels"][key]["outputs"]
            for role in ("original", "alternative0", "alternative1", "unscaled"):
                if outputs[role] != old["selected" if role == "unscaled" else role]:
                    raise ValueError(f"{key} historical prediction mismatch for {role}")
        print("verified", key, flush=True)
        return key, locks(folder)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frozen = dict(pool.map(lock, jobs))
    freeze(root / "frozen.json", dict(design=sha(root / "design.json"), locks=frozen))


def finish(root):
    design = read(root / "design.json")
    jobs = design["jobs"]
    lock = read(root / "frozen.json")
    if (design["sources"] != sources() or lock["design"] != sha(root / "design.json")
            or lock["locks"] != {k: locks(root / "runs" / k) for k in jobs}):
        raise ValueError("Changed study state")
    records = {}
    for key, info in jobs.items():
        folder = root / "runs" / key
        run = folder / "run"
        receipt, _ = solve.verify_receipt(run)
        task = sealed.task_from(info["contract"])
        if key in EXTERNAL:
            if ((run / "result.json").exists() or info["test"] != sha(folder / "test.parquet")
                    or info["answers"] != sha(root / "answers" / (key + ".parquet"))):
                raise ValueError("External test changed or internal reserve graded")
            record = read(folder / "official.json")
            train = record["train"]
            ids = record["predictions"]
            labels = np.asarray(record["labels"])
            truth = pd.read_parquet(root / "answers" / (key + ".parquet"))
            y = truth.label.to_numpy()
            path = folder
        else:
            solve.grade(run)
            ids = receipt["outputs"]
            train = len(pd.read_parquet(run / "public/train.parquet"))
            labels = np.asarray(read(run / "sealed/receipt.json")["class_order"])
            truth = pd.read_parquet(run / "private/targets.parquet")
            y = truth.target.to_numpy()
            path = run / "solution"
        values = {}
        for role, expected in ids.items():
            file = path / (role + ".parquet")
            if expected != sha(file):
                raise ValueError("Forecast hash changed")
            frame = pd.read_parquet(file)
            if not frame.index.equals(truth.index):
                raise ValueError("Changed row ids")
            p = frame.drop(columns="decision").to_numpy()
            if not frame.equals(solve.output_frame(task, labels, p, {}, truth.index)):
                raise ValueError("Changed class order")
            values[role] = p
        if not np.array_equal(values["unscaled"].argmax(1), values["selected"].argmax(1)):
            raise ValueError("Class decision drift")
        contrasts = {r: [r] for r in ARMS if r != "selected"}
        if key not in EXTERNAL:
            contrasts["codex"] = ["alternative0", "alternative1"]
        stats = diagnose.paired(task, y, labels, truth.unit.to_numpy(), values, contrasts, 1000,
                                103 if key in EXTERNAL else 102)
        budget = receipt["budget"]
        seconds = sum(budget[k][f]["seconds"] for k in ("original", "additional") for f in ("development", "refit"))
        records[key] = dict(study=info["study"], name=task.name, train=train, classes=len(labels), rows=len(y),
                            dropped_train=info.get("dropped_train"), units=stats["units"], draws=stats["valid"],
                            held=stats["comparisons"], fits=budget["attempts"], fit_seconds=seconds,
                            scores={r: score(task, y, v, labels) for r, v in values.items()},
                            accuracy={r: float(np.mean(y == labels[v.argmax(1)])) for r, v in values.items()},
                            calibration=receipt["averaged"]["calibration"], outputs=ids,
                            model=receipt["model"], run_lock=lock["locks"][key])
    freeze(root / "results.json", dict(sources=design["sources"], freeze=sha(root / "frozen.json"), panels=records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "predict", "grade"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--hide", type=Path, action="append", default=[])
    args = cli.parse_args()
    base = args.root.resolve()
    with threadpool_limits(limits=1):
        if args.action == "freeze":
            start(base, args.workers, args.hide)
        elif args.action == "predict":
            predict(base)
        else:
            finish(base)
