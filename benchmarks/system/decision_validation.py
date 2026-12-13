"""C96. Prepare distinct datasets and freeze base learners without revealing grades."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system import stability
from ml_system.fit_budget import sha
from ml_system.sealed import read, task_from
from ml_system.stability import freeze
from ml_system.task import make_splits

SPEC = Path(__file__).with_name("decision-c96.json")


def load(case, source, raw):
    name, key = case["name"], case["source"]
    path = raw / (key + Path(source["url"]).suffix)
    if not path.is_file():
        with urlopen(source["url"], timeout=60) as response:
            path.write_bytes(response.read())
    if sha(path) != source["sha256"]:
        raise ValueError(f"Unrecognized UCI release for {name}")
    task = dict(name=name, target="value", split="iid", metric=case["metric"])
    candidates = ["linear_onehot", "extra_trees_ordinal", "hist_ordinal"]
    if name == "youtube":
        with ZipFile(path) as archive:
            df = pd.concat([pd.read_csv(archive.open(entry), usecols=["CONTENT", "CLASS"]).assign(unit=i)
                            for i, entry in enumerate(sorted(archive.namelist())) if entry.startswith("Youtube")])
        df = df.rename(columns={"CLASS": "value", "CONTENT": "message"})
        normalized = df.message.str.casefold().str.split().str.join(" ")
        df = df[~normalized.duplicated(keep=False)]
        task.update(text="message")
        candidates = ["text_word", "text_char_stable", "text_word_char"]
    else:
        df = pd.read_csv(path)
        if name in {"default", "pulsar", "shop", "grid", "power"}:
            df = df.sample(n=4000, random_state=96)
        if name == "seoul":
            df["day"] = pd.to_datetime(df.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
            df["weekday"] = pd.to_datetime(df.day).dt.weekday
            df = df[["day", "Hour", "Seasons", "Holiday", "Functioning Day", "weekday", "Rented Bike Count"]]
            task.update(split="time", time="day", gap=1)
        elif name == "bikes":
            # Use only information available in advance. No contemporaneous weather or component counts.
            df = df[["dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "cnt"]]
            task.update(split="time", time="dteday", gap=1)
        elif name == "garment":
            df = df[["date", "quarter", "department", "day", "team", "targeted_productivity",
                     "smv", "no_of_workers", "actual_productivity"]].copy()
            df["date"] = pd.to_datetime(df.date, format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
            task.update(split="time", time="date", gap=1)
        drop = {"default": ["ID"], "glass": ["Id_number"], "shop": ["PageValues"],
                "grid": ["stab"], "student": ["G1", "G2"]}
        df = df.drop(columns=drop.get(name, []))
        df = df.rename(columns={df.columns[-1]: "value"})
        if name == "shop":
            df["value"] = df.value.astype(int)
        if name == "airfoil":
            df["unit"] = df.groupby(["attack-angle", "chord-length", "free-stream-velocity"]).ngroup()
        elif name == "absence":
            df = df.rename(columns={"ID": "unit"})
        elif name == "tictactoe":
            boards = df.iloc[:, :9].to_numpy().reshape(-1, 3, 3)
            df["unit"] = [min("".join(np.rot90(view, k).ravel()) for view in (b, b.T)
                              for k in range(4)) for b in boards]
        elif task["split"] == "iid":
            x = df.drop(columns="value")
            if x.duplicated().any():
                df["unit"] = x.groupby(list(x), dropna=False).ngroup()
    if "unit" in df:
        task.update(split="group", group="unit")
    return df, task, candidates


def train(root, workers):
    spec = read(SPEC)
    raw = root / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    jobs = {}
    for case in spec["cases"]:
        frame, task, candidates = load(case, spec["sources"][case["source"]], raw)
        key = case["name"]
        csv = root / f"{key}.csv"
        data = frame.to_csv(index=False, lineterminator="\n").encode()
        if not csv.exists():
            csv.write_bytes(data)
        if csv.read_bytes() != data:
            raise ValueError("CSV drift")
        folder = root / "runs" / key
        folder.mkdir(parents=True, exist_ok=True)
        seed, = spec["seeds"]
        search = dict(seed=seed, slots=3, finalists=3, policy="registered", candidates=candidates,
                      folds=3, minimum_gain=0.001, max_fits=12)
        contract = dict(task=task, search=search, protocol_sha256=sha(SPEC))
        header = task_from(contract)
        table = pd.read_csv(csv)
        header.validate(table)
        make_splits(table, header, seed)
        freeze(folder / "contract.json", contract)
        jobs[folder] = csv
    freeze(root / "design.json", dict(
        protocol=sha(SPEC), builder=sha(Path(__file__)), implementation=stability.sources(),
        datasets={f.name: [sha(f / "contract.json"), sha(csv)] for f, csv in jobs.items()}))

    def fit(folder):
        hide = {raw, *jobs, *jobs.values()} - {folder, jobs[folder]}
        stability.run(folder / "contract.json", jobs[folder], folder / "run", hide=hide, defer=True)
        print("frozen", folder.name, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit, jobs))
    freeze(root / "panel.json", {p.name: sha(p / "run/frozen.json") for p in jobs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    train(args.directory.resolve(), args.workers)
