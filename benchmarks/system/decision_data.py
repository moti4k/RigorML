"""Build the C95 signal panel. No grading or agent calls in this phase."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from ml_system import stability
from ml_system.fit_budget import sha
from ml_system.sealed import read, task_from
from ml_system.stability import freeze
from ml_system.task import make_splits

SPEC = Path(__file__).with_name("decision-c95.json")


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
    if case["family"] == "text":
        candidates = ["text_word", "text_char_stable", "text_word_char"]
        member = ("SMSSpamCollection" if key == "228" else
                  f"sentiment labelled sentences/{name}_labelled.txt")
        with ZipFile(path) as archive:
            lines = archive.read(member).decode("utf-8").replace("\r\n", "\n").split("\n")
        records = [line.split("\t", 1)[::-1] if key == "228" else line.rsplit("\t", 1)
                   for line in lines if line.strip()]
        df = pd.DataFrame(records, columns=["message", "value"])
        df["unit"] = df.message.str.casefold().str.split().str.join(" ").factorize()[0]
        task.update(text="message")
    else:
        df = pd.read_csv(path, na_values=["?"])
        if name in {"magic", "bank"}:
            df = df.sample(n=5000, random_state=95)
        if name == "bank":
            df = df.drop(columns="duration")  # unavailable until the call ends
        if name == "efficiency":
            task.update(target=["Y1", "Y2"])
            candidates = ["extra_trees_independent", "extra_trees_ordinal", "hist_ordinal"]
            df["unit"] = df["X1"]  # all variants of a building shape stay together
        elif name == "appliances":
            df = df.sort_values("date").reset_index(drop=True)
            stamp = pd.to_datetime(df.date, format="%Y-%m-%d%H:%M:%S")
            if not stamp.diff().dropna().eq(pd.Timedelta(minutes=10)).all():
                raise ValueError("Incomplete history")
            df["value"] = df.Appliances.shift(-6)
            df["date"] = stamp.dt.strftime("%Y-%m-%d")
            df = df.iloc[:-6:6].drop(columns=["rv1", "rv2"])
            task.update(time="date", split="time", gap=1)
        else:
            df = df.rename(columns={df.columns[-1]: "value"})
            if name in {"estate", "mpg"}:
                df = df.drop(columns="No" if name == "estate" else "car_name")
                task.update(split="time", time="X1 transaction date" if name == "estate" else "model_year")
            else:
                x = df.drop(columns="value")
                if name == "concrete":
                    x = x.drop(columns="Age")  # the same mix can be measured at different ages
                if x.duplicated().any():
                    df["unit"] = x.groupby(list(x), dropna=False).ngroup()
    if "unit" in df:
        task.update(split="group", group="unit")
    return df, task, candidates


def jobs(root):
    spec = read(SPEC)
    raw = root / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    for case in spec["cases"]:
        frame, task, candidates = load(case, spec["sources"][case["source"]], raw)
        path = root / (case["name"] + ".csv")
        content = frame.to_csv(index=False, lineterminator="\n").encode()
        if not path.exists():
            path.write_bytes(content)
        if path.read_bytes() != content:
            raise ValueError(f"Changed table {path.name}")
        for seed in spec["seeds"][:1 if task["split"] == "time" else 2]:
            search = dict(seed=seed, slots=3, finalists=3, policy="registered", candidates=candidates,
                          folds=3, minimum_gain=0.001, max_fits=12)
            folder = root / "runs" / f'{case["name"]}-{seed}'
            folder.mkdir(exist_ok=True, parents=True)
            contract = dict(task=task, search=search, protocol_sha256=sha(SPEC))
            header = task_from(contract)
            header.validate(frame)
            make_splits(frame, header, seed)
            freeze(folder / "contract.json", contract)
            yield folder, path


def train(root, workers):
    panels = dict(jobs(root))
    freeze(root / "design.json", dict(
        protocol=sha(SPEC), builder=sha(Path(__file__)), implementation=stability.sources(),
        datasets={f.name: [sha(f / "contract.json"), sha(csv)] for f, csv in panels.items()}))

    def fit(folder):
        hide = {root / "raw", *(f for f in panels if f != folder), *set(panels.values())} - {panels[folder]}
        stability.run(folder / "contract.json", panels[folder], folder / "run", hide=hide, defer=True)
        print("frozen", folder.name, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit, panels))
    freeze(root / "panel.json", {p.name: sha(p / "run/frozen.json") for p in panels})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    train(args.directory.resolve(), args.workers)
