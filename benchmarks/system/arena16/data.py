"""Small development tasks. Original data, license terms and data access stay with the providers."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from benchmarks.system.repair_data import series_frame
from ml_system.deep_eda.design import Contract, Design

HOME = Path(__file__).parent
SOURCES = json.loads((HOME / "sources.json").read_text())
SEEDS = (160, 1160)


def verify(raw, item, download):
    paths = []
    for name, metadata in item["files"].items():
        path = raw / name
        if not path.exists() and download:
            raw.mkdir(exist_ok=True, parents=True)
            with urlopen(metadata["url"], timeout=90) as stream:
                data = stream.read(55_000_000)
            if sha256(data).hexdigest() != metadata["sha256"]:
                raise ValueError(f"{name} download changed")
            with path.open("xb") as out:
                out.write(data)
        if sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"{name} hash mismatch")
        paths.append(path)
    return paths


def documents(name, path):
    if name == "trec":
        lines = path.read_text("latin1").splitlines()
        return pd.DataFrame([(s.split(":")[0], s.split(" ", 1)[1]) for s in lines], columns=["target", "text"])
    if name == "news":
        table = pd.read_csv(path, header=None)
        return pd.DataFrame(dict(text=table[1]+" "+table[2], target=table[0]))
    if name == "emotion":
        table = pd.read_csv(path, sep="\t", header=None, quoting=3, keep_default_na=False)
        table = table[table[1].isin(["0", "1", "2"])]
        return pd.DataFrame(dict(text=table[0], target=table[1]))
    with ZipFile(path) as z:
        if name == "sms":
            rows = [s.split("\t", 1) for s in z.read("SMSSpamCollection").decode().splitlines() if "\t" in s]
            return pd.DataFrame(rows, columns=["target", "text"])
        rows = [s.rsplit("\t", 1) for k in z.namelist() if k.endswith("_labelled.txt") and
                not k.startswith("__") for s in z.read(k).decode().splitlines() if "\t" in s]
        return pd.DataFrame(rows, columns=["text", "target"])


def ratings(path):
    # A slate contains already-rated movies. No order, user ID, popularity or future ratings as predictors.
    with ZipFile(path) as z:
        a = pd.read_csv(z.open("ml-latest-small/ratings.csv"))
        m = pd.read_csv(z.open("ml-latest-small/movies.csv"))
    m = pd.concat([m[["movieId"]], m.genres.str.get_dummies()], axis=1)
    data = a.sample(frac=1, random_state=16).groupby("userId").head(12)
    take = np.random.default_rng(16).choice(sorted(data.userId.unique()), 100, replace=False)
    subset = data[data.userId.isin(take)].merge(m, on="movieId", validate="many_to_one")
    return subset.drop(columns=["timestamp", "movieId"]).rename(columns={"rating": "target"})


def prepare(raw, name, seed=160, download=False):
    item = SOURCES[name]
    domain = item["domain"]
    path, *extra = verify(raw, item, download)
    options = dict(split="iid", task="classification", seed=seed)
    if domain in ("classification", "regression"):
        df = pd.read_csv(path, sep="\t")
        options.update(task=domain)
        domain = "table"
    elif domain == "text":
        df = documents(name, path)
    elif domain == "forecast":
        options.update(split="time", time="step", task="regression")
        y = pd.read_csv(path).iloc[:, -1]
        df = pd.DataFrame(dict(step=np.arange(len(y)), target=y, previous=y.shift(1), prior=y.shift(2),
                               quarter=y.shift(3), half=y.shift(6), year=y.shift(12))).dropna().tail(1200)
    elif domain == "waveform":
        with ZipFile(path) as z:
            table = series_frame(z, name+"_TRAIN")
        idx = np.linspace(0, table.shape[1]-2, 64, dtype=int)
        df = pd.DataFrame(table.iloc[:, idx].to_numpy(dtype=float), columns=[f"v{i:03}" for i in range(len(idx))])
        df["target"] = table.iloc[:, -1].to_numpy()
    elif domain == "image":
        x = np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=16).reshape(-1, 28, 28)
        y = np.frombuffer(gzip.decompress(extra[0].read_bytes()), np.uint8, offset=8)
        rows = np.random.default_rng(16).choice(len(y), 1200, replace=False)
        x = x[rows].reshape(-1, 14, 2, 14, 2).mean((2, 4))
        df = pd.DataFrame(x.reshape(-1, 196), columns=[f"p{i:03}" for i in range(196)])
        df["target"] = y[rows]
    elif domain == "ranking":
        df = ratings(path)
        options.update(task="regression", split="group", group="userId", metric="mae")
    else:
        raise ValueError(domain)
    if len(df) > 1200:
        df = df.sample(n=1200, random_state=16)
    return Design(df, Contract(target="target", **options)), domain
