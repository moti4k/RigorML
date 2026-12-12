"""C81 source preparation and replay. No test labels in fitting or prediction."""
import argparse
from io import StringIO
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io.arff import loadarff
from sklearn import datasets
from sklearn.datasets import _twenty_newsgroups as news

from ml_system import classify as c, probability as prob, probability_guard as guard, workflow
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "probability-transfer-c81.json"
MODULE = "benchmarks.system.probability_transfer"


def sources(root):
    folder = Path(datasets.__file__).parent / "data"
    return {k: (folder if k in ("digits.csv.gz", "wine_data.csv") else root/"raw")/k
            for k in read(CONTRACT)["sources"]}


def numbers(source, name):
    if name == "beans":
        with ZipFile(source["beans.zip"]) as archive:
            rows, _ = loadarff(StringIO(archive.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode()))
        frame = pd.DataFrame(rows)
        y = frame.pop("Class").str.decode("ascii")
        x = frame.to_numpy(dtype=float)
    else:
        loader = {"digits": datasets.load_digits, "wine": datasets.load_wine}[name]
        x, y = loader(return_X_y=True)
    data = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    groups = c.groups_for(data, {}, x)
    _, _, test = prob.partition(np.unique(y, return_inverse=True)[1], groups, read(CONTRACT)["outer_seed"])
    data["label"] = y
    data["id"] = np.arange(len(data)).astype(str)
    return data.drop(index=test), data.iloc[test], 0


def documents(source):
    raw = {"trec": [], "news-rec": [], "news-sci": []}
    for split, filename in (("train", "train_5500.label"), ("test", "TREC_10.label")):
        for line in source[filename].read_bytes().decode("latin1").split("\n"):
            if line.strip():
                category, text = line.split(" ", 1)
                raw["trec"].append((split, text.strip(), category.split(":")[0]))
    with tarfile.open(source["20news-bydate.tar.gz"], "r:gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            folder, topic, _ = item.name.split("/")
            panel = "news-" + topic.split(".")[0]
            if panel not in raw:
                continue
            text = archive.extractfile(item).read().decode("latin1")
            text = news.strip_newsgroup_quoting(news.strip_newsgroup_footer(news.strip_newsgroup_header(text)))
            raw[panel].append((folder.split("-")[-1], text.strip(), topic))
    for name, rows in raw.items():
        frame = pd.DataFrame(rows, columns=["split", "text", "label"])
        split = frame.pop("split")
        if set(split) != {"train", "test"}:
            raise ValueError("Unexpected document split")
        frame["id"] = np.arange(len(frame)).astype(str)
        units = pd.Series(c.groups_for(frame, {"text": "text"}, None))
        train = (split == "train") & (units != "")
        test = (split == "test") & (units != "") & ~units.isin(units[train])
        yield name, (frame[train], frame[test], int(len(frame)-train.sum()-test.sum()))


def save(path, data, check=False):
    if not check and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    if path.read_bytes() != data:
        raise ValueError(f"Different content at {path.name}")


def prepare(root):
    source = sources(root)
    plan = read(CONTRACT)
    if {k: sha(path) for k, path in source.items()} != plan["sources"]:
        raise ValueError("Unexpected source digest")
    if plan["base_share"] != guard.SHARE:
        raise ValueError("Changed minimum probability share")
    config = {}
    panels = {k: numbers(source, k) for k in plan["numeric"]}
    panels.update(dict(documents(source)))
    if list(panels) != plan["numeric"] + plan["text"]:
        raise ValueError("Unexpected tasks")
    for name, (train, test, dropped) in panels.items():
        if set(train.label) != set(test.label) or not set(train.id).isdisjoint(test.id):
            raise ValueError("Missing classes or repeated IDs")
        if "text" in test:
            features = dict(text="text")
        else:
            features = dict(numeric=list(train.drop(columns=["label", "id"])))
        spec = dict(id="id", target="label", max_fits=plan["max_fits"], seeds=plan["seeds"], **features)
        for key, frame in (("train", train), ("test", test.drop(columns="label")),
                           ("answers", test[["id", "label"]])):
            save(root/"data"/key/(name+".csv"), frame.to_csv(index=False).encode())
        config[name] = dict(spec=spec, dropped=dropped, train=len(train), test=len(test))
    pin(root/"design.json", dict(cases=config, protocol=sha(CONTRACT), source=sha(Path(__file__)),
                                 inputs=files_at(root/"data"), guard=sha(Path(guard.__file__)),
                                 implementation=c.implementation()))


def worker(action, root):
    design = read(root/"design.json")
    for name, info in design["cases"].items():
        run = root/"runs"/name
        if action == "train":
            summary = c.fit(run, info["spec"], root/"data/train"/(name+".csv"))
            print(name, info["train"], info["test"], summary["budget"]["attempts"], flush=True)
            continue
        key, ids, classes, predictions = c.predict_all(run, root/"data/test"/(name+".csv"))
        for arm, p in guard.alternatives(predictions).items():
            data = c.submission(key, ids, classes, p).to_csv(index=False).encode()
            save(root/"forecasts"/name/(arm+".csv"), data, check=action == "check")


def snapshot(root):
    design = read(root/"design.json")
    if (design["protocol"] != sha(CONTRACT) or design["source"] != sha(Path(__file__))
            or design["guard"] != sha(Path(guard.__file__)) or design["inputs"] != files_at(root/"data")
            or design["implementation"] != c.implementation()):
        raise ValueError("Trial changed")
    runs = {}
    for name, info in design["cases"].items():
        plan, selection, fits = c.load(root/"runs"/name)
        if (plan["spec"] != info["spec"] or plan["training_sha256"] != design["inputs"][f"train/{name}.csv"]
                or not plan["shared"] or fits["budget"]["attempts"] != info["spec"]["max_fits"]):
            raise ValueError("Registration mismatch")
        runs[name] = dict(selection=selection, budget=fits["budget"], freeze=sha(root/"runs"/name/"freeze.json"),
                          forecasts=files_at(root/"forecasts"/name))
    return dict(design=design, runs=runs)


def freeze(root):
    if sys.platform != "darwin":
        raise RuntimeError("The study driver requires the macOS sandbox")
    prepare(root)
    if (root/"grades.json").exists() and not (root/"frozen.json").exists():
        raise ValueError("Missing pre-grade freeze")
    hidden = [*sources(root).values(), root/"data/answers", root/"grades.json",
              HERE/"probability-transfer-results-c81.json", HERE.parents[1]/"experiments"]
    for phase in ("train", "predict", "check"):
        hide = root/"data"/("test" if phase == "train" else "train")
        prefix = workflow.sandbox_command([*hidden, hide])
        workflow.command(["-c", workflow.ISOLATION_PROBE, *sources(root).values(),
                          *hide.glob("*.csv"), *(root/"data/answers").glob("*.csv")], prefix=prefix)
        workflow.command(["-m", MODULE, phase, root], prefix=prefix)
    pin(root/"frozen.json", snapshot(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "train", "predict", "check"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.root.resolve())
    else:
        worker(args.action, args.root.resolve())
