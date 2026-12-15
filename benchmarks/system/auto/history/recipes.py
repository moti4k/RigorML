"""One private training view per split. Candidate functions see no query labels."""

import json
from pathlib import Path
from time import process_time, monotonic
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto.seal import sha

HERE = Path(__file__).parent
FILES = json.loads((HERE / "data.json").read_bytes())
TARGETS = {
    "372": "class", "602": "Class", "697": "Target", "329": "Class", "336": "class",
    "563": "Churn", "571": "Category", "863": "RiskLevel", "572": "Bankrupt?",
    "519": "death_event", "292": "Region", "936": "Number_of_Doctors_Visited",
    "198": None, "451": "Classification",
}
DROP = {"519": ["time"], "571": ["ID"], "563": ["Status", "Customer Value"]}
ORDER = ["histogram", "forest", "radial"]
SEEDS = (181, 739)


def dataset(folder, name, fetch=False):
    spec = FILES[name]
    path = folder / spec["file"]
    if fetch and not path.exists():
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        with urlopen(spec["source"], timeout=180) as stream:
            raw = stream.read(32_000_000)
        from hashlib import sha256
        if sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError(f"{name} download changed")
        with path.open("xb") as out:
            out.write(raw)
    if sha(path) != spec["sha256"]:
        raise ValueError(f"{name} data changed")
    frame = pd.read_csv(path, sep="," if name in TARGETS else "\t", na_values=["?"])
    frame.columns = frame.columns.str.strip()
    for col in frame.select_dtypes(exclude="number"):
        frame[col] = frame[col].str.strip().replace({"?": np.nan, "": np.nan})
    if name == "198":
        labels = frame.iloc[:, -7:]
        if not (labels.isin([0, 1]).all().all() and (labels.sum(axis=1) == 1).all()):
            raise ValueError("Expected one fault label per observation")
        frame = frame.drop(columns=labels.columns).assign(target=labels.idxmax(axis=1))
    else:
        frame = frame.rename(columns={TARGETS.get(name, "target"): "target"})
    if name == "697":
        frame = frame.drop(columns=[c for c in frame if c.startswith("Curricular units")])
    return frame.drop(columns=DROP.get(name, []))


def card(name, seed, trials):
    return dict(
        goal="Compare second-fit choices for class probabilities",
        unit="one record with duplicate predictors grouped",
        family="uci-" + name if name in TARGETS else name,
        known_at="Static benchmark inputs only",
        data_origin=FILES[name]["source"],
        failure_cost="Excess held log loss",
        purpose="competition", domain="table", trials=trials, seconds=120,
        contract=dict(target="target", task="classification", metric="log_loss", split="iid", seed=seed),
    )


def fit(exchange, name, seed):
    start, cpu = monotonic(), process_time()
    frame = pd.read_csv(exchange / "fit.csv")
    x = frame.drop(columns="target")
    query = pd.read_csv(exchange / "query.csv")
    schema = json.loads((exchange / "schema.json").read_bytes())
    numeric = list(x.select_dtypes(include="number"))
    categorical = sorted(set(x) - set(numeric))
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("labels", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    logit = LogisticRegression(max_iter=1000, random_state=seed)
    model = {
        "native": logit,
        "histogram": HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=seed),
        "forest": ExtraTreesClassifier(n_estimators=160, random_state=seed, n_jobs=1),
        "radial": make_pipeline(
            Nystroem(n_components=min(160, len(frame)), random_state=seed), logit
        ),
    }[name]
    pipe = make_pipeline(prep, model)
    with threadpool_limits(1):
        pipe.fit(x, frame["target"])
        pred = pipe.predict_proba(query.drop(columns="token"))
    if pipe.classes_.tolist() != schema["labels"]:
        raise ValueError("Unexpected class order")
    # Identical small probability floor on every fit, including the tree ensemble.
    pred = np.maximum(pred, 1e-6)
    pred /= pred.sum(axis=1, keepdims=True)
    table = pd.DataFrame(pred, columns=schema["columns"][1:])
    table.insert(0, "token", query["token"])
    path = exchange.parent / (name + ".csv")
    table.to_csv(path, mode="x", index=False)
    return dict(cpu=process_time() - cpu, seconds=monotonic() - start, forecast=sha(path))
