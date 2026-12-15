"""One original classifier and one independent nonlinear alternative on the same images."""

from pathlib import Path
import json
import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from ml_system.auto import open_search, research


def fit(exchange, name, model):
    train, query = [pd.read_csv(exchange / (k + ".csv")) for k in ("fit", "query")]
    schema = json.loads((exchange / "schema.json").read_bytes())
    # Intensities are in [0,16]. Use the documented scale, without fitting to query images.
    x = train.drop(columns="digit").to_numpy() / 16
    z = query.drop(columns="token").to_numpy() / 16
    model.fit(x, train.digit.to_numpy())
    if model.classes_.tolist() != schema["labels"]:
        raise ValueError("Check class order")
    path = exchange.parent / (name + ".csv")
    pred = pd.DataFrame(model.predict_proba(z), columns=schema["columns"][1:])
    pd.concat([query[["token"]], pred], axis=1).to_csv(path, index=False, mode="x")
    return (name, Path(__file__), path)


def run(data, root):
    card = json.loads(Path(__file__).with_name("digits.json").read_bytes())
    exchange = root / "exchange"
    study = root / "study"
    open_search.export(exchange, data, card)
    entries = [fit(exchange, "native", LogisticRegression(max_iter=1000))]
    start = research.start(study, data, card, entries[0])
    ideas = dict(
        margin=dict(
            strategy="geometry",
            change="Compare a radial kernel with a linear decision boundary",
            reject="No supported reduction of log loss at the fixed screen",
        )
    )
    entries.append(fit(exchange, "margin", SVC(C=4, probability=True, random_state=181)))
    develop = research.develop(study, data, start["receipt"], entries, ideas)
    result = research.audit(study, data, develop["receipt"], entries)
    return dict(plan=start["receipt"], decision=develop["receipt"], **result)


if __name__ == "__main__":
    print(json.dumps(run(*map(Path, sys.argv[1:])), indent=2))
