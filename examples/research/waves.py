"""An offline, adaptive example. Supply the CSV from examples/research/digits.py."""

import json
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from examples.research.classify import fit
from ml_system import fieldwork
from ml_system.auto import open_search, research
from ml_system.auto.seal import save, sha
from ml_system.auto.waves import Waves


def proposals():
    return {
        "half": ("linear", LogisticRegression(C=0.5, max_iter=1000)),
        "quarter": ("linear", LogisticRegression(C=0.25, max_iter=1000)),
        "eighth": ("linear", LogisticRegression(C=0.125, max_iter=1000)),
        "radial4": ("geometry", SVC(C=4, probability=True, random_state=181)),
        "radial2": ("geometry", SVC(C=2, probability=True, random_state=181)),
        "radial1": ("geometry", SVC(C=1, probability=True, random_state=181)),
        "leaf1": (
            "partition",
            RandomForestClassifier(n_estimators=200, random_state=181, n_jobs=1),
        ),
        "leaf2": (
            "partition",
            RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, random_state=181, n_jobs=1
            ),
        ),
    }


def reading(folder):
    fieldwork.start(folder, fieldwork.plan("SVC probability estimates", mode="offline"))
    row = dict(
        channel="code",
        origin="sklearn-svc-1.7.2",
        status="primary",
        url="https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/svm/_classes.py#L679-L682",
        locator="SVC probability, lines 679–682",
        finding="The probability option adds internal cross-validation and can change the winning class.",
        limit="This documents an implementation cost. It gives no accuracy estimate here.",
        test="Measure total fitting time including calibration and score the probabilities directly.",
    )
    fieldwork.record(folder, row)
    return (folder, fieldwork.audit(folder)["digest"]), "read:" + fieldwork.checksum(
        row
    )


def solve(data, root):
    start = monotonic()
    card = json.loads(Path(__file__).with_name("digits.json").read_bytes())
    card["trials"] = 9
    deadline = start + card["seconds"]
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    exchange = root / "exchange"
    study = root / "study"
    open_search.export(exchange, data, card)
    options = proposals()
    policy = Waves()
    models = {"native": LogisticRegression(max_iter=1000)}
    entries = [fit(exchange, "native", models["native"])]
    # fit() uses unit-scaled pixels. Pin this driver as well as that helper.
    save(
        root / "protocol.json",
        dict(
            driver=sha(__file__),
            helper=sha(entries[0][1]),
            policy=sha(sys.modules[Waves.__module__].__file__),
            seed=181,
            sklearn=sklearn.__version__,
            reserve=60,
            options={k: [f, repr(m)] for k, (f, m) in options.items()},
        ),
    )
    field, reference = reading(root / "reading")
    plan = research.start(study, data, card, entries[0], field=field)
    receipt = plan["receipt"]
    current = "native"
    ideas = {}
    while len(entries) < card["trials"] and monotonic() < deadline - 60:
        picked = policy.choose((name, f) for name, (f, _) in options.items())
        if picked is None:
            break
        name, family = picked
        model = models[name] = options[name][1]
        ideas[name] = dict(
            strategy=family,
            change=repr(model),
            reject="Fails the supported log loss reduction screen against the control",
            response=(
                policy.history[-1]
                if policy.history
                else "Check excess variance in the linear fit"
            ),
            sources=[reference] if family == "geometry" else [],
        )
        save(root / (name + "-proposal.json"), ideas[name])
        tick = monotonic()
        entries.append(fit(exchange, name, model))
        fit_seconds = monotonic() - tick
        result = research.develop(study, data, receipt, entries, ideas)
        event = policy.observe(name, family, current, result)
        current = result["selected"]
        receipt = result["receipt"]
        save(
            root / (name + "-decision.json"),
            dict(
                event=event,
                receipt=receipt,
                fit_and_predict=fit_seconds,
                elapsed=monotonic() - start,
            ),
        )

    if not policy.history:
        raise TimeoutError("No development round completed")
    query = pd.read_csv(exchange / "query.csv").drop(columns="token")
    pixels = query.to_numpy()
    # Bundle the fixed intensity scale so deployment takes raw pixels.
    scaler = MinMaxScaler().fit(np.array([[0.0] * 64, [16.0] * 64]))
    model = make_pipeline(scaler, models[current])
    artifact = pickle.dumps(model, protocol=5)
    # Deserialize only the bytes just created by this process, never an incoming file.
    restored = pickle.loads(artifact)
    expected = pd.read_csv(
        root / (current + ".csv"), float_precision="round_trip"
    ).drop(columns="token")
    actual = restored.predict_proba(pixels)
    if not np.array_equal(expected.to_numpy(), actual):
        raise ValueError("Delivery changed predictions")
    path = root / "model.pkl"
    path.write_bytes(artifact)
    frozen = save(
        root / "delivery.json",
        dict(
            model=sha(path),
            selected=current,
            study=receipt,
            protocol=sha(root / "protocol.json"),
            columns=list(query),
            labels=restored.classes_.tolist(),
            parity_rows=len(actual),
            history=policy.history,
        ),
    )
    if monotonic() >= deadline:
        raise TimeoutError("Late delivery. Audit remains closed")
    audit = research.audit(study, data, receipt, entries)
    if (
        audit["selected"] != current
        or sha(root / "delivery.json") != frozen
        or path.read_bytes() != artifact
    ):
        raise ValueError("Delivery changed")
    result = dict(
        delivery=frozen,
        elapsed=monotonic() - start,
        history=policy.history,
        audit=audit,
    )
    if monotonic() >= deadline:
        raise TimeoutError("Late audit")
    save(root / "result.json", result)
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(solve(*map(Path, sys.argv[1:])), indent=2))
