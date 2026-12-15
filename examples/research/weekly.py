"""Reproducible, offline rolling risk study. Provide original Coin Metrics CSVs outside the checkout."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_system.auto import research, open_search
from ml_system.auto.seal import load, save, sha
from ml_system import fieldwork

INPUTS = {
    "ltc": "a47defa0eae5c5e39b7f4b4392a309d32daffb271f4cfd8e5d2c915dcc009a6e",
    "xrp": "251ed578003a742e42e3fb239af5c765903384b4cc42fee6b3872be8a5b0b568",
    "doge": "ab756a42b9c1560dfdba6b1da20eb9a11e6e7263e3df53a7f85ddc45b5b3e0a1",
}
CARD = dict(
    goal="Predict next week log RMS of daily returns, with asymmetric volatility and multiple time scales",
    family="coinmetrics-weekly",
    unit="one asset-week",
    known_at="daily close before the next seven days",
    data_origin="Coin Metrics historical PriceUSD, f1a36afb962731c387bb03982758ab0103063da5",
    failure_cost="Large errors in high risk weeks",
    domain="forecast",
    purpose="research",
    seconds=30,
    trials=3,
    contract=dict(
        target="response",
        task="regression",
        metric="rmse",
        split="time",
        time="asof",
        series="asset",
        gap=1,
        margin=0.005,
    ),
)


def panel(folder):
    samples = []
    for asset, expected in INPUTS.items():
        path = folder / (asset + ".csv")
        if sha(path) != expected:
            raise ValueError("CSV snapshot mismatch")
        prices = pd.read_csv(path, index_col="time", usecols=["time", "PriceUSD"]).loc[
            "2017-01-01":"2026-05-23", "PriceUSD"
        ]
        if (
            not pd.to_datetime(prices.index).equals(pd.date_range("2017-01-01", "2026-05-23"))
            or not ((prices > 0) & np.isfinite(prices)).all()
        ):
            raise ValueError("Incomplete history")
        ret = 100 * np.diff(np.log(prices))
        for t in range(56, len(ret) - 6, 7):
            future = ret[t : t + 7]
            row = dict(asof=prices.index[t], asset=asset, response=np.log(np.sqrt(np.mean(future**2))))
            for h in (1, 7, 28, 56):
                x = ret[t - h : t]
                row[f"risk_{h}"] = np.log(0.01 + np.sqrt(np.mean(x * x)))
                if h in (7, 28):
                    # Signed share is bounded. This is a daily-return proxy for asymmetry.
                    row[f"down_{h}"] = np.minimum(x, 0).dot(np.minimum(x, 0)) / (0.0001 + x.dot(x))
            samples.append(row)
    return pd.DataFrame(samples).sort_values(["asof", "asset"]).reset_index(drop=True)


def forecast(exchange, out, fields):
    # The model builder has access only to the exported inputs.
    fit, query = [pd.read_csv(exchange / (p + ".csv")) for p in ("fit", "query")]
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(fit[fields], fit.response)
    query[["token"]].assign(prediction=model.predict(query[fields])).to_csv(out, mode="x", index=False)


def review(root):
    fieldwork.start(root, fieldwork.plan("volatility prediction", domain="series", mode="offline"))
    for origin, link, loc, finding, test in [
        (
            "Corsi 2009",
            "https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf",
            "sections 1 and 2, HAR-RV",
            "Combine lagged activity across horizons.",
            "Add daily and longer windows at fixed regularization.",
        ),
        (
            "Patton and Sheppard 2015",
            "https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf",
            "p. 685, signed decomposition",
            "Upside and downside variation may have different persistence.",
            "Compare the same estimator with two backward downside shares.",
        ),
    ]:
        fieldwork.record(
            root,
            dict(
                channel="papers",
                status="primary",
                url=link,
                origin=origin,
                locator=loc,
                finding=finding,
                test=test,
                limit="Daily asset closes differ from intraday realized variation. Confirm on later weeks.",
            ),
        )
    return root, fieldwork.audit(root)["digest"]


def study(data, root):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = root / "panel.csv"
    panel(data).to_csv(source, index=False)
    exchange = root / "exchange"
    open_search.export(exchange, source, CARD)
    run = root / "study"
    entries = []

    def add(name, cols):
        out = root / (name + ".csv")
        forecast(exchange, out, cols)
        entries.append((name, Path(__file__), out))

    cols = ["risk_7"]
    add("weekly", cols)
    control = save(root / "baseline.json", dict(code=sha(__file__), forecast=sha(entries[0][2])))
    start = research.start(run, source, CARD, entries[0], field=review(root / "field"))
    plan = load(run / "plan.json", start["receipt"])["context"]
    refs = plan["readings"]
    more = cols + ["risk_1", "risk_28", "risk_56"]
    add("multi", more)
    ideas = dict(
        multi=dict(
            strategy="reproduction",
            change="Add time scales to weekly risk",
            sources=[refs[0]["id"]],
            reject="No improvement over the single scale at the fixed screen",
        )
    )
    first = research.develop(run, source, start["receipt"], entries, ideas)
    add("asymmetric", more + ["down_7", "down_28"])
    ideas["asymmetric"] = dict(
        strategy="mathematics",
        change="Condition on negative variation at two horizons",
        sources=[refs[1]["id"]],
        reject="Cannot improve on the same features without downside shares",
        response="Check whether downside share explains remaining errors across time blocks. "
        + first["errors"]["acquisition_test"],
    )
    second = research.develop(run, source, first["receipt"], entries, ideas)
    final = research.audit(run, source, second["receipt"], entries)
    report = load(run / "final.json", final["report"])
    # The audit is closed. All later descriptions are diagnostic.
    return dict(
        control=control,
        stages=[start["receipt"], first["receipt"], second["receipt"]],
        check=second["check"],
        result=final,
        diagnostic=report["diagnostic"],
        feedback=first["errors"],
    )


if __name__ == "__main__":
    print(json.dumps(study(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
