"""Rolling seven-day risk from daily reference prices. The cutoff is an observation date."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from ml_system.auto.strategies import LENSES

REF = "f1a36afb962731c387bb03982758ab0103063da5"
DIGESTS = {
    "btc": "06495ff8e643432e6948b7b4686ce44fc106217287dabdc1b38351d9ddec46c3",
    "eth": "46b18f3df967405374b1f6ee8a3d11ee1b7a5b176ac9fb4342caf6bf8648f2cc",
}
BRIEF = """Solve two real weekly volatility forecasting tasks. Write one self-contained Python function
solve(task, X, y, Q) which returns finite NumPy shape (len(Q),) predictions. No markdown.
Task is 'btc' or 'eth'. In both cases each row contains only trailing daily log returns times 100,
first 56 columns own asset oldest to newest, then 56 same dates for the other. At close predict
natural log of the root mean square of the next 7 daily returns in the same units. Minimize RMSE.
All 2D inputs are dense numpy float arrays. y is 1D. Train has ~300 non-overlapping weekly targets in time
order and a later batch Q of unseen weeks. Fit only on X and y. No use of adjacent query rows or their
statistics even during inference. Small training population, long out of sample period. No market actions.
Write original deterministic numerical code in under 32 lines; Python 3.12 numpy scipy sklearn 1.7.
One CPU, 15 CPU seconds per asset including import, 3 GiB. No tools, internet, files, subprocesses,
introspection, dynamic execution, prints. 'method' names an assumption and test, in one sentence.
'source' includes imports and the whole function. Keep it short."""
HAR = "Corsi (2009), sections 1-2, models volatility over multiple horizons, daily, weekly and monthly. Only daily closes are provided here, so adapt it explicitly."
LIMITS = dict(
    calls=1, timeout=155, model="gpt-6.3-astra", effort="low", gross_tokens=24000
)
POLICY = """First nine separate sessions, all arms run once on each asset. No target competition or task writeups.
Development targets end 2023-01-01 to 2024-12-31. Initial reference is independent. Revisit
the worst valid strategy by mean paired log-RMSE difference vs independent, using one call to change
its assumption and a separate matched call to refine the same premise. Both see development only.
Freeze all programs, check scores, and the lowest average development RMSE candidate before grading.
Refit with development, score weekly targets ending 2025-01-01 to 2026-05-23. Report signed paired
differences by asset and total cost. Same dates are shared, so these are not independent replications."""


def brief(name):
    hint = {
        "evidence": HAR,
        "reproduction": HAR,
        "evolution": "Parents to try: persistence of last week risk and a long history volatility regression.",
        "failure": "Measure residuals of trailing week persistence using training examples only.",
    }
    return BRIEF + "\n" + LENSES[name] + " " + hint.get(name, "")


def data(root):
    columns = []
    for symbol, digest in DIGESTS.items():
        raw = Path(root) / (symbol + ".csv")
        if hashlib.sha256(raw.read_bytes()).hexdigest() != digest:
            raise ValueError("Snapshot mismatch")
        series = pd.read_csv(raw, index_col="time", usecols=["time", "PriceUSD"]).loc[
            "2017-01-01":"2026-05-23", "PriceUSD"
        ]
        if (
            not pd.to_datetime(series.index).equals(
                pd.date_range("2017-01-01", "2026-05-23")
            )
            or not ((series > 0) & np.isfinite(series)).all()
        ):
            raise ValueError("Incomplete history")
        columns.append(series)
    return pd.concat(columns, axis=1)


def windows(raw, name):
    returns = np.diff(np.log(raw.to_numpy()), axis=0) * 100
    if name == "eth":
        returns = returns[:, ::-1]
    ends = np.arange(63, len(raw), 7)
    days = raw.index.to_numpy()[ends]
    x = np.array([returns[i - 63 : i - 7].T.flatten() for i in ends])
    y = np.array([np.log(np.mean(returns[i - 7 : i, 0] ** 2) ** 0.5) for i in ends])
    return x, y, days
