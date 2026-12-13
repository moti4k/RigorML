"""Reproduce the C111 offline diagnostic from local, unmodified level-one LOBSTER sample ZIPs."""
from pathlib import Path
import sys
from zipfile import ZipFile

import pandas as pd

from ml_system.fit_budget import sha
from ml_system.microstudy import study
from ml_system.sealed import write


def run(root):
    results = {}
    for symbol in ("AAPL", "AMZN", "GOOG", "INTC", "MSFT"):
        path = root / (symbol + ".zip")
        prefix = f"{symbol}_2012-06-21_34200000_57600000_"
        with ZipFile(path) as z:
            messages = pd.read_csv(z.open(prefix+"message_1.csv"), header=None, usecols=[0, 1])
            quotes = pd.read_csv(z.open(prefix+"orderbook_1.csv"), header=None,
                                 names=["ask", "ask_size", "bid", "bid_size"])
        if len(quotes) != len(messages) or messages[1].eq(7).any():
            raise ValueError("Separate trading halts or reconcile messages first")
        quotes["seconds"] = messages[0]
        quotes[["ask", "bid"]] /= 10000.
        results[symbol] = dict(sha256=sha(path), events=len(quotes),
                               scenarios=[study(quotes, delay=d, start=34200., end=57600.) for d in (.1, .5)])
    return results


if __name__ == "__main__":
    write(Path(sys.argv[2]), run(Path(sys.argv[1])))
