"""Create the two local CSV files used in the five-minute walk-through."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def example():
    rng = np.random.default_rng(16)
    batch = np.repeat(np.arange(480), 4)
    a, b = rng.normal(size=(2, len(batch)))
    logits = -2.7+.3*a+1.9*a*b+.35*rng.normal(size=480)[batch]
    return pd.DataFrame(dict(batch=batch, voltage=a, current=b, defect=rng.binomial(1, 1/(1+np.exp(-logits)))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(exist_ok=True, parents=True)
    data = example()
    data.iloc[:-80].to_csv(folder/"train.csv", index=False, mode="x")
    data.iloc[-80:].drop(columns="defect").to_csv(folder/"query.csv", index=False, mode="x")
