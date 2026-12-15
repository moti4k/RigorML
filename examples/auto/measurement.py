"""Generate a small regression fixture without external data."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(mode=0o700, parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.standard_normal((1500, 6)), columns=list("abcdef"))
    x["y"] = x.a * x.b / (1 + x.a**2 + x.b**2) + 0.025 * rng.standard_normal(len(x))
    x.to_csv(dst / "input.csv", index=False, mode="x")
