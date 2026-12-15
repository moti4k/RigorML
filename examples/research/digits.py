"""Offline demo on actual handwritten digits bundled with scikit-learn."""

import sys
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_digits

if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels, target = load_digits(return_X_y=True)
    frame = pd.DataFrame(pixels, columns=[f"pixel{i:02d}" for i in range(pixels.shape[1])])
    frame["digit"] = target
    frame.to_csv(path, mode="x", index=False)
