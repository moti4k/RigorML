"""Generate honest numeric regression forecasts for an existing Deep EDA layout.

Use only available numeric inputs. Column names follow the command line.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--features", nargs="+", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    rows = pd.read_csv(args.layout)
    if args.target in args.features or not np.array_equal(rows.position, np.arange(len(df))):
        parser.error("Use matching inputs and a separate target.")
    parts = []
    for split in [0, 1, 2, "check", "audit"]:
        fit = rows["fit_"+str(split)] == 1
        val = rows.fold == split if isinstance(split, int) else rows.phase == split
        if not fit.any() or not val.any() or (fit & val).any():
            parser.error("Invalid partition.")
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              ExtraTreesRegressor(n_estimators=40, min_samples_leaf=4, random_state=10, n_jobs=1))
        model.fit(df.loc[fit, args.features], df.loc[fit, args.target])
        y = model.predict(df.loc[val, args.features])
        parts.append(pd.DataFrame(dict(token=rows.loc[val, "token"], prediction=y)))
    pd.concat(parts).to_csv(args.out, mode="x", index=False)


if __name__ == "__main__":
    main()
