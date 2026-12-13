"""Reproduce the reviewed November comparisons with the published, fixed model sources."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from . import flow_control, flow_research, flow_ablation
from ml_system.challenge_policy import confirm, contract, partition
from ml_system.fit_budget import sha
from ml_system.sealed import read, write


def evaluate(folder):
    expected = read(Path(__file__).with_name("flow-november-sources.json"))
    if sha(folder/"grid.csv") != expected["csv"]:
        raise ValueError("Changed CSV")
    df = pd.read_csv(folder/"grid.csv")
    cfg = contract(read(folder/"config.json"),df)
    parts, folds = partition(df,cfg)
    fit = df.iloc[parts["dev"]]
    with tempfile.TemporaryDirectory() as work:
        fit.to_parquet(Path(work)/"dev.parquet",index=False)
        write(Path(work)/"folds.json",folds)
        development = flow_ablation.dev_loss(Path(work))
    cols = cfg["task"]["features"]
    models = [m.fit(fit[cols],fit.buy.to_numpy(),metric="log_loss",seed=cfg["seed"])
              for m in (flow_control,flow_research)]
    result = dict(development=development)
    for role in ("confirm","audit"):
        test = df.iloc[parts[role]].reset_index(drop=True)
        a,b = [model.predict_proba(test[cols]) for model in models]
        final = (a+b)*.5
        evidence = confirm(cfg,test,np.array([0,1]),a,final)["evidence"]
        result[role] = dict(rows=len(test), control=log_loss(test.buy,a), candidate=log_loss(test.buy,final),
                            paired=evidence["comparisons"]["control"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    write(args.output,evaluate(args.folder))
