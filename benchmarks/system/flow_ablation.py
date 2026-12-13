"""Run a mechanism ablation using only the frozen development folds of the November study."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system.fit_budget import sha
from ml_system.sealed import read, write
from . import flow_analogy, flow_control, flow_research


def dev_loss(root):
    data = pd.read_parquet(root/"dev.parquet")
    folds = read(root/"folds.json")
    x = data.drop(columns=["decision","label_end","buy"])
    y = data.buy.to_numpy()
    results = {}
    alternatives = dict(control=flow_control.fit, research=flow_research.fit,
                        adaptive=flow_analogy.fit, static=flow_analogy.fit_static)
    for name, fit in alternatives.items():
        scores = []
        for train,test in folds:
            if data.label_end.iloc[train].max() >= data.decision.iloc[test].min():
                raise ValueError("Invalid training cutoff")
            model = fit(x.iloc[train],y[train],metric="log_loss",seed=113)
            pred = model.predict_proba(x.iloc[test])
            if not np.array_equal(model.classes_,[0,1]) or not np.isfinite(pred).all():
                raise ValueError("Invalid probability estimates")
            scores.append(-np.log(np.clip(pred[np.arange(len(test)),y[test]],1e-15,1)))
        results[name] = dict(folds=[float(s.mean()) for s in scores],
                             pooled=float(np.concatenate(scores).mean()),rows=sum(map(len,scores)))
    return results


def report(root):
    ids = {role:sha(Path(mod.__file__)) for role,mod in [("a",flow_analogy),("b",flow_research)]}
    for role, expected in ids.items():
        if sha(root/f"draft-{role}.py") != expected:
            raise ValueError("This audit expects the reviewed frozen candidates")
    data = read(root/"packets.json")["packets"]
    if "evidence" in data["a"] or "prior_studies" in data["a"] or "analogy" in data["b"]:
        raise ValueError("Crossover between proposal sessions")
    from ml_system.challenge import Run
    from ml_system.challenge_policy import confirm
    run = Run(root)
    with np.load(root/"audit.npz") as forecasts:
        interval = confirm(run.cfg,run.data("audit"),run.labels,forecasts["control"],forecasts["candidate"])
    return dict(control=sha(Path(flow_control.__file__)),drafts=ids, reviewed=sha(root/"frozen.json"),
                confirmation=read(root/"decision.json")["confirmation"],audit_uncertainty=interval["evidence"],
                time_block=run.cfg["time_block"],
                reader_count=data["b"]["reader_audit"]["count"],prior_studies=len(data["b"]["prior_studies"]),
                development=dev_loss(root), audit=read(root/"audit.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    write(args.output,report(args.root))
