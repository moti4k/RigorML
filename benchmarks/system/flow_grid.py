"""Form a time-ordered, de-identified November transfer task on a fixed clock."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .flow_replay import daily
from ml_system.fit_budget import sha
from ml_system.sealed import write

BRIEF = ("At each scheduled instant predict the probability of a buy at the first unambiguous "
         "fill within 15 minutes, conditional on one occurring. Each row represents an active "
         "account. History ends at least 60 seconds before decision. Features are smoothed past "
         "buy fractions at several horizons, previous side, activity and staleness. Accounts "
         "repeat without identity fields. No profitability or participation claim.")


def grid(t,y,decisions):
    if (np.diff(t)<=0).any():
        raise ValueError("Aggregate simultaneous fills before building features")
    cutoff = decisions-60
    end = np.searchsorted(t,cutoff,side="right")
    future = np.searchsorted(t,decisions)
    mask = (end>0) & (future < len(t)) & (t[np.minimum(future,len(t)-1)] < decisions+900)
    end, future, decisions = end[mask], future[mask], decisions[mask]
    count = np.r_[0,np.cumsum(y)]
    fields = dict(decision=decisions, label_end=decisions+900, buy=y[future],
                  previous=y[end-1], seconds_since=decisions-t[end-1], total=end,
                  frequency=(count[end]+.5)/(end+1))
    for k in (4,16,64,256):
        start = np.maximum(0,end-k)
        fields[f"buy_share_{k}"] = (count[end]-count[start]+.5)/(end-start+1)
    for k in (300,3600,86400):
        start = np.searchsorted(t,decisions-60-k,side="right")
        fields[f"activity_{k}s"] = end-start
        fields[f"buy_share_{k}s"] = (count[end]-count[start]+.5)/(end-start+1)
    return pd.DataFrame(fields)


def prepare(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    dates = pd.date_range("2025-11-03",periods=7,tz="UTC")
    # Select on the first three days only, then freeze the population for the rest of the week.
    past = [daily(folder/f"pm{d.date()}.parquet",d) for d in dates[:3]]
    cohort = pd.concat([df for df,_ in past]).groupby("taker_address").size().sort_values(
        ascending=False,kind="stable").head(30).index
    frames = []
    summary = {}
    for i,d in enumerate(dates):
        df,info = past[i] if i<3 else daily(folder/f"pm{d.date()}.parquet",d)
        summary[str(d.date())] = info
        frames.append(df[df.taker_address.isin(cohort)])
    tape = pd.concat(frames)
    times = int(dates[3].timestamp())+np.arange(4*96)*900
    table = pd.concat([grid(r.second.to_numpy(),r.buy.to_numpy(),times)
                       for _,r in tape.sort_values("second").groupby("taker_address")])
    table.sort_values(["decision","total"],inplace=True)
    table.to_csv(out/"grid.csv",index=False,mode="x")
    task = dict(task=dict(name="conditional-action",metric="log_loss",target="buy",time="decision",split="time",
                          gap=1),brief=BRIEF,folds=3,max_fits=16,seed=113,timeout=240,label_end="label_end")
    write(out/"config.json",task)
    write(out/"sources.json",dict(days=summary,rows=len(table),instants=table.decision.nunique(),
                                  family="polymarket-2025",csv=sha(out/"grid.csv")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    prepare(args.folder,args.out)
