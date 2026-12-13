"""Falsification on subsequent partitions. Does waiting longer clear the same fee hurdle?"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ml_system import crossing
from .btc_data import prepare
from .repair_first import write_once

PARTS = [str(n) for n in range(18,32)]
FEE = .5
CLOCK = dict(step=15000, delay=250, age=300, size=.001)
RULE = "agreement"


def matched(df):
    # The same action precedes both exits. Future data only determine which comparisons are observable.
    ms, b, a, qb, qa, db, da, seg = df[crossing.COLUMNS].to_numpy(dtype=float).T
    t = np.maximum.accumulate(ms)
    bad = np.r_[False, ms[1:] <= t[:-1]]
    valid = (np.isfinite([b,a,qb,qa,db,da]).all(0) & (b>0) & (a>b) & (qb>0) & (qa>0)
             & (db>=qb) & (da>=qa) & ~bad)
    count = np.cumsum(np.r_[True, seg[1:]!=seg[:-1]] | ~valid | np.r_[False, np.diff(t)>750])
    grid = np.arange(np.ceil((t[0]+1000)/CLOCK["step"])*CLOCK["step"], t[-1]+1, CLOCK["step"])
    stamps = grid[None,:]+np.array([-1000,0,250,1250,10250])[:,None]
    idx = np.searchsorted(t, stamps, side="right")-1
    ok = valid[idx] & (idx>=0) & (stamps-t[idx]<=300) & (stamps<=t[-1])
    past, now, entry, short, long = idx
    arrays = [np.where(valid,x,1.) for x in (b,a,qb,qa,db,da)]
    action = crossing.signals(*arrays, now, past)[RULE]
    action = action * (ok[:2].all(0) & (count[past] == count[now]))
    mask = ((action!=0) & ok.all(0) & (count[past]==count[long])
            & (np.where(action>0,qa[entry],qb[entry])>=.001))
    for end in (short,long):
        mask &= np.where(action>0,qb[end],qa[end])>=.001
    def net(end):
        buy = np.where(action>0,a[entry],a[end])[mask]
        sell = np.where(action>0,b[end],b[entry])[mask]
        return (1e4*(sell-buy)-FEE*(sell+buy))/((b[now]+a[now])[mask]/2)
    s, l = net(short), net(long)
    return dict(decisions=int((action!=0).sum()), paired=len(s),
                short_sum=float(s.sum()), long_sum=float(l.sum()))


def run(root, out):
    early = {}
    daily = []
    for part in PARTS:
        info = json.loads((root/(part+".json")).read_text())
        quotes = root/("quotes-"+part+".parquet")
        if (sha256(quotes.read_bytes()).hexdigest()!=info["quotes_sha256"] or
                sha256((root/(part+".parquet")).read_bytes()).hexdigest()!=info["sha256"]):
            raise ValueError("Source changed")
        df = pd.read_parquet(quotes)
        pair = matched(df)
        for h in (1000,10000):
            sample = dict(crossing.opportunities(df,horizon=h,**CLOCK))[RULE]
            if sample["decisions"] != pair["decisions"] or sample["measured"] < pair["paired"]:
                raise ValueError("Unmatched attempt count")
            early.setdefault(str(h), []).append(sample)
        daily.append(dict(source=info, **pair))
    n = sum(p["paired"] for p in daily)
    if n == 0:
        raise ValueError("No paired exits")
    a,b = [sum(p[k] for p in daily)/n for k in ("short_sum","long_sum")]
    write_once(out,dict(rule=RULE,clock=CLOCK,fee_per_side=FEE, paired=n,
                        unmatched=sum(p["decisions"] for p in daily)-n,
                        one_second_net=a,ten_second_net=b,increment=b-a,
                        improved_files=sum(p["long_sum"]>p["short_sum"] for p in daily),
                        positive_long_files=sum(p["long_sum"]>0 for p in daily),
                        clears_hurdle=b>max(0.,a),daily=daily,
                        unpaired={h:crossing.summarize(rows) for h,rows in early.items()}))


def ingest(args):
    root, part = args
    info = prepare((root,part,True))
    info["quotes_sha256"] = sha256((root/("quotes-"+part+".parquet")).read_bytes()).hexdigest()
    (root/(part+".json")).write_text(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    if args.download:
        args.directory.mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(ingest,[(args.directory,p) for p in PARTS]))
    run(args.directory,args.output)
