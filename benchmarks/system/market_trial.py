"""Offline price and queue checks. Supply the published samples separately."""
from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_system import passive
from ml_system.endurance import lock

FOLDER=Path(__file__).with_name("loops")
URL="https://huggingface.co/datasets/predict-quant/poly-btc-orderbook/resolve/421f01c5a172942547302c05c5f8a957746a681d/"


def acquire(folder,url,expected,download):
    dest=folder/url.split("/")[-1]
    if not dest.exists() and download:
        with urllib.request.urlopen(url,timeout=150) as r:
            data=r.read(128*1024**2)
        if sha256(data).hexdigest()!=expected:
            raise ValueError("Unrecognized download")
        with dest.open("xb") as f:
            f.write(data)
    if sha256(dest.read_bytes()).hexdigest()!=expected:
        raise ValueError("Source changed")
    return dest


def windows(folder,inputs,download):
    results={}
    for delay in (250,550):
        waves=[[],[]]
        totals=[Counter(),Counter()]
        for item in sorted(inputs,key=lambda r:r["path"]):
            file=acquire(folder,URL+item["path"],item["sha"],download)
            day=int(item["path"].split("/")[3])
            start=int(file.stem.split("-")[-1])*1000
            with zipfile.ZipFile(file) as z:
                if len(z.infolist())!=1 or z.infolist()[0].file_size>512*1024**2:
                    raise ValueError("Unexpected archive")
                with z.open(z.namelist()[0]) as stream:
                    q,t,late=passive.records(stream,start)
            counts,rows=passive.probe(q,t,start,delay)
            group=int(day>=24)
            totals[group].update(counts)
            totals[group].update(dict(files=1,late=late,books=len(q),sell_prints=len(t)))
            waves[group].extend(rows)
        results[str(delay)]=dict(counts=totals,grade=passive.compare(*waves))
    return results


def cross_rows(q,t,extra_lag):
    ms,b,a,qb,qa,seg=q[["ms","bid","ask","bid_size","ask_size","segment"]].to_numpy(dtype=float).T
    ms=np.maximum.accumulate(ms)
    raw=t["timestamp"].to_numpy()*1000
    signed=np.where(t.side=="Buy",1.,-1.)*t["size"].to_numpy()
    if not np.isfinite(raw).all() or not np.isfinite(signed).all() or not t.side.isin(["Buy","Sell"]).all():
        raise ValueError("Invalid trade tape")
    raw=np.maximum.accumulate(raw)
    c=np.r_[0.,np.cumsum(signed)]
    v=np.r_[0.,np.cumsum(np.abs(signed))]
    grid=np.arange(np.ceil((max(ms[0],raw[0])+2000)/5000)*5000,min(raw[-1],ms[-1]-1250),5000)
    stamps=grid[None,:]+np.array([-1000,0,250,1250])[:,None]
    idx=np.searchsorted(ms,stamps,side="right")-1
    prev,j,entry,exit_=idx
    valid=((idx>=0)&(stamps-ms[idx]<=300)&(b[idx]>0)&(a[idx]>b[idx])&(qb[idx]>0)&(qa[idx]>0)).all(0)
    valid &= seg[prev]==seg[exit_]
    flow_times=grid[None,:]-extra_lag+np.array([-1000,0])[:,None]
    start,stop=np.searchsorted(raw,flow_times,side="right")
    ratio=(c[stop]-c[start])/np.maximum(v[stop]-v[start],1.e-9)
    mid=(b+a)/2
    own=np.column_stack(((qb[j]-qa[j])/(qb[j]+qa[j]),(mid[j]-mid[prev])/mid[prev]*1e4,
                         (a[j]-b[j])/mid[j]*1e4))
    target=(mid[exit_]-mid[entry])/mid[entry]*1e4
    return np.column_stack((own,ratio,target))[valid]


def venues(folder,books,inputs,download):
    checks=json.loads((FOLDER.parent/"crossing"/"horizon.json").read_text())
    hashes={d["source"]["part"]:d["source"]["quotes_sha256"] for d in checks["daily"]}
    parts={i:[] for i in [0,500,1000]}
    for day,checksum in sorted(inputs.items()):
        tape=acquire(folder,f"https://public.bybit.com/trading/BTCUSDT/BTCUSDT2026-03-{day}.csv.gz",checksum,download)
        q=books/f"quotes-{day}.parquet"
        if sha256(q.read_bytes()).hexdigest()!=hashes[day]:
            raise ValueError("Different quote preparation or data version")
        quotes=pd.read_parquet(q)
        tape=pd.read_csv(tape,usecols=["timestamp","side","size"])
        for lag in parts:
            parts[lag].append(cross_rows(quotes,tape,lag))
    result={}
    for lag,rows in parts.items():
        fit,held=np.vstack(rows[:2]),np.vstack(rows[2:])
        metrics={}
        for name,d in [("local",3),("combined",4)]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(fit[:,:d],fit[:,-1])
            pred=model.predict(held[:,:d])
            metrics[name]=dict(mse=float(np.mean((pred-held[:,-1])**2)),
                               correlation=float(np.corrcoef(pred,held[:,-1])[0,1]))
        result[str(lag)]=dict(train=len(fit),held=len(held),**metrics)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--books",type=Path)
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    inputs=json.loads((FOLDER/"markets.json").read_text())
    if args.books:
        lock(args.output,venues(args.folder,args.books,inputs["bybit"],args.download))
    else:
        lock(args.output,windows(args.folder,inputs["markets"],args.download))
