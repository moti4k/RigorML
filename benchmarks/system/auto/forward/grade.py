"""Run in the pilot directory with the original query labels and frozen submissions."""

from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

def verify(data):
    for k,h in data.items():
        if sha256(Path(k).read_bytes()).hexdigest()!=h:
            raise ValueError(f"{k} changed")


def grade():
    verify({str(Path("tasks")/k):v for k,v in json.loads(Path("data-lock.json").read_bytes()).items()})
    record={}
    for arm in ("ridge","stream","grove"):
        row={}
        for task in "abc":
            f=pd.read_csv(Path(arm)/(task+".csv"))
            y=np.load(Path("tasks")/(task+".npy"),allow_pickle=False)
            columns=["p0","p1","p2"] if task=="a" else ["prediction"]
            p=f.to_numpy(float)
            if list(f)!=columns or len(p)!=len(y) or not np.isfinite(p).all():
                raise ValueError("Malformed submission")
            if task=="a":
                if p.min()<0 or p.max()>1 or not np.allclose(p.sum(1),1,atol=1e-8,rtol=0):
                    raise ValueError("Invalid probabilities")
                score=-np.log(p[np.arange(len(y)),y]).mean()
            else:
                score=np.sqrt(np.mean((p[:,0]-y)**2))
            row[task]=float(score)
        record[arm]=row
    return record

if __name__=="__main__":
    print(json.dumps(grade(),indent=2,allow_nan=False))
