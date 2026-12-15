"""Reproducible small practice problems. Grading labels withheld from the sessions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine,load_diabetes
from sklearn.model_selection import train_test_split
from hashlib import sha256
import json

def create(folder):
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    for k,data in (("a",load_wine()),("b",load_diabetes())):
        x = pd.DataFrame(data.data,columns=[f"x{i}" for i in range(data.data.shape[1])])
        y = data.target
        fit,test=train_test_split(np.arange(len(y)),test_size=.33,random_state=2933,
                                 stratify=y if k=="a" else None)
        x.iloc[fit].assign(target=y[fit]).to_csv(folder/f"{k}_train.csv",index=False)
        x.iloc[test].to_csv(folder/f"{k}_query.csv",index=False)
        np.save(folder/f"{k}.npy",y[test])
    rng=np.random.default_rng(34959)
    batch=np.repeat(np.arange(70),30)
    a,b,c,d,e=rng.normal(size=(5,len(batch)))
    a+=rng.normal(0,1.3,70)[batch]
    b+=rng.normal(0,1.1,70)[batch]
    shift=rng.normal(size=70)[batch]*np.where(batch<51,1.0,3.8)
    x=pd.DataFrame(dict(batch=batch,s1=a+shift,s2=b+shift,s3=c,s4=d,s5=e))
    y=(.51*(a-b)**2+.95*(c*d)+.38*c+.2*rng.normal(size=70)[batch]+rng.normal(0,.29,len(batch)))
    x.loc[batch<51].assign(target=y[batch<51]).to_csv(folder/"c_train.csv",index=False)
    x.loc[batch>=51].to_csv(folder/"c_query.csv",index=False)
    np.save(folder/"c.npy",y[batch>=51])
    print(json.dumps({f.name:sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()},sort_keys=True))

if __name__=="__main__":
    create(Path("tasks"))
