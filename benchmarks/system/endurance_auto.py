"""Optional independent AutoML reference. FLAML 2.3.6, CPU only, one worker per task."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
from importlib.metadata import version

from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
import numpy as np
from .endurance_trial import SOURCES,SEEDS,read
from ml_system.endurance import lock


def loss(x,y,model,*args):
    return 1-float(balanced_accuracy_score(y,model.predict(x))),{}


def fit(source,out):
    from flaml import AutoML
    if version("flaml")!="2.3.6":
        raise ValueError("Check FLAML version")
    out.mkdir(exist_ok=True,parents=True)
    for name in SOURCES:
        x,y=read(source,name,"train")
        query,_=read(source,name,"valid")
        for seed in SEEDS:
            dest=out/f"{name}-{seed}.json"
            if dest.exists():
                continue
            model=AutoML()
            model.fit(X_train=x, y_train=y, metric=loss, task="classification", eval_method="cv",
                      split_type=StratifiedKFold(3,shuffle=True,random_state=seed), n_splits=3,
                      sample=False, max_iter=16, seed=seed, n_jobs=1, retrain_full=True,
                      estimator_list=["extra_tree","lrl2"], verbose=0, log_file_name="")
            choices=model.predict(query).astype(int).tolist()
            lock(dest,dict(seed=seed, name=name, best_iteration=int(model.best_iteration),
                           best=model.best_estimator,predictions=choices,
                           config={k:str(v) for k,v in model.best_config.items()}))
            print(name,seed,model.best_estimator,flush=True)


def grade(source,out):
    records={}
    for name in SOURCES:
        _,y=read(source,name,"valid")
        for seed in SEEDS:
            key=f"{name}-{seed}"
            raw=(out/(key+".json")).read_bytes()
            r=json.loads(raw)
            pred=np.array(r.pop("predictions"))
            if not np.isin(pred,[0,1]).all() or len(pred)!=len(y):
                raise ValueError("Malformed predictions")
            records[key]=dict(**r, sha256=sha256(raw).hexdigest(),
                              balanced_accuracy=float(balanced_accuracy_score(y,pred)))
    lock(out/"summary.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--grade",action="store_true")
    args=p.parse_args()
    (grade if args.grade else fit)(args.source,args.out)
