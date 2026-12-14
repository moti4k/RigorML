"""Learn which independent-row classification method to try first from development results."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import repair
from .endurance import digest,lock
from benchmarks.system import repair_first

BANK=Path(__file__).resolve().parents[1]/"benchmarks"/"system"/"repair"
FIELDS=("train_n","width","classes","oof_n","wrong","confident_wrong","worst_recall")


def profile(first):
    n,w,c,m,err,bad,worst=[float(first[k]) for k in FIELDS]
    if (not np.isfinite([n,w,c,m,err,bad,worst]).all() or n<2 or w<1 or c<2
            or c>n or not 0<m<=n or not 0<=bad<=err<=m or not 0<=worst<=1):
        raise ValueError("Invalid classification profile")
    return [float(v) for v in (np.log1p(n),np.log1p(w),np.log(c),np.log(w/n),
                                err/m,bad/max(err,1),worst)]


def archive(root=BANK):
    head=root/"first.json"
    first=json.loads(head.read_text())["tasks"]
    dev=json.loads((root/"choices.json").read_text())
    if dev["first"]!=sha256(head.read_bytes()).hexdigest():
        raise ValueError("History does not match the first attempts")
    result=[]
    for name,row in first.items():
        scores=dev["tasks"][name]["development"]
        result.append(dict(family=name,kind=row["input"]["kind"],features=profile(row),
                           source=row["input"]["fit"],scores={k:v["accuracy"] for k,v in scores.items()}))
    return result


def recommend(rows,query):
    """Use only the first attempt at query time. Block same family and repeated inputs."""
    kind=query["kind"]
    names=["linear", *repair.variants(kind), "half"]
    chosen=[]
    seen=set()
    for r in rows:
        if (r["kind"]!=kind or r["family"]==query["family"] or r["source"]==query["source"]
                or r["features"]==query["features"] or r["source"] in seen):
            continue
        if set(r["scores"])!=set(names) or not all(0<=a<=1 for a in r["scores"].values()):
            raise ValueError("Expected matched development accuracies for every candidate")
        chosen.append(r)
        seen.add(r["source"])
    if len({r["family"] for r in chosen})<5:
        return dict(first="linear",examples=len(chosen),estimated_gains={},reason="insufficient history")
    x=np.array([r["features"] for r in chosen])
    y=np.array([[r["scores"][n]-r["scores"]["linear"] for n in names] for r in chosen])
    # Cap outlier influence. Each source family receives the same total weight.
    from collections import Counter
    counts=Counter(r["family"] for r in chosen)
    weights=np.array([1/counts[r["family"]] for r in chosen])
    model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=3,max_features=.8,
                              random_state=115,n_jobs=1).fit(x,y.clip(-.2,.2),sample_weight=weights)
    scores=dict(zip(names,model.predict([query["features"]])[0].tolist()))
    return dict(first=max(scores,key=scores.get),estimated_gains=scores,
                examples=len(chosen),history=digest(chosen),reason="development only")


def inspect(x,y,kind,family):
    if len(np.unique(y))<2 or np.unique(y,return_counts=True)[1].min()<2:
        raise ValueError("At least two examples per class required")
    if kind=="series" and (x.shape[1]<10 or not np.isfinite(x.to_numpy(dtype=float)).all()):
        raise ValueError("Need complete waveforms of length at least 10")
    initial=repair_first.crossfit(x,y,repair_first.control)
    rows,_,p=initial
    wrong=np.unique(y)[p.argmax(1)]!=y[rows]
    data=dict(train_n=len(y),width=x.shape[1],classes=len(np.unique(y)),oof_n=len(rows),
              wrong=int(wrong.sum()),confident_wrong=int((wrong & (p.max(1)>=.9)).sum()),
              worst_recall=float(min(1-wrong[y[rows]==c].mean() for c in np.unique(y[rows]))))
    import pandas as pd
    hashed=pd.util.hash_pandas_object(x,index=False).to_numpy()
    return dict(family=family,kind=kind,features=profile(data),
                source=sha256(np.sort(hashed).tobytes()).hexdigest()),initial


def memory(folder):
    result=[]
    for path in sorted(folder.glob("*.json")):
        envelope=json.loads(path.read_text())
        if digest(envelope["study"])!=envelope["digest"]:
            raise ValueError("Changed local lesson")
        result.append(envelope["study"])
    return result


def main():
    import pandas as pd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit",type=Path)
    parser.add_argument("--target",required=True)
    parser.add_argument("--family",required=True,help="Use the same family across related tasks")
    parser.add_argument("--kind",required=True,choices=["table","series"])
    parser.add_argument("--independent-rows",action="store_true",required=True)
    parser.add_argument("--memory",type=Path)
    parser.add_argument("--learn",action="store_true",help="Measure all alternatives and save an aggregate lesson")
    args=parser.parse_args()
    if args.learn and not args.memory:
        parser.error("--learn requires a private --memory folder")
    x=pd.read_csv(args.fit)
    t=x.pop(args.target)
    if t.isna().any() or not args.family.strip():
        parser.error("Provide complete labels and a family name")
    y=t.astype(str).to_numpy()
    query,first=inspect(x,y,args.kind,args.family)
    output=recommend(archive()+(memory(args.memory) if args.memory else []),query)
    if args.learn:
        args.memory.mkdir(parents=True,exist_ok=True)
        rows,folds,_=first
        q=repair.alternatives(x,y,args.kind,first)
        decision=repair.choose(y[rows],np.unique(y),folds,q)
        query["scores"]={k:d["accuracy"] for k,d in decision["development"].items()}
        lock(args.memory/(query["source"]+".json"),dict(digest=digest(query),study=query))
        output["after_development"]=decision
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
