"""Budgeted, repeatable binary classification search for independent numeric rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def lock(path, value):
    """Write once. Incomplete writes cannot masquerade as a valid comparison."""
    import os
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        temp = Path(f.name)
        json.dump(value, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Circuit:
    """A fixed random projection with independently switchable diffusion and local gain control."""
    def __init__(self, mode, seed):
        self.mode, self.seed = mode, seed

    def fit(self, x):
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(size=(x.shape[1], 96)).astype("f")/np.sqrt(float(x.shape[1]))
        features = np.tanh(x @ self.w)
        # Learn a directed co-activation graph on training rows only.
        gram = features.T @ features
        norms = np.sqrt(np.diag(gram)).clip(min=1e-6)
        affinity = np.abs(gram / np.outer(norms,norms))
        np.fill_diagonal(affinity, -1.)
        peers = np.argsort(affinity,axis=0)[-6:]
        self.adj = np.zeros_like(affinity)
        self.adj[peers, np.arange(len(affinity))] = 1/6
        return self

    def transform(self, x):
        h = np.tanh(x @ self.w)
        if self.mode in ("diffuse","both"):
            h = .65*h + .35*(h @ self.adj)
        if self.mode in ("inhibit","both"):
            h = h / np.sqrt(.2+(h*h) @ self.adj)
        return np.hstack([x, h*np.sqrt(x.shape[1]/h.shape[1])])


def dense(x):
    return (x.toarray() if sparse.issparse(x) else np.asarray(x)).astype("f", copy=False)


def rank_columns(x, y):
    """Point-biserial correlation, squared. Never densify the full sparse matrix."""
    mu = np.asarray(x.mean(axis=0)).reshape(-1).astype(float)
    second = np.asarray((x.multiply(x) if sparse.issparse(x) else np.square(x)).mean(axis=0)).ravel()
    cov = np.asarray(x.T @ (y-y.mean())).ravel() / len(y)
    return np.argsort(-(cov*cov / np.maximum(second-mu*mu, 1.e-9)), kind="stable")


def columns(x,y,test,k):
    idx = rank_columns(x,y)[:k]
    a,b = dense(x[:,idx]), dense(test[:,idx])
    mu, sigma = a.mean(0), a.std(0).clip(min=1.e-6)
    return [np.clip((z-mu)/sigma,-10,10) for z in (a,b)]


def score_pair(a, y, b, recipe, seed):
    alg,k,reg = recipe
    if alg == "trees":
        return ExtraTreesClassifier(n_estimators=80,max_features="sqrt",min_samples_leaf=int(reg),
            class_weight="balanced",random_state=seed,n_jobs=1).fit(a,y).predict_proba(b)[:,1]-.5
    if alg != "linear":
        circuit = Circuit(alg, seed).fit(a)
        a,b = circuit.transform(a), circuit.transform(b)
    model = RidgeClassifier(alpha=reg*a.shape[1], class_weight="balanced",solver="cholesky")
    return model.fit(a,y).decision_function(b)


def measure(y,p,metric):
    fn = {"balanced_accuracy":balanced_accuracy_score, "f1":f1_score}[metric]
    return float(fn(y,p>0))


def specification(i, history):
    # First four cover three inductive biases. Trials 3-6 share identical projection weights.
    base = [(a,256,1.0) for a in ("linear","trees","project","diffuse","inhibit","both")]
    if i < len(base):
        return list(base[i]), None
    ranked = sorted(range(i), key=lambda j:-history[j]["score"])
    tested = [h["recipe"] for h in history]
    for j in ranked:
        alg,_,_ = tested[j]
        for width,reg in [(64,1.),(1024,1.),(256,.1),(256,10.),(64,.1),(1024,10.)]:
            if alg == "trees":
                reg = {.1:2,1.:1,10.:4}[reg]
            child = [alg,width,reg]
            if child not in tested:
                return child,j+1
    raise ValueError("No experiment remains")


def compare(y, folds, proposal, base, metric):
    """A stability heuristic. Development folds share training data, so this is not a CI."""
    gains = [measure(y[idx], proposal[idx], metric)-measure(y[idx], base[idx], metric)
             for _,idx in folds]
    pooled = measure(y,proposal,metric)-measure(y,base,metric)
    margin = max(1/len(y), float(np.std(gains)/np.sqrt(len(gains))))
    return dict(gains=gains, pooled=pooled, margin=margin,
                passes=bool(sum(x>0 for x in gains)>=2 and pooled>margin))


def train(x,y,folder,seed,budget,metric="balanced_accuracy",input_id=None):
    if (x.ndim!=2 or len(y)!=x.shape[0] or x.shape[1]<1 or not 1<=budget<=16 or
            not np.array_equal(np.unique(y),[0,1]) or min(np.bincount(y))<3 or
            not np.isfinite(x.data if sparse.issparse(x) else x).all()):
        raise ValueError("Need finite predictors, binary labels, three cases per class and 1 to 16 trials")
    folder.mkdir(parents=True,exist_ok=True)
    spec = dict(seed=seed,metric=metric,shape=list(x.shape),source=input_id,
                code=sha256(Path(__file__).read_bytes()).hexdigest())
    meta = folder/"protocol.json"
    if meta.exists():
        if json.loads(meta.read_text())!=spec or not input_id:
            raise ValueError("Changed or untracked experiment inputs")
    else:
        lock(meta,spec)
    folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
    history,outputs,cache = [],[],{}
    winner = 0
    chain = digest(spec)
    for i in range(budget):
        recipe,parent=specification(i,history)
        path=folder/f"round-{i+1:02}.json"
        if path.exists():
            obj=json.loads(path.read_text())
            if obj["previous"]!=chain or obj["digest"]!=digest([chain,obj["result"],obj["oof"]]):
                raise ValueError("Changed experiment history")
            oof=np.array(obj["oof"])
        else:
            oof=np.zeros(len(y))
            for j,(fit,test) in enumerate(folds):
                slot=(j,recipe[1])
                if slot not in cache:
                    cache[slot]=columns(x[fit],y[fit],x[test],recipe[1])
                a,b=cache[slot]
                oof[test]=score_pair(a,y[fit],b,recipe,seed+j)
        if not np.isfinite(oof).all():
            raise ValueError("Nonfinite development output")
        outputs.append(oof)
        defense = compare(y,folds,oof,outputs[winner],metric)
        if defense["passes"]:
            winner = i
        result=dict(recipe=recipe,parent=parent,score=measure(y,oof,metric),vs_incumbent=defense,
                    selected=winner+1)
        history.append(result)
        record=dict(previous=chain, result=result, oof=oof.tolist())
        chain=digest([chain,result,record["oof"]])
        record["digest"]=chain
        if path.exists():
            if record!=obj:
                raise ValueError("Resume did not reproduce decision")
        else:
            lock(path,record)
    return dict(protocol=spec,history=history,digest=chain)


def predict(x,y,query,recipe,seed):
    a,b=columns(x,y,query,recipe[1])
    return score_pair(a,y,b,recipe,seed)


def main():
    import pandas as pd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--target",required=True)
    parser.add_argument("--metric",choices=["balanced_accuracy","f1"],default="balanced_accuracy")
    parser.add_argument("--seed",type=int,default=173)
    parser.add_argument("--budget",type=int,default=4)
    parser.add_argument("--independent-rows",action="store_true",required=True)
    parser.add_argument("--predict",type=Path)
    args=parser.parse_args()
    df=pd.read_csv(args.fit)
    y=df.pop(args.target).to_numpy()
    if not np.array_equal(np.unique(y),[0,1]):
        parser.error("Use binary labels 0 and 1")
    x=df.to_numpy(dtype="f")
    y=y.astype(int)
    study=train(x,y,args.folder,args.seed,args.budget,args.metric,sha256(args.fit.read_bytes()).hexdigest())
    pick=study["history"][-1]["selected"]
    if args.predict:
        query=pd.read_csv(args.predict)
        if not df.columns.equals(query.columns):
            parser.error("Changed input order or columns")
        z=query.to_numpy(dtype="f")
        if not np.isfinite(z).all():
            parser.error("Nonfinite query")
        p=predict(x,y,z,study["history"][pick-1]["recipe"],args.seed)
        out=args.folder/f"predictions-{args.budget:02}.csv"
        pd.DataFrame({"margin":p,"prediction":(p>0).astype(int)}).to_csv(out,mode="x",index=False)
    print(json.dumps(dict(winner=pick,development=study["history"][pick-1],receipt=study["digest"]),indent=2))


if __name__=="__main__":
    main()
