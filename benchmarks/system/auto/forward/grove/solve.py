"""Small offline estimates. Run from this directory. --validate prints the matched comparison."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import sys
import time
import itertools
import numpy as np
import pandas as pd
from scipy.special import softmax, expit
from scipy.optimize import least_squares
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.model_selection import KFold, StratifiedKFold


def load(task):
    t = pd.read_csv(f"{task}_train.csv")
    q = pd.read_csv(f"{task}_query.csv")
    y = t.pop('target').to_numpy()
    assert t.columns.equals(q.columns)
    batch = None
    if task == 'c':
        batch = t.pop('batch').to_numpy()
        q.pop('batch')
    return t.to_numpy(), y, q.to_numpy(), batch


def discriminant(x,y,q,specific):
    # Regularize covariance toward the within-class diagonal and pool
    # class-specific variances to limit the cost of a rare confidence error.
    groups = [x[y == c] for c in range(3)]
    means = [g.mean(0) for g in groups]
    matrices = np.stack([np.cov(g.T) for g in groups])
    pooled = np.average(matrices, axis=0, weights=[len(g)-1 for g in groups])
    scores = []
    for g,mean,cov in zip(groups,means,matrices):
        cov = (1-specific)*pooled + specific*cov
        cov = .82*cov + .18*np.diag(cov.diagonal())
        delta = q - mean
        dist = (np.linalg.solve(cov,delta.T).T*delta).sum(1)
        scores.append(np.log(len(g)) - .5*(np.linalg.slogdet(cov)[1]+dist))
    return softmax(np.stack(scores,axis=1),axis=1)


def model_a(name,x,y,q):
    if name.startswith('log_'):
        x,q=x.copy(),q.copy()
        columns=[1,4,7,9,10,12]
        for arr in x,q:
            arr[:,columns]=np.log(arr[:,columns])
    x,q=(x-x.mean(0))/x.std(0),(q-x.mean(0))/x.std(0)
    if name=='logistic':
        return LogisticRegression(C=20, max_iter=500).fit(x,y).predict_proba(q)
    return discriminant(x,y,q,0 if 'lda' in name else .60)


def model_b(name,x,y,q):
    x,q=(x-x.mean(0))/x.std(0),(q-x.mean(0))/x.std(0)
    # Downweight interactions relative to linear effects.
    if name in ('bounded','bounded_x','bounded_full'):
        pairs = [] if name=='bounded' else [(i,j) for i in range(10) for j in range(i,10) if i!=1 or j!=1]
        if name=='bounded_x':
            pairs=[(1,j) for j in range(10) if j!=1]
        def design(z):
            return np.column_stack([np.ones(len(z)),z]+[.09*z[:,i]*z[:,j] for i,j in pairs])
        X=design(x)
        def predict(a,b):
            return 65. + 239.*expit(a@b)
        def error(b):
            return np.r_[predict(X,b)-y, 170*b[1:]]
        def jac(b):
            s = expit(X@b)
            return np.vstack([(239*s*(1-s))[:,None]*X,170*np.eye(len(b))[1:]])
        beta=least_squares(error,np.zeros(X.shape[1]),jac=jac,max_nfev=60).x
        return predict(design(q),beta)
    if name=='interactions':
        pairs=[(i,j) for i in range(10) for j in range(i,10) if i!=1 or j!=1]
        def design(z):
            return np.column_stack([z]+[.078*z[:,i]*z[:,j] for i,j in pairs])
        x,q=design(x),design(q)
    if name=='ols':
        return LinearRegression().fit(x,y).predict(q)
    return Ridge(alpha=8.).fit(x,y).predict(q)


def model_c(name,x,y,q):
    def design(z):
        a,b,c,d,e=z.T
        if name=='compact':
            return np.c_[(a-b)**2,c,c*d]
        if name=='quadratic':
            return np.column_stack([z]+[z[:,i]*z[:,j] for i,j in itertools.combinations_with_replacement(range(5),2)])
        if name=='augmented':
            return np.c_[(a-b)**2,c,c*d,a+b,(a-b)*e]
        return z
    return LinearRegression().fit(design(x),y).predict(design(q))


methods = dict(a=model_a,b=model_b,c=model_c)
variants = dict(a=['lda','qda','log_lda','log_qda','logistic'],
                b=['ols','ridge','interactions','bounded','bounded_x','bounded_full'],
                c=['linear','quadratic','compact','augmented'])


def metric(task,y,p):
    if task=='a':
        return -np.log(p[np.arange(len(y)),y]).mean()
    return np.sqrt(np.mean((p-y)**2))


def combine(k,estimates,blend):
    pred=sum(w*estimates[name] for name,w in blend.items())
    if k=='a':
        pred=np.maximum(pred,1e-8)
        pred=pred/pred.sum(1,keepdims=True)
    if k=='b':
        pred=np.clip(pred,56,305)
    return pred


def validate(k,blend=None):
    x,y,_,batch=load(k)
    if k=='a':
        splits=list(StratifiedKFold(5,shuffle=True,random_state=102).split(x,y))
    elif k=='b':
        splits=list(KFold(4,shuffle=True,random_state=102).split(x,y))
    else:
        splits=[(np.flatnonzero(batch<start),np.flatnonzero((batch>=start)&(batch<start+8)))
                for start in range(19,51,8)]
    all_y=np.concatenate([y[j] for _,j in splits])
    fits={name:[methods[k](name,x[i],y[i],x[j]) for i,j in splits] for name in variants[k]}
    if blend:
        fits['blend']=[combine(k,{name:fits[name][i] for name in blend},blend)
                       for i in range(len(splits))]
    for name,p in fits.items():
        scores=[metric(k,y[j],z) for (_,j),z in zip(splits,p)]
        print(k,name,np.round(scores,5),round(metric(k,all_y,np.concatenate(p)),6))
    return all_y,{name:np.concatenate(p) for name,p in fits.items()}


# Prefer the leading discriminant, with a second view to soften log-transform
# sensitivity. For b the OOF differences are small relative to sampling error.
blends = {'a': {'log_qda': .70, 'qda': .30},
          'b': {'interactions': .45, 'bounded_x': .45, 'ridge': .10},
          'c': {'compact': 1.}}


def predict(k):
    x,y,q,_=load(k)
    blend=blends[k]
    estimates={name:methods[k](name,x,y,q) for name in blend}
    pred=combine(k,estimates,blend)
    if k=='a':
        assert np.allclose(pred.sum(1),1) and np.all(pred>0)
    assert np.isfinite(pred).all() and len(pred)==len(q)
    columns=['p0','p1','p2'] if k=='a' else ['prediction']
    pd.DataFrame(pred,columns=columns).to_csv(f'{k}.csv', index=False)
    return pred,estimates


if __name__ == '__main__':
    for key in 'abc':
        if '--validate' in sys.argv:
            validate(key,blends[key])
        else:
            predict(key)
    print(f'Process CPU time {time.process_time():.3f}s')
