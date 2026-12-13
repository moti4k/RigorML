"""One competition, four public validation panels. Never read the competition test labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from scipy import sparse
from ml_system import endurance as e

SOURCES = {
    "arcene":(167,10000,"c7a40e39edf23a9b744eb570592d6e917fd9a1976aaf20ad581e09afd47d5220"),
    "dexter":(168,20000,"70400df292178d8d3627411a5631a4cb13fb6b19da4a200b9a206f25255cddcc"),
    "dorothea":(169,100000,"e12e0401e0cf9a5eb7f5a43cf1a0b261be6663db6b441080e1cdd8368753732e"),
    "gisette":(170,5000,"430bb631b3e494659f13763c117f06f5aa8a269b0d8e13ccf5b71d95303f3808")
}
SEEDS = (173,421,877)
BUDGETS = (1,4,8,16)


def read(folder,name,split):
    ident,width,expected=SOURCES[name]
    path=folder/(name+".zip")
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected or split not in ("train","valid"):
        raise ValueError("Check challenge version")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        prefix=name.upper()+"/"
        stem=name+"_"+split
        labels=z.read((prefix if split=="train" else "")+stem+".labels")
        y=(np.loadtxt(io.BytesIO(labels))>0).astype(int)
        data=z.read(prefix+stem+".data")
    if name in ("dexter","dorothea"):
        idx,cols,values=[],[],[]
        for j,line in enumerate(data.splitlines()):
            for val in line.split():
                key,sep,q=val.partition(b":")
                idx.append(j)
                cols.append(int(key)-1)
                values.append(float(q) if sep else 1.)
        x=sparse.csr_matrix((values,(idx,cols)),shape=(len(y),width),dtype="f")
    else:
        x=np.loadtxt(io.BytesIO(data),dtype="f")
    if x.shape!=(len(y),width):
        raise ValueError("Unexpected feature shape")
    return x,y


def develop(job):
    source,root,name,seed=job
    x,y=read(source,name,"train")
    key=f"{name}-{seed}"
    study=e.train(x,y,root/key,seed,16,input_id=SOURCES[name][-1])
    print(key,"ready",flush=True)
    return key,study


def grade(job):
    source,root,name,seed,expected=job
    x,y=read(source,name,"train")
    key=f"{name}-{seed}"
    study=e.train(x,y,root/key,seed,16,input_id=SOURCES[name][-1])
    if expected!=study:
        raise ValueError("Changed decisions")
    query,labels=read(source,name,"valid")
    hist=study["history"]
    fixed={1,2,3,4,5,6}
    choices={}
    for n in BUDGETS:
        guarded=hist[n-1]["selected"]
        greedy=1+int(np.argmax([r["score"] for r in hist[:n]]))
        choices[str(n)]=dict(guarded=guarded,greedy=greedy)
        fixed.update([guarded,greedy])
    grades={}
    for j in sorted(fixed):
        p=e.predict(x,y,query,hist[j-1]["recipe"],seed)
        grades[str(j)]=e.measure(labels,p,"balanced_accuracy")
    return key,dict(n=len(y),held=len(labels),choices=choices,scores=grades)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--grade-lock")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.download:
        args.data.mkdir(parents=True,exist_ok=True)
        for name,(i,_,h) in SOURCES.items():
            dest=args.data/(name+".zip")
            if not dest.exists():
                with urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{i}/{name}.zip",timeout=120) as r:
                    blob=r.read(50_000_000)
                if sha256(blob).hexdigest()!=h:
                    raise ValueError("Unexpected source")
                dest.write_bytes(blob)
    path=args.out/"sealed.json"
    jobs=[(args.data,args.out,n,s) for n in SOURCES for s in SEEDS]
    code=sha256(Path(__file__).read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.grade_lock:
            records=dict(pool.map(develop,jobs))
            e.lock(path,dict(driver=code,trials=records))
            print("seal",sha256(path.read_bytes()).hexdigest())
            return
        study=json.loads(path.read_text())
        if args.grade_lock!=sha256(path.read_bytes()).hexdigest() or code!=study["driver"]:
            raise ValueError("Invalid seal")
        jobs=[(*j,study["trials"][f"{j[2]}-{j[3]}"]) for j in jobs]
        e.lock(args.out/"held.json",dict(seal=args.grade_lock,trials=dict(pool.map(grade,jobs))))


if __name__=="__main__":
    main()
