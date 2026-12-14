"""Retrospective replay. Compute recommendations before opening the second-wave grades."""
import argparse
from pathlib import Path
import json
import numpy as np
from ml_system import advisor as a
from ml_system.endurance import lock


def run(output):
    prior=a.archive()
    folder=a.BANK/"transfer"
    tasks=json.loads((folder/"first.json").read_text())["tasks"]
    queries={k:dict(family=k,kind=v["input"]["kind"],features=a.profile(v),
                    source=v["input"]["fit"]) for k,v in tasks.items()}
    picks={k:a.recommend(prior,q) for k,q in queries.items()}
    output.mkdir(exist_ok=True,parents=True)
    lock(output/"routing.json",picks)
    grades=json.loads((folder/"grades.json").read_text())["tasks"]
    stats={}
    for kind in ("table","series","all"):
        data=[]
        for k,r in grades.items():
            if kind not in ("all",r["kind"]):
                continue
            fixed="forest" if r["kind"]=="table" else "levels_changes"
            hit=r["fixed_correct"]
            data.append(np.array([hit[picks[k]["first"]],hit[fixed],r["final"],r["linear"]])/r["test"])
        y=np.array(data)
        d=y[:,0]-y[:,1]
        stats[kind]=dict(n=len(d),means=dict(zip(["learned","fixed","adaptive","linear"],y.mean(0).tolist())),
                         versus_fixed=[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())])
    lock(output/"routing-results.json",stats)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
