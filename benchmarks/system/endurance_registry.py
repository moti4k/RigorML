"""Exercise all four update types on disjoint source IDs. Existing datasets imply replay-only."""
import argparse
import json
from pathlib import Path
from ml_system.endurance import lock


EXTRA=[[11,15],[37,1462],[1464,1049],[307,44]]


def expand(inputs,out):
    import pandas as pd
    out.mkdir(exist_ok=True,parents=True)
    for i in sum(EXTRA,[]):
        df=pd.read_parquet(inputs/f"openml-{i}.parquet").dropna()
        df=df.loc[~df.drop(columns="__class").duplicated(keep=False)].copy()
        df=df.rename(columns={"__class":"target"})
        if i==307:
            df=df.rename(columns={"Speaker_Number":"unit"})
        if len(df)>800 and i!=307:
            df=df.sample(800,random_state=908)
        df.to_csv(out/f"case-{i}.csv",index=False)


def prepare(pilot,wave,dest,more=None):
    from . import lab_wave
    old=json.loads((wave/"protocol.json").read_text())
    research=old["research"]
    extra={c["family"]:c for c in old["cycles"][0]["cases"] if c["config"]["seed"]==301}
    def case(name):
        if name in extra:
            return extra[name]
        r=next(i for i in json.loads((pilot/"manifest.json").read_text()) if i["name"]==name)
        path=pilot/r["csv"]
        if lab_wave.sha(path)!=r["csv_sha256"]:
            raise ValueError("Source changed")
        task=dict(name="anonymous",target=r["target"],metric=r["metric"],
                  split="group" if r["group"] else "iid",group=r["group"])
        return dict(csv=str(path.resolve()), family=r["family"],
                    config=dict(task=task,brief=r["brief"],seed=301,max_fits=16,folds=3))
    rounds={"knowledge":["uci-236","hulls","printing"],"skill":["uci-182","sounds","requests"],
            "coordination":["uci-252","effluent","glyphs"],"proposer":["uci-545","posts","uci-149"]}
    cycles=[dict(level=k,cases=list(map(case,v))) for k,v in rounds.items()]
    if more:
        for cycle,panel in zip(cycles,EXTRA):
            for i in panel:
                task=dict(name="anonymous",target="target",metric="accuracy",split="iid")
                if i==307:
                    task.update(split="group",group="unit")
                cycle["cases"].append(dict(csv=str((more/f"case-{i}.csv").resolve()),family=f"openml-{i}",
                    config=dict(task=task,brief="Classify a held example.",seed=301,max_fits=16,folds=3)))
    lock(dest, dict(research=research,cycles=cycles,
                    purpose="contest",max_fits=688 if more else 432,minimum=.002,severe=.05))


def extract(folder,dest):
    from ml_system.evolution import records
    log=records(folder)
    if len(log)!=5 or not all(item["replay"] for item in log[1:]):
        raise ValueError("Require the four replay rounds")
    result=[]
    for i,rec in enumerate(log[1:]):
        proposal=json.loads((folder/f"proposal-{i}.json").read_text())
        result.append(dict(level=proposal["level"],action=rec["action"],version=rec["version"],
                           result=rec["result"],pairs=[dict(family=r["family"],old=r["old"],new=r["new"],
                           higher=r["higher"],error=r["error"],fits=[m["fits"] for m in r["measurements"]])
                           for r in rec["rows"]]))
    lock(dest,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--pilot",type=Path)
    p.add_argument("--wave",type=Path)
    p.add_argument("--extract",type=Path)
    p.add_argument("--more",type=Path)
    p.add_argument("--make-extra",type=Path)
    a=p.parse_args()
    if a.make_extra:
        expand(a.make_extra,a.dest)
    elif a.extract:
        extract(a.extract,a.dest)
    else:
        prepare(a.pilot,a.wave,a.dest,a.more)
