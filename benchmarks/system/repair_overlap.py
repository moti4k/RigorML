"""Post-selection sensitivity check. Remove test vectors exactly reproduced in fit, without retuning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from ml_system import repair
from . import repair_first, repair_report


def novel_mask(x, test):
    if not x.columns.equals(test.columns) or "_merge" in x or "__order" in x:
        raise ValueError("Check feature columns")
    probe = test.assign(__order=np.arange(len(test)))
    # Exact comparisons across all input columns. Missing values match missing values.
    joined = probe.merge(x.drop_duplicates(), how="left", on=list(x.columns),
                         indicator=True, sort=False, validate="m:1")
    return joined.sort_values("__order")["_merge"].eq("left_only").to_numpy()


def audit(job):
    source, key, record, meta = job
    x, y, info = repair_first.data(source,key)
    test, target, _ = repair_first.data(source,key,"sealed")
    if info != meta or len(test) != record["test"]:
        raise ValueError("Source differs from the original study")
    keep = novel_mask(x, test)
    kind = record["kind"]
    fixed = repair.variants(kind)[-1]
    result = dict(kind=kind, test=len(test), novel=int(keep.sum()))
    if not keep.any():
        raise ValueError("No unseen input vectors")
    if keep.all():
        return key, dict(result, linear=record["linear"], final=record["final"],
                         fixed=record["fixed_correct"][fixed])
    p = {}
    for name in set(["linear",fixed,record["selected"]]) - {"half"}:
        p[name] = repair.predictions(x,y,test,kind,name)
    p["half"] = (p["linear"]+p[fixed])/2
    for field,name in [("linear","linear"),("final",record["selected"]),("fixed",fixed)]:
        hit = np.unique(y)[p[name].argmax(1)] == target
        if int(hit.sum()) != record["fixed_correct"][name]:
            raise ValueError(f"{key} refit differs from graded predictions")
        result[field] = int(hit[keep].sum())
    return key, result


def summarize(tasks):
    delta = np.array([(r["final"]-r["fixed"])/r["novel"] for r in tasks.values()])
    return dict(tasks=len(tasks), affected=sum(r["novel"]<r["test"] for r in tasks.values()),
                retained=sum(r["novel"] for r in tasks.values()),
                excluded=sum(r["test"]-r["novel"] for r in tasks.values()),
                adaptive_vs_fixed=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],
                **{k:float(np.mean([r[k]/r["novel"] for r in tasks.values()]))
                   for k in ("linear","fixed","final")})


def run(data, transfer, out, workers):
    jobs = []
    for path,folder in [(data,repair_report.ROOT),(transfer,repair_report.ROOT/"transfer")]:
        orig = json.loads((folder/"first.json").read_text())["tasks"]
        grades = json.loads((folder/"grades.json").read_text())["tasks"]
        jobs.extend((path,k,row,orig[k]["input"]) for k,row in grades.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = dict(pool.map(audit,jobs))
    first = summarize(tasks)
    repair_first.write_once(out,dict(tasks=tasks,summary=first))
    print(first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["data","transfer","out"]:
        parser.add_argument(key,type=Path)
    parser.add_argument("--workers",type=int,default=1)
    run(**vars(parser.parse_args()))
