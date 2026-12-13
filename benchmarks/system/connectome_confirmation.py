"""A new development panel for one explicit interaction chosen after the first two studies."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from . import connectome_panel as core
from .connectome_adapt import restore
from .connectome_grade import compare, moments, wp

MODELS = ("raw","causal_student","future_student","focus","contrast","joint","adapt_truth","adapt_future")


def holdouts(root, plan):
    # Exclude every component used by either fit, teacher, adaptation or earlier evaluation.
    seen = set()
    for f in core.FOLDS:
        for rows in json.loads((root/f"panel/f{f}/split.json").read_bytes()).values():
            seen.update(tuple(r["component"]) for r in rows)
        seen.update(tuple(r["component"]) for r in json.loads((root/f"adapt/f{f}/adapt.json").read_bytes()))
    tests = []
    for f in core.FOLDS:
        rng = np.random.default_rng(7441+f)
        test = []
        for regime in range(3):
            pool = [r for r in plan["sequences"] if r["source"]=="valid" and r["fold"]==f and r["regime"]==regime]
            start = len(test)
            for i in rng.permutation(len(pool)):
                row = pool[i]
                key = tuple(row["component"])
                if key not in seen:
                    seen.add(key)
                    test.append(row)
                if len(test)-start == 50:
                    break
            if len(test)-start != 50:
                raise ValueError("Too few unused evaluation components")
        tests.append(test)
    return tests


def run(root, datasets, manifest):
    core.check()
    out = root/"confirmation"
    out.mkdir(exist_ok=True)
    old = json.loads((root/"panel/protocol.json").read_bytes())
    if old["manifest"] != core.checksum(manifest) or old["code"] != core.checksum(Path(core.__file__)):
        raise ValueError("Parent mismatch")
    tests = holdouts(root,json.loads(manifest.read_bytes()))
    core.freeze(out/"protocol.json",dict(code=core.checksum(Path(__file__)),parent=old,
                primary="joint - future_student", secondary="equal mean of focus and future_student - future_student",
                repeat="future_student - causal_student",models=list(MODELS),n=300))
    for f,test in enumerate(tests):
        (out/f"f{f}").mkdir(exist_ok=True)
        core.freeze(out/f"f{f}/split.json",test)
    files = {s:pq.ParquetFile(datasets/f"{s}.parquet") for s in ("train","valid")}
    values, folds, total = {}, [], 0
    for f,test in enumerate(tests):
        sub = root/f"panel/f{f}"
        target = out/f"f{f}"
        rows = json.loads((sub/"split.json").read_bytes())
        fit = core.load(files,rows["fit_train"]+rows["fit_valid"])
        for seed in core.SEEDS:
            path = target/f"{seed}_joint.pt"
            if path.with_suffix(".json").exists():
                continue
            start = time.monotonic()
            teacher = restore(sub,seed,"future_teacher")
            soft = core.predict(teacher,fit[0],"future_teacher")
            torch.manual_seed(seed)
            student = core.Model(112).cuda()
            # Same objective path, with both pre-existing switches enabled.
            core.train(student,fit,"focus",seed,soft=soft)
            torch.save(student.state_dict(),path)
            core.freeze(path.with_suffix(".json"),dict(weights=core.checksum(path),updates=480,
                         seconds=round(time.monotonic()-start,3)))
            del soft
            print("joint",f,seed,flush=True)
        del fit
        x,y,m = core.load(files,test)
        y,m = y.cpu().numpy(),m.cpu().numpy()
        total += int(m.sum())
        folds.extend([f]*len(test))
        for seed in core.SEEDS:
            for model in MODELS:
                src = target if model=="joint" else (root/f"adapt/f{f}" if model.startswith("adapt_") else sub)
                mod = restore(src,seed,model.removeprefix("adapt_"))
                p = core.predict(mod,x,model).cpu().numpy()
                np.save(target/f"{seed}_{model}.npy",p)
        del x
        for model in (*MODELS,"equal"):
            preds = []
            for seed in core.SEEDS:
                def array(k):
                    return np.load(target/f"{seed}_{k}.npy",mmap_mode="r")
                p = (array("focus")+array("future_student"))*.5 if model=="equal" else array(model)
                values.setdefault(f"{model}/{seed}",[]).append(moments(y,p,m))
                preds.append(p)
            values.setdefault(model,[]).append(moments(y,(preds[0]+preds[1])*.5,m))
        print("graded",f,flush=True)
    vals = {k:np.concatenate(v) for k,v in values.items()}
    fold = np.array(folds)
    contrasts = {}
    for trial,b,a in (("joint","joint","future_student"),("equal","equal","future_student"),
                      ("repeat","future_student","causal_student"),("plain","future_student","raw"),
                      ("adapt","adapt_future","adapt_truth"),("contrast","contrast","raw")):
        contrasts[trial] = compare(vals[b],vals[a],fold)
        np.savez(out/(trial+".npz"),control=vals[a],candidate=vals[b],unit=np.arange(len(fold)),fold=fold)
    core.freeze(out/"results.json",dict(scored_rows=total,scored={k:wp(v) for k,v in vals.items()},
                folds={str(f):{k:wp(v[fold==f]) for k,v in vals.items()} for f in core.FOLDS},
                contrasts=contrasts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","datasets","manifest"):
        cli.add_argument(k,type=Path)
    args = cli.parse_args()
    run(args.root,args.datasets,args.manifest)
