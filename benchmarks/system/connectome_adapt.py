"""Adapt identical students to fresh, labelled fit-period data. No held sequence gets a teacher label."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from benchmarks.system import connectome_panel as core
from benchmarks.system.connectome_grade import check_split, moments, wp, compare

ARMS = ("base","truth","past","future")


def select(plan, fold, original):
    seen = {tuple(r["component"]) for rows in original.values() for r in rows}
    out = []
    rng = np.random.default_rng(55113+fold)
    for k in range(3):
        pool = [r for r in plan["sequences"] if r["source"] == "valid" and r["regime"] == k
                and r["fold"] not in core.FOLDS]
        start = len(out)
        for i in rng.permutation(len(pool)):
            key = tuple(pool[i]["component"])
            if key not in seen:
                out.append(pool[i])
                seen.add(key)
            if len(out)-start == 32:
                break
        if len(out)-start != 32:
            raise ValueError("Missing unseen adaptation groups")
    return out


def restore(root, seed, name):
    weights = root / f"{seed}_{name}.pt"
    if core.checksum(weights) != json.loads(weights.with_suffix(".json").read_bytes())["weights"]:
        raise ValueError("Changed weights")
    model = core.Model(336 if name.endswith("_teacher") else 112).cuda()
    model.load_state_dict(torch.load(weights, weights_only=True))
    return model


def adapt(model, data, seed, soft):
    x,y,mask = data
    # One low-rate pass, matching row order and gradient counts. Each teacher is already frozen.
    opt = torch.optim.AdamW(model.parameters(),lr=.0002, weight_decay=.01,fused=True)
    order = np.random.default_rng(seed).permutation(len(x))
    target = y.clamp(-2,2)
    if soft is not None:
        target = .4*target + .6*soft.clamp(-2,2)
    t = torch.arange(core.LENGTH,device=x.device)
    active = (t >= core.WARM) & (t < core.LENGTH-core.WINDOW)
    weight = active[None,:,None]*y.clamp(-2,2).abs()*(1+9*mask[:,:,None].float())
    model.train()
    for ids in torch.as_tensor(order,device=x.device).split(core.BATCH):
        state = None
        for index in range(0,core.LENGTH,core.BLOCK):
            win = slice(index,index+core.BLOCK)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                p,state = model(x[ids,win],state)
            state = state.detach()
            loss = (weight[ids,win]*(p-target[ids,win]).square()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()


def run(root, panel, data, manifest):
    core.check()
    root.mkdir(exist_ok=True,parents=True)
    registration = json.loads((panel/"protocol.json").read_bytes())
    if (registration["manifest"] != core.checksum(manifest) or
            registration["code"] != core.checksum(Path(core.__file__))):
        raise ValueError("Changed parent protocol")
    plan = json.loads(manifest.read_bytes())
    core.freeze(root/"protocol.json",dict(code=core.checksum(Path(__file__)), parent=registration,
                arms=list(ARMS),primary="future - past", epochs=1, batch=core.BATCH, lr=.0002))
    files = {"valid":pq.ParquetFile(data/"valid.parquet")}
    pooled, folds, previous = {}, [], set()
    for fold in core.FOLDS:
        sub = panel/f"f{fold}"
        orig = json.loads((sub/"split.json").read_bytes())
        check_split(orig,fold,previous)
        selected = select(plan,fold,orig)
        out = root/f"f{fold}"
        out.mkdir(exist_ok=True)
        core.freeze(out/"adapt.json",selected)
        fit = core.load(files,selected)
        for seed in core.SEEDS:
            for arm,teacher in (("truth",None), ("past","causal_teacher"), ("future","future_teacher")):
                path = out/f"{seed}_{arm}.pt"
                if not path.with_suffix(".json").exists():
                    start = time.monotonic()
                    labels = core.predict(restore(sub,seed,teacher),fit[0],teacher) if teacher else None
                    torch.manual_seed(seed)
                    model = restore(sub,seed,"raw")
                    adapt(model,fit,seed,labels)
                    torch.save(model.state_dict(),path)
                    core.freeze(path.with_suffix(".json"),dict(weights=core.checksum(path),
                              seconds=round(time.monotonic()-start,3),updates=60))
                print("adapted", fold,seed,arm,flush=True)
        del fit
        x, y, mask = core.load(files,orig["valid"])
        y, mask = y.cpu().numpy(),mask.cpu().numpy()
        folds.extend([fold]*len(x))
        for arm in ARMS:
            preds = []
            for seed in core.SEEDS:
                if arm == "base":
                    p = np.load(sub/f"valid_{seed}_raw.npy")
                else:
                    p = core.predict(restore(out,seed,arm),x,arm).cpu().numpy()
                    np.save(out/f"valid_{seed}_{arm}.npy",p)
                preds.append(p)
                pooled.setdefault(f"{arm}/{seed}",[]).append(moments(y,p,mask))
            pooled.setdefault(arm,[]).append(moments(y,(preds[0]+preds[1])*.5,mask))
        del x
    values = {k:np.concatenate(v) for k,v in pooled.items()}
    groups = np.array(folds)
    core.freeze(root/"results.json", dict(scored={k:wp(v) for k,v in values.items()},
                folds={str(f):{k:wp(v[groups==f]) for k,v in values.items()} for f in core.FOLDS},
                primary=compare(values["future"],values["past"],groups),
                versus_base={k:compare(values[k],values["base"],groups) for k in ARMS[1:]}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","panel","data","manifest"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.root,args.panel,args.data,args.manifest)
