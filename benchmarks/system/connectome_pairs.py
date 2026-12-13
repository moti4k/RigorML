"""Export one trusted pair of additive WP statistics per evaluation sequence and arm."""
import argparse
import json
from pathlib import Path

import numpy as np

from .connectome_grade import check_split, moments, wp

PAIRS = {"privileged":("causal_student","future_student"),
         "mask":("raw","focus"),"contrast":("raw","contrast"),
         "adapt":("raw","adapt_truth"),"adapt-privileged":("adapt_past","adapt_future")}


def collect(panel, out, adapted):
    out.mkdir(exist_ok=True,parents=True)
    by_model, groups, used = {}, [], set()
    pairs = {k:v for k,v in PAIRS.items() if k.startswith("adapt")==bool(adapted)}
    for fold in (0,1):
        sub = panel/f"f{fold}"
        split = json.loads((sub/"split.json").read_bytes())
        check_split(split,fold,used)
        with np.load(sub/"valid_truth.npz") as file:
            y,mask = file["y"],file["mask"]
        groups.extend([fold]*len(y))
        for key in sorted({s for pair in pairs.values() for s in pair}):
            root = adapted/f"f{fold}" if key.startswith("adapt_") else sub
            model = key.removeprefix("adapt_")
            a,b = (np.load(root/f"valid_{seed}_{model}.npy",mmap_mode="r") for seed in (113,419))
            by_model.setdefault(key,[]).append(moments(y,(a+b)*.5,mask))
    arrays = {k:np.concatenate(v) for k,v in by_model.items()}
    for key,(a,b) in pairs.items():
        with (out/(key+".npz")).open("xb") as file:
            np.savez(file,control=arrays[a],candidate=arrays[b],fold=groups,unit=np.arange(len(groups)))
    return {name:wp(arr) for name,arr in arrays.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--adapted",type=Path)
    args = cli.parse_args()
    print(collect(args.panel,args.out,args.adapted))
