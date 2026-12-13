"""Audit how many gold mechanisms survive a fixed-depth prefilter, before a reader sees them."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ml_system.semantic import _index
from ml_system.semantic_dense import documents, load
from benchmarks.system.semantic_pilot import CASES, FORMS, REPORT


def run(encoder,device):
    rows = _index(())[0]
    meta = json.loads(REPORT.read_bytes())
    if (sha256(CASES.read_bytes()).hexdigest() != meta["cases_sha256"] or
            sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest() != meta["catalog_sha256"]):
        raise ValueError("Changed retrieval benchmark")
    cases = [c for c in json.loads(CASES.read_bytes()) if c["expected"]]
    position = {r["id"]:i for i,r in enumerate(rows)}
    encode = load(encoder,device)
    matrix = encode(documents(rows))
    ranks = {}
    counts = {}
    for form in FORMS:
        outputs = encode([c[form] for c in cases]) @ matrix.T
        order = np.argsort(-outputs,axis=1,kind="stable")
        ranks[form] = {case["case"]:1+int(np.flatnonzero(o==position[case["expected"]])[0])
                       for case,o in zip(cases,order,strict=True)}
        counts[form] = {str(k):sum(r<=k for r in ranks[form].values()) for k in (1,5,10,25,50,100,250,len(rows))}
    return dict(model=encoder.name, catalogue=meta["catalog_sha256"], queries=meta["cases_sha256"],
                threshold=None, total=len(rows), positives=len(cases), counts=counts,ranks=ranks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("encoder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--device",default="cpu")
    args = cli.parse_args()
    result = run(args.encoder,args.device)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
